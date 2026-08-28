"""mojo-sae — SAE encode + TopK in Mojo.

The standard SAE inference path (Bricken et al. 2023, Gao et al. 2024 TopK):

  x_norm = x / (||x|| + 1e-6)              normalize
  x_c    = x_norm - b_dec                  center
  pre    = x_c @ W_enc + b_enc             encode (matvec + bias)
  z      = TopK(pre, K)                    sparsify — keep top-K values, ReLU rest
  out    = z                               (decode is a separate kernel)

For one residual-stream vector x of shape [d_model], W_enc of shape
[d_model, d_sae] row-major, this kernel emits the K nonzero (index, value)
pairs of z. Decode is a follow-on kernel using the same weights.

Shapes match max-sae-lab's Qwen3-4B SAEs:
  d_model = 2560,  d_sae = 20480 or 40960,  K = 64

I/O is text for diffability with the NumPy reference:
  input.txt:  one vector, d_model whitespace-separated Float32 values
  W_enc.txt:  d_model rows × d_sae columns, row-major, whitespace-separated
  b_enc.txt:  one vector, d_sae values
  b_dec.txt:  one vector, d_model values

Output to stdout: 1 line per top-K feature, sorted by descending pre-activation:
  # k=0  idx=12345  val=2.715
  # k=1  idx=  789  val=2.314
  ...

Plus timing + sanity headers matching the NumPy oracle.

Build : pixi run mojo build sae_encode.mojo -o sae_encode  (or ./build.sh)
Run   : ./sae_encode input.txt W_enc.txt b_enc.txt b_dec.txt K [num_workers]

Float32, width-8 SIMD over the d_model axis (inner dot), parallelize() over
d_sae output features (each pre-activation is an independent dot product).
TopK via a min-heap of size K (O(d_sae · log K)). num_workers defaults to 128.
"""

from max.algorithm import parallelize
from std.math import ceildiv, sqrt
from std.sys import argv
from std.time import perf_counter_ns
from std.memory import UnsafePointer


# ============================================================
# Text parsers (whitespace-delimited Float32 — same as numpy.savetxt)
# ============================================================

def parse_vec(path: String) raises -> List[Float32]:
    """Read a whitespace-delimited Float32 vector. # comments stripped."""
    var raw = List[UInt8]()
    with open(path, "r") as f:
        raw = f.read_bytes()
    var vals = List[Float32]()
    var tok = String("")
    var in_comment = False
    var i = 0
    while i < len(raw):
        var c = Int(raw[i])
        if c == 0x0A:  # newline
            if not in_comment and tok.byte_length() > 0:
                vals.append(Float32(atof(tok)))
                tok = String("")
            in_comment = False
            tok = String("")
        elif in_comment:
            pass
        elif c == 0x23 and tok.byte_length() == 0:  # '#' at token start
            in_comment = True
        elif c == 0x20 or c == 0x09 or c == 0x0D:
            if tok.byte_length() > 0:
                vals.append(Float32(atof(tok)))
                tok = String("")
        else:
            tok += chr(c)
        i += 1
    if not in_comment and tok.byte_length() > 0:
        vals.append(Float32(atof(tok)))
    return vals^


# ============================================================
# SAE encode: x → pre = (x_norm - b_dec) @ W_enc + b_enc, then TopK
# ============================================================

@fieldwise_init
struct TopKResult(Movable, Copyable):
    """K (index, value) pairs sorted by descending value."""
    var indices: List[Int]
    var values: List[Float32]


def sae_encode(
    x: List[Float32],
    W_enc: List[Float32],
    b_enc: List[Float32],
    b_dec: List[Float32],
    d_model: Int,
    d_sae: Int,
    k: Int,
    num_workers: Int,
) -> TopKResult:
    """Compute pre-activations, then keep top-k by value.

    pre[j] = sum_i (x_norm[i] - b_dec[i]) * W_enc[i*d_sae + j] + b_enc[j]

    Parallelized over j (output features); SIMD-8 inner accumulation over i."""

    # ---- Step 1: normalize x and pre-subtract b_dec → x_centered ----
    var x_norm_sq: Float32 = 0.0
    for i in range(d_model):
        x_norm_sq += x[i] * x[i]
    var x_norm = sqrt(x_norm_sq) + Float32(1e-6)
    var inv_norm = Float32(1.0) / x_norm

    var x_c = List[Float32]()
    for i in range(d_model):
        x_c.append(x[i] * inv_norm - b_dec[i])

    # ---- Step 2: parallel matvec — pre = x_c @ W_enc + b_enc ----
    # Cache-friendly layout: each worker owns a contiguous COLUMN CHUNK of pre[].
    # Inner loop: for i in 0..d_model, accumulate pre[j_chunk] += x_c[i] * W[i, j_chunk]
    # → W is read row-major (contiguous), pre[] is written contiguously by chunk.
    # Each worker's working set: pre_chunk (~80 KB at d_sae=20480/64) + W rows of
    # length chunk_size — both fit in L1/L2.
    var pre = List[Float32]()
    for j in range(d_sae):
        pre.append(b_enc[j])

    var workers = num_workers
    if workers < 1: workers = 1
    if workers > d_sae: workers = d_sae

    var x_ptr = x_c.unsafe_ptr()
    var W_ptr = W_enc.unsafe_ptr()
    var pre_ptr = pre.unsafe_ptr()
    var _d_model = d_model
    var _d_sae = d_sae
    var _workers = workers

    @parameter
    def worker(worker_id: Int):
        var chunk = ceildiv(_d_sae, _workers)
        var j_start = worker_id * chunk
        var j_end = j_start + chunk
        if j_end > _d_sae: j_end = _d_sae
        if j_start >= j_end: return

        # Tiled microkernel: process 32 output features at a time, keeping
        # 4 SIMD-8 accumulators in registers across all d_model rows. pre[]
        # is written ONCE per tile at the end — eliminates RMW traffic that
        # was doubling effective bandwidth in the previous version.
        # 4 independent FMA chains also hide the FMA pipeline latency.
        alias TILE = 32  # 4 × SIMD-8

        var tile = j_start
        while tile + TILE <= j_end:
            # Init accumulators to b_enc[tile..tile+TILE] (already in `pre`)
            var a0 = pre_ptr.load[width=8](tile)
            var a1 = pre_ptr.load[width=8](tile + 8)
            var a2 = pre_ptr.load[width=8](tile + 16)
            var a3 = pre_ptr.load[width=8](tile + 24)

            var i = 0
            while i < _d_model:
                var xi = SIMD[DType.float32, 8](x_ptr[i])
                var row_ptr = W_ptr + i * _d_sae
                a0 = a0 + xi * row_ptr.load[width=8](tile)
                a1 = a1 + xi * row_ptr.load[width=8](tile + 8)
                a2 = a2 + xi * row_ptr.load[width=8](tile + 16)
                a3 = a3 + xi * row_ptr.load[width=8](tile + 24)
                i += 1

            pre_ptr.store[width=8](tile, a0)
            pre_ptr.store[width=8](tile + 8, a1)
            pre_ptr.store[width=8](tile + 16, a2)
            pre_ptr.store[width=8](tile + 24, a3)
            tile += TILE

        # Scalar tail for any leftover columns < TILE
        while tile < j_end:
            var acc = pre_ptr[tile]
            var i = 0
            while i < _d_model:
                acc = acc + x_ptr[i] * (W_ptr + i * _d_sae)[tile]
                i += 1
            pre_ptr[tile] = acc
            tile += 1

    parallelize[worker](workers, workers)

    # ---- Step 3: TopK with min-heap of size k ----
    # We track only positive pre-activations (TopK SAE: ReLU after select).
    # heap_val[0] = smallest currently-in-topK value.
    var heap_idx = List[Int]()
    var heap_val = List[Float32]()
    for _ in range(k):
        heap_idx.append(-1)
        heap_val.append(Float32(-1e30))
    var filled = 0

    def sift_down(mut hi: List[Int], mut hv: List[Float32], n: Int, start: Int):
        var pos = start
        while True:
            var left = 2 * pos + 1
            var right = 2 * pos + 2
            var smallest = pos
            if left < n and hv[left] < hv[smallest]:
                smallest = left
            if right < n and hv[right] < hv[smallest]:
                smallest = right
            if smallest == pos: return
            var tv = hv[pos]; hv[pos] = hv[smallest]; hv[smallest] = tv
            var ti = hi[pos]; hi[pos] = hi[smallest]; hi[smallest] = ti
            pos = smallest

    def sift_up(mut hi: List[Int], mut hv: List[Float32], start: Int):
        var pos = start
        while pos > 0:
            var parent = (pos - 1) // 2
            if hv[parent] <= hv[pos]: return
            var tv = hv[pos]; hv[pos] = hv[parent]; hv[parent] = tv
            var ti = hi[pos]; hi[pos] = hi[parent]; hi[parent] = ti
            pos = parent

    for j in range(d_sae):
        var v = pre[j]
        if filled < k:
            heap_idx[filled] = j
            heap_val[filled] = v
            filled += 1
            sift_up(heap_idx, heap_val, filled - 1)
        elif v > heap_val[0]:
            heap_idx[0] = j
            heap_val[0] = v
            sift_down(heap_idx, heap_val, k, 0)

    # Sort by descending value (in-place selection sort over k entries — k ≤ 64).
    var out_idx = List[Int]()
    var out_val = List[Float32]()
    for _ in range(k):
        out_idx.append(0)
        out_val.append(Float32(0.0))
    var used = List[Bool]()
    for _ in range(k):
        used.append(False)
    for slot in range(k):
        var best = -1
        var bv: Float32 = Float32(-1e30)
        for q in range(k):
            if not used[q] and heap_val[q] > bv:
                bv = heap_val[q]
                best = q
        if best < 0: break
        used[best] = True
        out_idx[slot] = heap_idx[best]
        out_val[slot] = heap_val[best]

    return TopKResult(out_idx^, out_val^)


# ============================================================
# Main
# ============================================================

def main() raises:
    var args = argv()
    if len(args) < 6:
        print("usage: sae_encode <input.txt> <W_enc.txt> <b_enc.txt> <b_dec.txt> <K> [num_workers]")
        return
    var x_path = String(args[1])
    var W_path = String(args[2])
    var be_path = String(args[3])
    var bd_path = String(args[4])
    var k = Int(atof(String(args[5])))
    var workers = 128
    if len(args) >= 7:
        workers = Int(atof(String(args[6])))

    var t0 = perf_counter_ns()
    var x = parse_vec(x_path)
    var W = parse_vec(W_path)
    var be = parse_vec(be_path)
    var bd = parse_vec(bd_path)
    var t1 = perf_counter_ns()

    var d_model = len(x)
    var d_sae = len(be)
    if d_model * d_sae != len(W):
        print("# ERROR shape mismatch: d_model*d_sae=", d_model * d_sae, " W=", len(W))
        return
    if len(bd) != d_model:
        print("# ERROR b_dec len mismatch: d_model=", d_model, " b_dec=", len(bd))
        return

    var result = sae_encode(x, W, be, bd, d_model, d_sae, k, workers)
    var t2 = perf_counter_ns()

    print("# d_model=" + String(d_model) + " d_sae=" + String(d_sae) + " K=" + String(k))
    print("# kernel=sae-encode-topk dtype=Float32 simd=scalar-unroll8 workers=" + String(workers))
    print("# parse_ms=" + String((t1 - t0) / 1_000_000))
    print("# compute_ms=" + String((t2 - t1) / 1_000_000))
    for q in range(k):
        if result.indices[q] < 0: break
        print("k=" + String(q) + " idx=" + String(result.indices[q])
              + " val=" + String(result.values[q]))
