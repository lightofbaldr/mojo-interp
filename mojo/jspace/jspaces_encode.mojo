"""Jacobian-lens concept readout in Mojo — offline CLI (mojo/jspace).

A live-interpretability readout: given a residual-stream activation h, project it
through a layer's Jacobian J_l, apply the model's final RMSNorm (logit-lens
convention), decode into a concept dictionary E_concept, and report the TopK
"concepts" the workspace lights up. This is the OFFLINE readout; the live
in-kernel version is a later step.

The readout (sibling of mojo-sae's SAE encode+TopK):

  x      = J_l · h                       project activation through the layer Jacobian
  x      = rmsnorm(x) * g                final RMSNorm before unembed (skip *g if no g)
           rmsnorm(x)_i = x_i / sqrt(mean_j x_j^2 + 1e-6)
  logits = E_concept · x                 decode into concept logits
  TopK   = sorted top-K (idx, val)       the active concepts

For one residual vector h of shape [D], J_l of shape [D, D] row-major, and
E_concept of shape [K_c, D] row-major (K_c rows of the unembedding matrix), this
kernel emits the K largest (concept_index, value) pairs of the concept logits.

NOTE for the future live path: J_l and E_concept can be folded offline into a
single readout matrix M_l = E_concept · J_l of shape [K_c, D], so the live readout
is ONE matvec (M_l · rmsnorm-scaled-h). We keep them SEPARATE here for clarity.

Shapes (synthetic fixtures for the self-test; real per-layer J_l comes from the fit step):
  small : D = 64,  K_c = 128
  medium: D = 512, K_c = 2048

I/O is text for diffability with the NumPy reference:
  h.txt         : one vector, D whitespace-separated values
  J_l.txt       : D rows x D cols, row-major, whitespace-separated
  E_concept.txt : K_c rows x D cols, row-major, whitespace-separated
  norm_g.txt    : one vector, D values (OPTIONAL final-norm weight)

Output to stdout: 1 line per top-K concept, sorted by descending logit:
  # k=0  idx=1234  val=3.141593
  ...
Plus timing + sanity headers matching the NumPy oracle. The concept-logit values
are formatted to a fixed 6 decimals (fmt6) so the result rows diff byte-for-byte
against validate.py. Reductions accumulate in Float64 for cross-impl bit-exactness.

Build : pixi run mojo build jspaces_encode.mojo -o jspaces_encode  (or ./build.sh)
Run   : ./jspaces_encode <h.txt> <J_l.txt> <E_concept.txt> [<norm_g.txt>] <K> [num_workers]

width-8 SIMD over the D axis (inner dot), parallelize() over the K_c concept rows
(each concept logit is an independent contiguous-row dot product). TopK via a
min-heap of size K (O(K_c · log K)). num_workers defaults to 128.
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
# Fixed 6-decimal formatter — byte-identical to validate.py's fmt6.
# round-half-up on the magnitude, integer split, 6-digit zero-pad, sign prefix.
# ============================================================

def fmt6(v: Float64) -> String:
    var x = v
    var neg = x < 0.0
    if neg:
        x = -x
    var r = Int(x * 1_000_000.0 + 0.5)
    var int_part = r // 1_000_000
    var frac = r % 1_000_000
    var frac_s = String(frac)
    while frac_s.byte_length() < 6:
        frac_s = String("0") + frac_s
    var out = String(int_part) + String(".") + frac_s
    if neg:
        out = String("-") + out
    return out


# ============================================================
# J-lens readout: h → x = J_l·h → rmsnorm(x)*g → logits = E·x, then TopK
# ============================================================

@fieldwise_init
struct TopKResult(Movable, Copyable):
    """K (index, value) pairs sorted by descending value."""
    var indices: List[Int]
    var values: List[Float64]


# ---- x2 = rmsnorm(J_l · h) * g  (contiguous-row SIMD-8 dot, Float64) ----
def compute_x2(
    h64: List[Float64],
    J64: List[Float64],
    g: List[Float32],
    use_g: Bool,
    d: Int,
) -> List[Float64]:
    var Jp = J64.unsafe_ptr()
    var hp = h64.unsafe_ptr()
    var x1 = List[Float64]()
    for r in range(d):
        var base = r * d
        var acc = SIMD[DType.float64, 8](0)
        var i = 0
        while i + 8 <= d:
            acc += Jp.load[width=8](base + i) * hp.load[width=8](i)
            i += 8
        var s = acc.reduce_add()
        while i < d:
            s += Jp[base + i] * hp[i]
            i += 1
        x1.append(s)
    var ss: Float64 = 0.0
    for i in range(d):
        ss += x1[i] * x1[i]
    var inv = Float64(1.0) / sqrt(ss / Float64(d) + Float64(1e-6))
    var x2 = List[Float64]()
    for i in range(d):
        var val = x1[i] * inv
        if use_g:
            val = val * Float64(g[i])
        x2.append(val)
    return x2^


def jlens_readout(
    h: List[Float32],
    J: List[Float32],
    E: List[Float32],
    g: List[Float32],
    use_g: Bool,
    hbar: List[Float32],
    use_base: Bool,
    rownorm: Bool,
    d: Int,
    k_c: Int,
    k: Int,
    num_workers: Int,
) -> TopKResult:
    """Compute (optionally sharpened) concept logits, then keep top-k by value.

    x2(h)[i]  = J_l·h ; rmsnorm ; *g                 # final RMSNorm (logit lens)
    xdec      = x2(h) - x2(h_ref)   if use_base else x2(h)
    d_c       = sum_i E[c*d+i] * xdec[i]             # E_concept · xdec
    logit_c   = d_c / ||E_c||        if rownorm else d_c

    Two live-foldable corrections (both a precomputed adjustment to the readout):
      * baseline subtract — decode the DIFFERENCE vector x2(h)-x2(h_ref); since the
        decode is linear in x2, this equals raw_c(h) - raw_c(h_ref). Cancels the
        generic direction the corpus-averaged J_l injects (the punctuation floor).
        Live: precompute b = E·x2(h_ref) once, subtract the constant vector.
      * rownorm — per-row scale s_c = 1/||E_c||; folds into the decode matrix
        M_l = diag(1/||E||)·E·diag(g)·J_l. Stops high-norm rows auto-winning.

    Parallelized over c (concept rows); SIMD-8 inner accumulation over i.
    Reductions accumulate in Float64 for byte-exact agreement with the oracle."""

    # ---- Promote parsed Float32 inputs to Float64 buffers ----
    var h64 = List[Float64]()
    for i in range(d):
        h64.append(Float64(h[i]))
    var J64 = List[Float64]()
    for i in range(len(J)):
        J64.append(Float64(J[i]))
    var E64 = List[Float64]()
    for i in range(len(E)):
        E64.append(Float64(E[i]))

    # ---- Steps 1-2: x2(h) = rmsnorm(J_l·h)*g ; optional baseline difference ----
    var x2 = compute_x2(h64, J64, g, use_g, d)
    if use_base:
        var hb64 = List[Float64]()
        for i in range(d):
            hb64.append(Float64(hbar[i]))
        var x2b = compute_x2(hb64, J64, g, use_g, d)
        for i in range(d):
            x2[i] = x2[i] - x2b[i]

    # ---- Step 3: parallel decode — logit_c = (E_c · xdec) [/ ||E_c|| if rownorm] ----
    # E_concept is [K_c, D] row-major, so concept row c is contiguous. Each worker
    # owns a chunk of concept rows and does a SIMD-8 contiguous-row dot with xdec;
    # when rownorm, it also accumulates the row's sum-of-squares (same pass) and
    # divides by its sqrt so the readout ranks by cosine, not raw norm.
    var logits = List[Float64]()
    for _ in range(k_c):
        logits.append(0.0)

    var workers = num_workers
    if workers < 1: workers = 1
    if workers > k_c: workers = k_c

    var E_ptr = E64.unsafe_ptr()
    var x_ptr = x2.unsafe_ptr()
    var out_ptr = logits.unsafe_ptr()
    var _d = d
    var _k_c = k_c
    var _workers = workers
    var _rownorm = rownorm

    @parameter
    def worker(worker_id: Int):
        var chunk = ceildiv(_k_c, _workers)
        var c_start = worker_id * chunk
        var c_end = c_start + chunk
        if c_end > _k_c: c_end = _k_c
        if c_start >= c_end: return
        var c = c_start
        while c < c_end:
            var base = c * _d
            var acc = SIMD[DType.float64, 8](0)
            var accn = SIMD[DType.float64, 8](0)
            var i = 0
            while i + 8 <= _d:
                var ev = E_ptr.load[width=8](base + i)
                acc += ev * x_ptr.load[width=8](i)
                if _rownorm:
                    accn += ev * ev
                i += 8
            var s = acc.reduce_add()
            var sn = accn.reduce_add()
            while i < _d:
                var ev = E_ptr[base + i]
                s += ev * x_ptr[i]
                if _rownorm:
                    sn += ev * ev
                i += 1
            if _rownorm:
                out_ptr[c] = s / sqrt(sn)
            else:
                out_ptr[c] = s
            c += 1

    parallelize[worker](workers, workers)

    # ---- Step 4: TopK with min-heap of size k ----
    var heap_idx = List[Int]()
    var heap_val = List[Float64]()
    for _ in range(k):
        heap_idx.append(-1)
        heap_val.append(Float64(-1e300))
    var filled = 0

    def sift_down(mut hi: List[Int], mut hv: List[Float64], n: Int, start: Int):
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

    def sift_up(mut hi: List[Int], mut hv: List[Float64], start: Int):
        var pos = start
        while pos > 0:
            var parent = (pos - 1) // 2
            if hv[parent] <= hv[pos]: return
            var tv = hv[pos]; hv[pos] = hv[parent]; hv[parent] = tv
            var ti = hi[pos]; hi[pos] = hi[parent]; hi[parent] = ti
            pos = parent

    for c in range(k_c):
        var v = logits[c]
        if filled < k:
            heap_idx[filled] = c
            heap_val[filled] = v
            filled += 1
            sift_up(heap_idx, heap_val, filled - 1)
        elif v > heap_val[0]:
            heap_idx[0] = c
            heap_val[0] = v
            sift_down(heap_idx, heap_val, k, 0)

    # Sort by descending value (selection sort over k entries — k is tiny).
    var out_idx = List[Int]()
    var out_val = List[Float64]()
    for _ in range(k):
        out_idx.append(0)
        out_val.append(Float64(0.0))
    var used = List[Bool]()
    for _ in range(k):
        used.append(False)
    for slot in range(k):
        var best = -1
        var bv: Float64 = Float64(-1e300)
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
    # Separate flags (--rownorm, --baseline=PATH) from positional args so the
    # existing positional layout (h J E [g] K [workers]) is untouched.
    var pos = List[String]()
    var rownorm = False
    var use_base = False
    var base_path = String("")
    for ai in range(1, len(args)):
        var a = String(args[ai])
        if a == "--rownorm":
            rownorm = True
        elif a.startswith("--baseline="):
            use_base = True
            base_path = String(a.removeprefix("--baseline="))
        else:
            pos.append(a)
    if len(pos) < 4:
        print("usage: jspaces_encode <h.txt> <J_l.txt> <E_concept.txt> [<norm_g.txt>] <K>"
              + " [num_workers] [--rownorm] [--baseline=<h_ref.txt>]")
        return
    var h_path = pos[0]
    var J_path = pos[1]
    var E_path = pos[2]

    # Optional norm_g sits at position 3 iff that arg is a .txt path (else it's K).
    var pos3 = pos[3]
    var use_g = pos3.endswith(".txt")
    var g_path = String("")
    var k_idx = 3
    if use_g:
        g_path = pos3
        k_idx = 4
    if len(pos) <= k_idx:
        print("usage: jspaces_encode <h.txt> <J_l.txt> <E_concept.txt> [<norm_g.txt>] <K>"
              + " [num_workers] [--rownorm] [--baseline=<h_ref.txt>]")
        return
    var k = Int(atof(pos[k_idx]))
    var workers = 128
    if len(pos) > k_idx + 1:
        workers = Int(atof(pos[k_idx + 1]))

    var t0 = perf_counter_ns()
    var h = parse_vec(h_path)
    var J = parse_vec(J_path)
    var E = parse_vec(E_path)
    var g = List[Float32]()
    if use_g:
        g = parse_vec(g_path)
    var hbar = List[Float32]()
    if use_base:
        hbar = parse_vec(base_path)
    var t1 = perf_counter_ns()

    var d = len(h)
    if len(J) != d * d:
        print("# ERROR J shape mismatch: d*d=", d * d, " J=", len(J))
        return
    if d == 0 or len(E) % d != 0:
        print("# ERROR E shape mismatch: len(E)=", len(E), " not divisible by d=", d)
        return
    var k_c = len(E) // d
    if use_g and len(g) != d:
        print("# ERROR norm_g len mismatch: d=", d, " g=", len(g))
        return
    if use_base and len(hbar) != d:
        print("# ERROR baseline len mismatch: d=", d, " hbar=", len(hbar))
        return

    var result = jlens_readout(h, J, E, g, use_g, hbar, use_base, rownorm, d, k_c, k, workers)
    var t2 = perf_counter_ns()

    var norm_s = String("off")
    if use_g:
        norm_s = String("on")
    var base_s = String("off")
    if use_base:
        base_s = String("on")
    var rn_s = String("off")
    if rownorm:
        rn_s = String("on")
    print("# D=" + String(d) + " K_c=" + String(k_c) + " K=" + String(k) + " norm=" + norm_s
          + " baseline=" + base_s + " rownorm=" + rn_s)
    print("# kernel=jspaces-jlens dtype=Float64 impl=cpu-simd8 workers=" + String(workers))
    print("# parse_ms=" + String((t1 - t0) / 1_000_000))
    print("# compute_ms=" + String((t2 - t1) / 1_000_000))
    for q in range(k):
        if result.indices[q] < 0: break
        print("k=" + String(q) + " idx=" + String(result.indices[q])
              + " val=" + fmt6(result.values[q]))
