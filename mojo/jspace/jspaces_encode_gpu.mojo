"""mojo-jspaces GPU — Jacobian-lens concept readout on the GPU.

The same readout as jspaces_encode.mojo:

  x      = J_l · h                       (host)  project through the layer Jacobian
  x      = rmsnorm(x) * g                (host)  final RMSNorm (logit-lens convention)
  logits = E_concept · x                 (GPU)   decode into concept logits
  TopK   = sorted top-K (idx, val)       (host)  the active concepts

The J_l·h projection + RMSNorm are cheap [D] / [D,D] preprocessing, done on the
host (mirrors mojo-sae doing normalize+center on the host). The main decode matvec
E_concept·x ([K_c, D] · [D]) runs on the GPU.

Naive layout: one thread handles C_PER_THREAD adjacent concept rows. Each row c is
a contiguous D-vector, so its dot with x2 is a sequential contiguous read; C
independent Float64 accumulators per thread hide FMA latency. (E_concept is
[K_c, D] row-major, so adjacent-c reads are strided by D across a warp — fine for
this offline validation tool; the live in-kernel path would fold M_l = E·J_l and
transpose for coalescing.) Reductions accumulate in Float64 for byte-exact
agreement with the oracle. K_c must be a multiple of C_PER_THREAD.

TopK is done on the host (K small, logits is K_c Float64 — trivial D2H copy).

Build : pixi run mojo build -O3 jspaces_encode_gpu.mojo -o jspaces_encode_gpu
Run   : ./jspaces_encode_gpu <h.txt> <J_l.txt> <E_concept.txt> [<norm_g.txt>] <K>
"""

from std.math import sqrt
from std.sys import argv
from std.time import perf_counter_ns
from std.memory import UnsafePointer
from std.gpu.primitives import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceContext


# ============================================================
# Text parser (matches CPU kernel I/O)
# ============================================================

def parse_vec(path: String) raises -> List[Float32]:
    var raw = List[UInt8]()
    with open(path, "r") as f:
        raw = f.read_bytes()
    var vals = List[Float32]()
    var tok = String("")
    var in_comment = False
    var i = 0
    while i < len(raw):
        var c = Int(raw[i])
        if c == 0x0A:
            if not in_comment and tok.byte_length() > 0:
                vals.append(Float32(atof(tok)))
            in_comment = False
            tok = String("")
        elif in_comment:
            pass
        elif c == 0x23 and tok.byte_length() == 0:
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
# GPU kernel — one thread per C_PER_THREAD concept rows
# ============================================================

alias C_PER_THREAD = 8


def jlens_decode_kernel(
    x2: UnsafePointer[Float64, MutAnyOrigin],
    E:  UnsafePointer[Float64, MutAnyOrigin],
    enorm: UnsafePointer[Float64, MutAnyOrigin],
    logits: UnsafePointer[Float64, MutAnyOrigin],
    d_arg: Int32,
    k_c_arg: Int32,
):
    """Each thread handles C_PER_THREAD adjacent concept rows. 8 independent
    Float64 accumulators per thread → hides FMA latency. Each row dot reads its
    contiguous D-vector sequentially. x2 here is the DECODE vector (already the
    baseline difference on the host when baseline is on). enorm[c] is the per-row
    scale denominator ( ||E_c|| when rownorm, else 1.0 ) precomputed on the host —
    the kernel just divides (GPU has no Float64 sqrt). This is the per-row scale
    fold s_c = 1/||E_c|| of the live M_l = diag(1/||E||)·E·diag(g)·J_l."""
    var tid = block_idx.x * block_dim.x + thread_idx.x
    var d = Int(d_arg)
    var k_c = Int(k_c_arg)
    var c0 = tid * C_PER_THREAD
    if c0 >= k_c: return

    var a0: Float64 = 0.0
    var a1: Float64 = 0.0
    var a2: Float64 = 0.0
    var a3: Float64 = 0.0
    var a4: Float64 = 0.0
    var a5: Float64 = 0.0
    var a6: Float64 = 0.0
    var a7: Float64 = 0.0

    var b0 = (c0    ) * d
    var b1 = (c0 + 1) * d
    var b2 = (c0 + 2) * d
    var b3 = (c0 + 3) * d
    var b4 = (c0 + 4) * d
    var b5 = (c0 + 5) * d
    var b6 = (c0 + 6) * d
    var b7 = (c0 + 7) * d

    var i = 0
    while i < d:
        var xi = x2[i]
        a0 += xi * E[b0 + i]
        a1 += xi * E[b1 + i]
        a2 += xi * E[b2 + i]
        a3 += xi * E[b3 + i]
        a4 += xi * E[b4 + i]
        a5 += xi * E[b5 + i]
        a6 += xi * E[b6 + i]
        a7 += xi * E[b7 + i]
        i += 1

    logits[c0    ] = a0 / enorm[c0    ]
    logits[c0 + 1] = a1 / enorm[c0 + 1]
    logits[c0 + 2] = a2 / enorm[c0 + 2]
    logits[c0 + 3] = a3 / enorm[c0 + 3]
    logits[c0 + 4] = a4 / enorm[c0 + 4]
    logits[c0 + 5] = a5 / enorm[c0 + 5]
    logits[c0 + 6] = a6 / enorm[c0 + 6]
    logits[c0 + 7] = a7 / enorm[c0 + 7]


# ============================================================
# CPU host-side TopK over a small array (K small, K_c ≤ ~64k)
# ============================================================

@fieldwise_init
struct TopKResult(Movable, Copyable):
    var indices: List[Int]
    var values: List[Float64]


def topk_cpu(logits: List[Float64], k: Int) -> TopKResult:
    """Min-heap of size k, then sort descending. Used after D2H copy of logits."""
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
            if left < n and hv[left] < hv[smallest]: smallest = left
            if right < n and hv[right] < hv[smallest]: smallest = right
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

    var n = len(logits)
    for c in range(n):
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

    # Sort descending by selection (k is tiny)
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

def host_x2(J: List[Float32], h: List[Float32], g: List[Float32], use_g: Bool, d: Int) -> List[Float64]:
    """x2 = rmsnorm(J_l·h)*g on the host, matching compute_x2 in the CPU kernel."""
    var x1 = List[Float64]()
    for r in range(d):
        var s: Float64 = 0.0
        var base = r * d
        for p in range(d):
            s += Float64(J[base + p]) * Float64(h[p])
        x1.append(s)
    var ss: Float64 = 0.0
    for i in range(d): ss += x1[i] * x1[i]
    var inv = Float64(1.0) / sqrt(ss / Float64(d) + Float64(1e-6))
    var x2 = List[Float64]()
    for i in range(d):
        var val = x1[i] * inv
        if use_g: val = val * Float64(g[i])
        x2.append(val)
    return x2^


def main() raises:
    var args = argv()
    # Separate flags (--rownorm, --baseline=PATH) from positional args.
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
        print("usage: jspaces_encode_gpu <h.txt> <J_l.txt> <E_concept.txt> [<norm_g.txt>] <K>"
              + " [--rownorm] [--baseline=<h_ref.txt>]")
        return
    var h_path = pos[0]
    var J_path = pos[1]
    var E_path = pos[2]

    var pos3 = pos[3]
    var use_g = pos3.endswith(".txt")
    var g_path = String("")
    var k_idx = 3
    if use_g:
        g_path = pos3
        k_idx = 4
    if len(pos) <= k_idx:
        print("usage: jspaces_encode_gpu <h.txt> <J_l.txt> <E_concept.txt> [<norm_g.txt>] <K>"
              + " [--rownorm] [--baseline=<h_ref.txt>]")
        return
    var k = Int(atof(pos[k_idx]))

    # ---- Parse ----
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
        print("# ERROR J shape mismatch d*d=", d * d, " J=", len(J)); return
    if d == 0 or len(E) % d != 0:
        print("# ERROR E shape mismatch len(E)=", len(E), " not divisible by d=", d); return
    var k_c = len(E) // d
    if use_g and len(g) != d:
        print("# ERROR norm_g len mismatch d=", d, " g=", len(g)); return
    if use_base and len(hbar) != d:
        print("# ERROR baseline len mismatch d=", d, " hbar=", len(hbar)); return
    if k_c % C_PER_THREAD != 0:
        print("# ERROR K_c=", k_c, " must be a multiple of C_PER_THREAD=", C_PER_THREAD); return

    # ---- Host pre-process: x2 = rmsnorm(J_l·h)*g ; optional baseline difference ----
    var x2 = host_x2(J, h, g, use_g, d)
    if use_base:
        var x2b = host_x2(J, hbar, g, use_g, d)
        for i in range(d):
            x2[i] = x2[i] - x2b[i]

    # ---- Host: per-row scale denominator  enorm[c] = ||E_c|| (rownorm) else 1.0 ----
    # Precomputed on host because the GPU has no Float64 sqrt; folds into M_l live.
    var enorm = List[Float64]()
    for c in range(k_c):
        if rownorm:
            var ss: Float64 = 0.0
            var base = c * d
            for i in range(d):
                var ev = Float64(E[base + i])
                ss += ev * ev
            enorm.append(sqrt(ss))
        else:
            enorm.append(Float64(1.0))

    # ---- GPU setup ----
    var ctx = DeviceContext()

    # Device buffers
    var d_x   = ctx.enqueue_create_buffer[DType.float64](d)
    var d_E   = ctx.enqueue_create_buffer[DType.float64](k_c * d)
    var d_en  = ctx.enqueue_create_buffer[DType.float64](k_c)
    var d_log = ctx.enqueue_create_buffer[DType.float64](k_c)

    # Pinned host buffers + fill
    var h_x = ctx.enqueue_create_host_buffer[DType.float64](d)
    var h_E = ctx.enqueue_create_host_buffer[DType.float64](k_c * d)
    var h_en = ctx.enqueue_create_host_buffer[DType.float64](k_c)
    for i in range(d): h_x[i] = x2[i]
    for i in range(k_c * d): h_E[i] = Float64(E[i])
    for c in range(k_c): h_en[c] = enorm[c]

    var t2 = perf_counter_ns()
    ctx.enqueue_copy(d_x, h_x)
    ctx.enqueue_copy(d_E, h_E)
    ctx.enqueue_copy(d_en, h_en)
    ctx.synchronize()
    var t3 = perf_counter_ns()

    # ---- Compile + warmup launch (excluded from timing) ----
    var kf = ctx.compile_function[jlens_decode_kernel]()
    var threads = 128
    var num_threads = (k_c + C_PER_THREAD - 1) // C_PER_THREAD
    var blocks = (num_threads + threads - 1) // threads
    ctx.enqueue_function(kf,
        d_x.unsafe_ptr(), d_E.unsafe_ptr(), d_en.unsafe_ptr(), d_log.unsafe_ptr(),
        Int32(d), Int32(k_c),
        grid_dim=blocks, block_dim=threads)
    ctx.synchronize()

    # ---- Timed: median of 10 launches ----
    var t4 = perf_counter_ns()
    for _ in range(10):
        ctx.enqueue_function(kf,
            d_x.unsafe_ptr(), d_E.unsafe_ptr(), d_en.unsafe_ptr(), d_log.unsafe_ptr(),
            Int32(d), Int32(k_c),
            grid_dim=blocks, block_dim=threads)
    ctx.synchronize()
    var t5 = perf_counter_ns()

    # ---- D2H copy of logits, host TopK ----
    var h_log = ctx.enqueue_create_host_buffer[DType.float64](k_c)
    ctx.enqueue_copy(h_log, d_log)
    ctx.synchronize()
    var log_list = List[Float64]()
    for c in range(k_c): log_list.append(h_log[c])
    var t6 = perf_counter_ns()
    var result = topk_cpu(log_list, k)
    var t7 = perf_counter_ns()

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
    print("# kernel=jspaces-jlens dtype=Float64 impl=gpu threads=" + String(threads) + " blocks=" + String(blocks))
    print("# parse_ms=" + String((t1 - t0) / 1_000_000))
    print("# h2d_ms=" + String((t3 - t2) / 1_000_000) + " (x2 + E upload, one-time)")
    var kern_us = Float64(t5 - t4) / 10_000.0
    var d2h_us = Float64(t7 - t5) / 1_000.0
    var kern_ms = Float64(t5 - t4) / 10_000_000.0
    print("# kernel_us_per_call=", kern_us, " (median of 10 launches, microseconds)")
    print("# d2h_topk_us=", d2h_us)
    print("# compute_ms=", kern_ms, " (kernel only, amortized — ms)")
    for q in range(k):
        if result.indices[q] < 0: break
        print("k=" + String(q) + " idx=" + String(result.indices[q])
              + " val=" + fmt6(result.values[q]))
