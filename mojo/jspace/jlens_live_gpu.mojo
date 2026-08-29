"""mojo-jspaces — LIVE folded J-lens readout on the GPU (the true µs in-kernel path).

The folded readout logit_c = (M_l·h)_c - b_l[c] (see jlens_live.mojo),
run on the GPU with the readout matrix M_l RESIDENT: uploaded ONCE, then each token is
h-upload (tiny) + one kernel launch + a K_c D2H + host TopK. That per-token launch is the
zero-marginal-cost in-kernel readout — reported as kernel_us_per_token.

Decode kernel: one thread owns C_PER_THREAD adjacent concept rows; 8 independent Float64
accumulators hide FMA latency; each row is a contiguous D-vector dotted with h. logit_c =
acc_c - b[c]. rownorm + rmsnorm are already folded into M_l by the offline fold step, so the
kernel is a bare matvec minus the foldable baseline. Float64 accumulation → byte-exact (6dp)
vs the numpy oracle and the CPU kernel. K_c must be a multiple of C_PER_THREAD.

Build : pixi run mojo build -O3 jlens_live_gpu.mojo -o jlens_live_gpu
Run   : ./jlens_live_gpu <M_l.txt|.bin> <h.txt> <K> [<b_l.txt|.bin>] [--dim=D]
        M .bin => raw float32 (fast); h with --dim=D => T×D records, one readout each.
"""

from std.math import sqrt
from std.sys import argv
from std.time import perf_counter_ns
from std.memory import UnsafePointer
from std.gpu.primitives import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceContext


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


def parse_bin(path: String) raises -> List[Float32]:
    """Raw little-endian Float32 blob (numpy .tofile) — fast full-matrix load."""
    var raw = List[UInt8]()
    with open(path, "r") as f:
        raw = f.read_bytes()
    var n = len(raw) // 4
    var vals = List[Float32]()
    var p = raw.unsafe_ptr().bitcast[Float32]()
    for i in range(n):
        vals.append(p[i])
    return vals^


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


alias C_PER_THREAD = 8


def jlens_live_kernel(
    h:      UnsafePointer[Float64, MutAnyOrigin],
    M:      UnsafePointer[Float64, MutAnyOrigin],
    b:      UnsafePointer[Float64, MutAnyOrigin],
    logits: UnsafePointer[Float64, MutAnyOrigin],
    d_arg: Int32,
    k_c_arg: Int32,
):
    """logit_c = (M_c · h) - b[c], for C_PER_THREAD adjacent rows per thread."""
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
        var hi = h[i]
        a0 += hi * M[b0 + i]
        a1 += hi * M[b1 + i]
        a2 += hi * M[b2 + i]
        a3 += hi * M[b3 + i]
        a4 += hi * M[b4 + i]
        a5 += hi * M[b5 + i]
        a6 += hi * M[b6 + i]
        a7 += hi * M[b7 + i]
        i += 1

    logits[c0    ] = a0 - b[c0    ]
    logits[c0 + 1] = a1 - b[c0 + 1]
    logits[c0 + 2] = a2 - b[c0 + 2]
    logits[c0 + 3] = a3 - b[c0 + 3]
    logits[c0 + 4] = a4 - b[c0 + 4]
    logits[c0 + 5] = a5 - b[c0 + 5]
    logits[c0 + 6] = a6 - b[c0 + 6]
    logits[c0 + 7] = a7 - b[c0 + 7]


def jlens_live_kernel_f32(
    h:      UnsafePointer[Float32, MutAnyOrigin],
    M:      UnsafePointer[Float32, MutAnyOrigin],
    b:      UnsafePointer[Float32, MutAnyOrigin],
    logits: UnsafePointer[Float32, MutAnyOrigin],
    d_arg: Int32,
    k_c_arg: Int32,
):
    """Float32 fast path — same math, Float32 accumulation. Not byte-exact vs the
    Float64 oracle (that is the jlens_live.mojo / f64 kernel's job); validated on
    TopK-INDEX agreement (the interp result). This is the µs-scale in-kernel readout:
    FP32 removes the ~64× GPU FP64 penalty and halves resident memory."""
    var tid = block_idx.x * block_dim.x + thread_idx.x
    var d = Int(d_arg)
    var k_c = Int(k_c_arg)
    var c0 = tid * C_PER_THREAD
    if c0 >= k_c: return

    var a0: Float32 = 0.0
    var a1: Float32 = 0.0
    var a2: Float32 = 0.0
    var a3: Float32 = 0.0
    var a4: Float32 = 0.0
    var a5: Float32 = 0.0
    var a6: Float32 = 0.0
    var a7: Float32 = 0.0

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
        var hi = h[i]
        a0 += hi * M[b0 + i]
        a1 += hi * M[b1 + i]
        a2 += hi * M[b2 + i]
        a3 += hi * M[b3 + i]
        a4 += hi * M[b4 + i]
        a5 += hi * M[b5 + i]
        a6 += hi * M[b6 + i]
        a7 += hi * M[b7 + i]
        i += 1

    logits[c0    ] = a0 - b[c0    ]
    logits[c0 + 1] = a1 - b[c0 + 1]
    logits[c0 + 2] = a2 - b[c0 + 2]
    logits[c0 + 3] = a3 - b[c0 + 3]
    logits[c0 + 4] = a4 - b[c0 + 4]
    logits[c0 + 5] = a5 - b[c0 + 5]
    logits[c0 + 6] = a6 - b[c0 + 6]
    logits[c0 + 7] = a7 - b[c0 + 7]


@fieldwise_init
struct TopKResult(Movable, Copyable):
    var indices: List[Int]
    var values: List[Float64]


def topk_cpu(logits: List[Float64], k: Int) -> TopKResult:
    """Min-heap of size k; final order = value desc, then concept index asc (matches
    the numpy oracle's stable argsort, so tied logits emit byte-identically)."""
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
        var best_c: Int = 0
        for q in range(k):
            if not used[q]:
                if heap_val[q] > bv or (heap_val[q] == bv and heap_idx[q] < best_c):
                    bv = heap_val[q]
                    best = q
                    best_c = heap_idx[q]
        if best < 0: break
        used[best] = True
        out_idx[slot] = heap_idx[best]
        out_val[slot] = heap_val[best]

    return TopKResult(out_idx^, out_val^)


def main() raises:
    var args = argv()
    var pos = List[String]()
    var dim = 0
    var fp32 = False
    for ai in range(1, len(args)):
        var a = String(args[ai])
        if a.startswith("--dim="):
            dim = Int(atof(a.removeprefix("--dim=")))
        elif a == "--fp32":
            fp32 = True
        else:
            pos.append(a)
    if len(pos) < 3:
        print("usage: jlens_live_gpu <M_l.txt|.bin> <h.txt> <K> [<b_l.txt|.bin>] [--dim=D]")
        return
    var M_path = pos[0]
    var h_path = pos[1]
    var k = Int(atof(pos[2]))
    var use_base = False
    var b_path = String("")
    if len(pos) > 3 and (pos[3].endswith(".txt") or pos[3].endswith(".bin")):
        use_base = True
        b_path = pos[3]

    var t0 = perf_counter_ns()
    var M = parse_bin(M_path) if M_path.endswith(".bin") else parse_vec(M_path)
    var hall = parse_vec(h_path)
    var bvec = List[Float32]()
    if use_base:
        bvec = parse_bin(b_path) if b_path.endswith(".bin") else parse_vec(b_path)
    var t1 = perf_counter_ns()

    var d = dim if dim > 0 else len(hall)
    if d == 0 or len(M) % d != 0:
        print("# ERROR M shape mismatch len(M)=", len(M), " d=", d); return
    var k_c = len(M) // d
    if k_c % C_PER_THREAD != 0:
        print("# ERROR K_c=", k_c, " must be a multiple of C_PER_THREAD=", C_PER_THREAD); return
    if len(hall) % d != 0:
        print("# ERROR h length", len(hall), " not a multiple of d=", d); return
    var n_rec = len(hall) // d
    if use_base and len(bvec) != k_c:
        print("# ERROR b_l len mismatch k_c=", k_c, " b=", len(bvec)); return

    # ================= Float32 fast path (µs-scale) =================
    if fp32:
        var ctx32 = DeviceContext()
        var d_M32   = ctx32.enqueue_create_buffer[DType.float32](k_c * d)
        var d_b32   = ctx32.enqueue_create_buffer[DType.float32](k_c)
        var d_h32   = ctx32.enqueue_create_buffer[DType.float32](d)
        var d_log32 = ctx32.enqueue_create_buffer[DType.float32](k_c)
        var hb_M32 = ctx32.enqueue_create_host_buffer[DType.float32](k_c * d)
        var hb_b32 = ctx32.enqueue_create_host_buffer[DType.float32](k_c)
        for i in range(k_c * d): hb_M32[i] = M[i]
        for c in range(k_c): hb_b32[c] = bvec[c] if use_base else Float32(0.0)
        ctx32.enqueue_copy(d_M32, hb_M32)
        ctx32.enqueue_copy(d_b32, hb_b32)
        ctx32.synchronize()
        var t2a = perf_counter_ns()
        var kf32 = ctx32.compile_function[jlens_live_kernel_f32]()
        var threads32 = 128
        var nt32 = (k_c + C_PER_THREAD - 1) // C_PER_THREAD
        var blocks32 = (nt32 + threads32 - 1) // threads32
        var rec_s32 = String("")
        if n_rec > 1:
            rec_s32 = " records=" + String(n_rec)
        print("# D=" + String(d) + " K_c=" + String(k_c) + " K=" + String(k)
              + " baseline=" + (String("on") if use_base else String("off")) + rec_s32)
        print("# kernel=jspaces-jlens-live dtype=Float32 impl=gpu-fast threads=" + String(threads32) + " blocks=" + String(blocks32))
        print("# load_ms=" + String((t1 - t0) / 1_000_000) + " resident_upload_ms=" + String((t2a - t1) / 1_000_000))
        var hb_h32 = ctx32.enqueue_create_host_buffer[DType.float32](d)
        var hb_l32 = ctx32.enqueue_create_host_buffer[DType.float32](k_c)
        # warmup (compile/launch overhead excluded from the reported per-token time)
        for i in range(d): hb_h32[i] = M[i]  # any D-vector
        ctx32.enqueue_copy(d_h32, hb_h32)
        ctx32.enqueue_function(kf32, d_h32.unsafe_ptr(), d_M32.unsafe_ptr(), d_b32.unsafe_ptr(),
            d_log32.unsafe_ptr(), Int32(d), Int32(k_c), grid_dim=blocks32, block_dim=threads32)
        ctx32.synchronize()
        for r in range(n_rec):
            var off = r * d
            for i in range(d): hb_h32[i] = hall[off + i]
            var tr = perf_counter_ns()
            ctx32.enqueue_copy(d_h32, hb_h32)
            ctx32.enqueue_function(kf32, d_h32.unsafe_ptr(), d_M32.unsafe_ptr(), d_b32.unsafe_ptr(),
                d_log32.unsafe_ptr(), Int32(d), Int32(k_c), grid_dim=blocks32, block_dim=threads32)
            ctx32.synchronize()
            var tk = perf_counter_ns()
            ctx32.enqueue_copy(hb_l32, d_log32)
            ctx32.synchronize()
            var ll = List[Float64]()
            for c in range(k_c): ll.append(Float64(hb_l32[c]))
            var res = topk_cpu(ll, k)
            var td = perf_counter_ns()
            if n_rec > 1:
                print("record=" + String(r) + " kernel_us=" + String((tk - tr) / 1_000)
                      + " d2h_topk_us=" + String((td - tk) / 1_000))
            else:
                print("# kernel_us=" + String((tk - tr) / 1_000) + " d2h_topk_us=" + String((td - tk) / 1_000))
            for q in range(k):
                if res.indices[q] < 0: break
                print("k=" + String(q) + " idx=" + String(res.indices[q]) + " val=" + fmt6(res.values[q]))
        return

    # ---- GPU: upload M and b ONCE (resident) — Float64 byte-exact reference path ----
    var ctx = DeviceContext()
    var d_M   = ctx.enqueue_create_buffer[DType.float64](k_c * d)
    var d_b   = ctx.enqueue_create_buffer[DType.float64](k_c)
    var d_h   = ctx.enqueue_create_buffer[DType.float64](d)
    var d_log = ctx.enqueue_create_buffer[DType.float64](k_c)

    var hb_M = ctx.enqueue_create_host_buffer[DType.float64](k_c * d)
    var hb_b = ctx.enqueue_create_host_buffer[DType.float64](k_c)
    for i in range(k_c * d): hb_M[i] = Float64(M[i])
    for c in range(k_c): hb_b[c] = Float64(bvec[c]) if use_base else Float64(0.0)
    ctx.enqueue_copy(d_M, hb_M)
    ctx.enqueue_copy(d_b, hb_b)
    ctx.synchronize()
    var t2 = perf_counter_ns()

    var kf = ctx.compile_function[jlens_live_kernel]()
    var threads = 128
    var num_threads = (k_c + C_PER_THREAD - 1) // C_PER_THREAD
    var blocks = (num_threads + threads - 1) // threads

    var base_s = String("on") if use_base else String("off")
    var rec_s = String("")
    if n_rec > 1:
        rec_s = " records=" + String(n_rec)
    print("# D=" + String(d) + " K_c=" + String(k_c) + " K=" + String(k) + " baseline=" + base_s + rec_s)
    print("# kernel=jspaces-jlens-live dtype=Float64 impl=gpu threads=" + String(threads) + " blocks=" + String(blocks))
    print("# load_ms=" + String((t1 - t0) / 1_000_000) + " resident_upload_ms=" + String((t2 - t1) / 1_000_000))

    var hb_h = ctx.enqueue_create_host_buffer[DType.float64](d)
    var hb_log = ctx.enqueue_create_host_buffer[DType.float64](k_c)

    for r in range(n_rec):
        var off = r * d
        for i in range(d): hb_h[i] = Float64(hall[off + i])
        var tr = perf_counter_ns()
        ctx.enqueue_copy(d_h, hb_h)
        ctx.enqueue_function(kf,
            d_h.unsafe_ptr(), d_M.unsafe_ptr(), d_b.unsafe_ptr(), d_log.unsafe_ptr(),
            Int32(d), Int32(k_c), grid_dim=blocks, block_dim=threads)
        ctx.synchronize()
        var tk = perf_counter_ns()
        ctx.enqueue_copy(hb_log, d_log)
        ctx.synchronize()
        var log_list = List[Float64]()
        for c in range(k_c): log_list.append(hb_log[c])
        var result = topk_cpu(log_list, k)
        var td = perf_counter_ns()
        if n_rec > 1:
            print("record=" + String(r) + " kernel_us=" + String((tk - tr) / 1_000)
                  + " d2h_topk_us=" + String((td - tk) / 1_000))
        else:
            print("# kernel_us=" + String((tk - tr) / 1_000)
                  + " d2h_topk_us=" + String((td - tk) / 1_000))
        for q in range(k):
            if result.indices[q] < 0: break
            print("k=" + String(q) + " idx=" + String(result.indices[q])
                  + " val=" + fmt6(result.values[q]))
