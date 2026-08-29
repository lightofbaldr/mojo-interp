"""Live folded J-lens readout in Mojo — the one-matvec path (mojo/jspace).

The offline readout (jspaces_encode.mojo) is two matvecs (J_l·h then E·x) + a
nonlinear rmsnorm. fold_readout.py folds that into ONE precomputed matrix

    M_l = diag(1/||E_c||) · E · diag(g) · J_l        [K_c, D]
    b_l = M_l · h_ref                                 [K_c]   (foldable baseline)

so the live per-token readout is a single matvec + TopK, no rmsnorm:

    logit_c = (M_l · h)_c  -  b_l[c]                  # one contiguous-row dot per concept
    TopK    = top-K concepts by logit

The rmsnorm scalar 1/rms(J_l·h) is rank-invariant (scales all concepts equally),
so it is dropped: TopK(M_l·h) is IDENTICAL to the offline rownorm readout's TopK
(measured ranking-lossless: top-16 concept agreement = 1.0000 on real probes).

This is the resident kernel: load M_l, b_l ONCE, then read one activation h and
emit its concept readout. (The generation demo pipes one h per generated token.)

I/O is text for byte-exact diffability with validate_live.py (same fmt6 + Float64
reductions as jspaces_encode). To skip the baseline, pass a b_l file of zeros or
omit it.

Build : pixi run mojo build jlens_live.mojo -o jlens_live
Run   : ./jlens_live <M_l.txt> <h.txt> <K> [<b_l.txt>] [num_workers]
        M_l.txt : K_c rows x D cols, row-major, whitespace  (folded readout matrix)
        h.txt   : one vector, D values                       (the activation)
        b_l.txt : K_c values (OPTIONAL baseline; omit -> no subtract)
Output: same header + "k=.. idx=.. val=.." rows as jspaces_encode.
"""

from max.algorithm import parallelize
from std.math import ceildiv, sqrt
from std.sys import argv
from std.time import perf_counter_ns
from std.memory import UnsafePointer


# ============================================================
# Text parser (whitespace Float32, # comments) — identical to jspaces_encode.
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
                tok = String("")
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
    """Read a raw little-endian Float32 blob (numpy .tofile) — fast path for the
    full folded matrix (no char-by-char text parse). x86 is little-endian, matching
    numpy's default, so the byte layout maps 1:1."""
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


@fieldwise_init
struct TopKResult(Movable, Copyable):
    var indices: List[Int]
    var values: List[Float64]


# ============================================================
# Folded readout: logit_c = (M_l · h)_c - b_l[c]  ; then TopK
# Parallel over concept rows c (contiguous [K_c,D] row-major), SIMD-8 inner dot.
# Reductions in Float64 for byte-exact (6-dp) agreement with the NumPy oracle.
# ============================================================

def folded_readout(
    M64: List[Float64],      # readout matrix, PRE-promoted to Float64 ONCE by the caller (resident)
    h: List[Float32],
    b64: List[Float64],      # baseline, PRE-promoted (zeros if no baseline)
    d: Int,
    k_c: Int,
    k: Int,
    num_workers: Int,
) -> TopKResult:
    # Only the per-token activation is promoted here (cheap: D elements).
    var h64 = List[Float64]()
    for i in range(d):
        h64.append(Float64(h[i]))

    var logits = List[Float64]()
    for _ in range(k_c):
        logits.append(0.0)

    var workers = num_workers
    if workers < 1: workers = 1
    if workers > k_c: workers = k_c

    var M_ptr = M64.unsafe_ptr()
    var h_ptr = h64.unsafe_ptr()
    var b_ptr = b64.unsafe_ptr()
    var out_ptr = logits.unsafe_ptr()
    var _d = d
    var _k_c = k_c
    var _workers = workers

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
            var i = 0
            while i + 8 <= _d:
                acc += M_ptr.load[width=8](base + i) * h_ptr.load[width=8](i)
                i += 8
            var s = acc.reduce_add()
            while i < _d:
                s += M_ptr[base + i] * h_ptr[i]
                i += 1
            out_ptr[c] = s - b_ptr[c]
            c += 1

    parallelize[worker](workers, workers)

    # TopK via min-heap of size k (identical to jspaces_encode).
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
            # order by value descending, then concept index ascending — matches the
            # oracle's stable argsort so tied logits emit in the same order (byte-exact).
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
    # Separate flags (--dim=N) from positional args.
    var pos = List[String]()
    var dim = 0                       # 0 => single record (D inferred from h length)
    for ai in range(1, len(args)):
        var a = String(args[ai])
        if a.startswith("--dim="):
            dim = Int(atof(a.removeprefix("--dim=")))
        else:
            pos.append(a)
    if len(pos) < 3:
        print("usage: jlens_live <M_l.txt|.bin> <h.txt> <K> [<b_l.txt|.bin>] [num_workers] [--dim=D]")
        print("       M .bin => raw float32 (fast); h with --dim=D => T×D records, one readout each")
        return
    var M_path = pos[0]
    var h_path = pos[1]
    var k = Int(atof(pos[2]))

    # Optional b_l at position 3 iff it's a .txt/.bin path (else it's num_workers).
    var use_base = False
    var b_path = String("")
    var workers = 128
    var next_idx = 3
    if len(pos) > 3 and (pos[3].endswith(".txt") or pos[3].endswith(".bin")):
        use_base = True
        b_path = pos[3]
        next_idx = 4
    if len(pos) > next_idx:
        workers = Int(atof(pos[next_idx]))

    # M/b: binary (.bin) => fast raw-float32 load; else text parse.
    var t0 = perf_counter_ns()
    var M = parse_bin(M_path) if M_path.endswith(".bin") else parse_vec(M_path)
    var hall = parse_vec(h_path)
    var b = List[Float32]()
    if use_base:
        b = parse_bin(b_path) if b_path.endswith(".bin") else parse_vec(b_path)
    var t1 = perf_counter_ns()

    var d = dim if dim > 0 else len(hall)
    if d == 0 or len(M) % d != 0:
        print("# ERROR M shape mismatch: len(M)=", len(M), " not divisible by d=", d)
        return
    var k_c = len(M) // d
    if len(hall) % d != 0:
        print("# ERROR h length", len(hall), " not a multiple of d=", d)
        return
    var n_rec = len(hall) // d
    if use_base and len(b) != k_c:
        print("# ERROR b_l len mismatch: k_c=", k_c, " b=", len(b))
        return

    var base_s = String("on") if use_base else String("off")
    var rec_s = String("")
    if n_rec > 1:
        rec_s = " records=" + String(n_rec)
    print("# D=" + String(d) + " K_c=" + String(k_c) + " K=" + String(k)
          + " baseline=" + base_s + rec_s)
    print("# kernel=jspaces-jlens-live dtype=Float64 impl=cpu-simd8 workers=" + String(workers))

    # Promote M and the baseline to Float64 ONCE (the resident cost), reused per token.
    var M64 = List[Float64]()
    for i in range(len(M)):
        M64.append(Float64(M[i]))
    var b64 = List[Float64]()
    if use_base:
        for i in range(k_c):
            b64.append(Float64(b[i]))
    else:
        for _ in range(k_c):
            b64.append(0.0)
    var t2 = perf_counter_ns()
    print("# load_ms=" + String((t1 - t0) / 1_000_000)
          + " promote_ms=" + String((t2 - t1) / 1_000_000))

    # Process each record against the once-promoted M (the resident readout).
    for r in range(n_rec):
        var h = List[Float32]()
        var off = r * d
        for i in range(d):
            h.append(hall[off + i])
        var tr = perf_counter_ns()
        var result = folded_readout(M64, h, b64, d, k_c, k, workers)
        var tc = perf_counter_ns()
        if n_rec > 1:
            print("record=" + String(r) + " compute_us=" + String((tc - tr) / 1_000))
        else:
            print("# compute_us=" + String((tc - tr) / 1_000))
        for q in range(k):
            if result.indices[q] < 0: break
            print("k=" + String(q) + " idx=" + String(result.indices[q])
                  + " val=" + fmt6(result.values[q]))
