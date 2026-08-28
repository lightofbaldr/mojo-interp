"""
SIPIT Scorer v6 — Batch nearest-neighbor with Python I/O, Mojo compute.
Copies data to Mojo-owned memory to avoid Python GC issues, then
SIMD-vectorized parallel scoring.

Usage: pixi run mojo run sipit_scorer.mojo -- <emb.npy> <act.npy> <out_prefix>
"""
from std.python import Python
from std.memory import UnsafePointer, alloc
from std.time import perf_counter_ns
from std.math import sqrt
from std.algorithm import parallelize

comptime SIMD_WIDTH = 16
comptime NUM_WORKERS = 20


def main() raises:
    from std.sys import argv
    var args = argv()
    if len(args) < 4:
        print("Usage: sipit_scorer <emb.npy> <act.npy> <out_prefix>")
        return

    var np = Python.import_module("numpy")
    print("=== SIPIT Scorer v6 ===")

    # Load via numpy
    var emb_np = np.load(args[1]).astype(np.float32)
    var act_np = np.load(args[2]).astype(np.float32)
    var n_embs = Int(py=emb_np.shape[0])
    var dim = Int(py=emb_np.shape[1])
    var n_tokens = Int(py=act_np.shape[0])
    print("Embs:", n_embs, "x", dim, " Acts:", n_tokens, "x", dim)

    # Copy to Mojo-owned memory
    var n_emb_floats = n_embs * dim
    var n_act_floats = n_tokens * dim
    var emb = alloc[Float32](n_emb_floats)
    var act = alloc[Float32](n_act_floats)

    var src_e = UnsafePointer[Float32, MutExternalOrigin](unsafe_from_address=Int(py=emb_np.ctypes.data))
    var src_a = UnsafePointer[Float32, MutExternalOrigin](unsafe_from_address=Int(py=act_np.ctypes.data))
    for i in range(n_emb_floats):
        emb[i] = src_e[i]
    for i in range(n_act_floats):
        act[i] = src_a[i]
    print("Copied to Mojo memory")

    # Free numpy arrays to save RAM
    _ = emb_np
    _ = act_np

    # Precompute embedding norms
    var emb_norms_sq = alloc[Float32](n_embs)
    var emb_norms = alloc[Float32](n_embs)
    var total_norm: Float64 = 0.0

    for i in range(n_embs):
        var nsq: Float32 = 0.0
        var off = i * dim
        for j in range(0, dim, SIMD_WIDTH):
            var v = emb.load[width=SIMD_WIDTH](off + j)
            nsq += (v * v).reduce_add()
        emb_norms_sq[i] = nsq
        var n = sqrt(nsq)
        emb_norms[i] = n
        total_norm += Float64(n)

    var mean_norm = Float32(total_norm / Float64(n_embs))
    print("Norms ready, mean =", mean_norm)

    # Output arrays
    var out_l2 = alloc[Float32](n_tokens)
    var out_cos = alloc[Float32](n_tokens)
    var out_nd = alloc[Float32](n_tokens)

    # Score
    print("Scoring", n_tokens, "x", n_embs, "...")
    var t0 = perf_counter_ns()

    @parameter
    def score_token(t: Int):
        var a_off = t * dim
        var a_nsq: Float32 = 0.0
        for j in range(0, dim, SIMD_WIDTH):
            var v = act.load[width=SIMD_WIDTH](a_off + j)
            a_nsq += (v * v).reduce_add()
        var a_norm = sqrt(a_nsq)
        var a_inv = Float32(1.0) / (a_norm + Float32(1e-8))

        var best_l2: Float32 = 1e30
        var best_cos: Float32 = -1.0

        for i in range(n_embs):
            var dot_v = SIMD[DType.float32, SIMD_WIDTH](0.0)
            var e_off = i * dim
            for j in range(0, dim, SIMD_WIDTH):
                dot_v = dot_v.fma(act.load[width=SIMD_WIDTH](a_off + j),
                                  emb.load[width=SIMD_WIDTH](e_off + j))
            var dot = dot_v.reduce_add()
            var l2sq = a_nsq + emb_norms_sq[i] - Float32(2.0) * dot
            if l2sq < best_l2:
                best_l2 = l2sq
            var cs = dot * a_inv / (emb_norms[i] + Float32(1e-8))
            if cs > best_cos:
                best_cos = cs

        out_l2[t] = sqrt(max(best_l2, Float32(0.0)))
        out_cos[t] = Float32(1.0) - best_cos
        out_nd[t] = a_norm - mean_norm

    parallelize[score_token](n_tokens, NUM_WORKERS)

    var ms = (perf_counter_ns() - t0) // 1_000_000
    print("Done in", ms, "ms")

    # Save via numpy
    var r_l2 = np.zeros(n_tokens, dtype=np.float32)
    var r_cos = np.zeros(n_tokens, dtype=np.float32)
    var r_nd = np.zeros(n_tokens, dtype=np.float32)
    var d_l2 = UnsafePointer[Float32, MutExternalOrigin](unsafe_from_address=Int(py=r_l2.ctypes.data))
    var d_cos = UnsafePointer[Float32, MutExternalOrigin](unsafe_from_address=Int(py=r_cos.ctypes.data))
    var d_nd = UnsafePointer[Float32, MutExternalOrigin](unsafe_from_address=Int(py=r_nd.ctypes.data))
    for i in range(n_tokens):
        d_l2[i] = out_l2[i]
        d_cos[i] = out_cos[i]
        d_nd[i] = out_nd[i]

    np.savez_compressed(String(args[3]) + "_scores.npz", l2=r_l2, cosine=r_cos, norm_delta=r_nd)
    print("L2 mean:", r_l2.mean(), " Cosine mean:", r_cos.mean())
    print("Saved:", String(args[3]) + "_scores.npz")

    emb.free()
    act.free()
    emb_norms_sq.free()
    emb_norms.free()
    out_l2.free()
    out_cos.free()
    out_nd.free()
