"""mojo-twonn — Facco 2017 Two-NN intrinsic dimensionality estimator.

For each point in an N-point cloud:
  r1 = distance to 1st nearest neighbor
  r2 = distance to 2nd nearest neighbor
  mu = r2 / r1                       (always >= 1)

Under the hypothesis that points are drawn locally from a manifold of intrinsic
dimension d, log(mu) follows an Exponential distribution with rate d. The
maximum-likelihood estimator is:

  d_hat = N_valid / sum_i log(mu_i)

where N_valid filters degenerate mu == 1 (duplicate points / NN-tie).

Reference: Facco, d'Errico, Rodriguez, Laio 2017 — "Estimating the intrinsic
dimension of datasets by a minimal neighborhood information."

Input : a text file of points, one per line, d whitespace-separated floats
        (same format as `numpy.savetxt`).
Output: a small report on stdout — n, d, N_valid, ID, parse_ms, compute_ms.

Build : pixi run mojo build two_nn.mojo -o two_nn      (or ./build.sh)
Run   : ./two_nn testdata/blobs.txt [num_workers]

Float32 throughout. Width-8 SIMD over coordinates. `parallelize()` over the
outer-i loop with per-worker partial accumulators reduced at the end.
"""

from max.algorithm import parallelize
from std.math import ceildiv
from std.math import log
from std.sys import argv
from std.time import perf_counter_ns
from std.memory import UnsafePointer


# ============================================================
# Input — same parser shape as mojo-tda h0.mojo, swapped to Float32
# ============================================================

@fieldwise_init
struct Cloud(Movable):
    """A parsed point cloud: row-major Float32 values, point count, dim."""
    var vals: List[Float32]
    var n: Int
    var d: Int


def parse_points(path: String) raises -> Cloud:
    """Parse a whitespace-delimited point cloud. Values are stored row-major
    in a flat List[Float32] of length n*d. The dimension d is inferred from
    the first non-empty line and asserted constant for every subsequent row.
    Lines starting with '#' are ignored (header / comment lines)."""
    var raw = List[UInt8]()
    with open(path, "r") as f:
        raw = f.read_bytes()
    var vals = List[Float32]()
    var ncols_first = 0
    var nrows = 0
    var cols_this_row = 0
    var tok = String("")
    var in_comment = False
    var i = 0
    while i < len(raw):
        var c = Int(raw[i])
        if c == 0x0A:  # newline
            if not in_comment:
                if tok.byte_length() > 0:
                    vals.append(Float32(atof(tok))); cols_this_row += 1
                    tok = String("")
                if cols_this_row > 0:
                    if nrows == 0:
                        ncols_first = cols_this_row
                    elif cols_this_row != ncols_first:
                        raise Error("inconsistent column count at row " + String(nrows))
                    nrows += 1
                    cols_this_row = 0
            in_comment = False
            tok = String("")
        elif in_comment:
            pass
        elif cols_this_row == 0 and tok.byte_length() == 0 and c == 0x23:  # '#'
            in_comment = True
        elif c == 0x20 or c == 0x09 or c == 0x0D:  # space / tab / CR
            if tok.byte_length() > 0:
                vals.append(Float32(atof(tok))); cols_this_row += 1
                tok = String("")
        else:
            tok += chr(c)
        i += 1
    # trailing token / row with no final newline
    if not in_comment:
        if tok.byte_length() > 0:
            vals.append(Float32(atof(tok))); cols_this_row += 1
        if cols_this_row > 0:
            if nrows == 0:
                ncols_first = cols_this_row
            elif cols_this_row != ncols_first:
                raise Error("inconsistent column count at trailing row")
            nrows += 1
    return Cloud(vals^, nrows, ncols_first)


# ============================================================
# (squared distance is inlined into the worker — see two_nn() below)
# ============================================================
# Two-NN estimator — parallelized over the outer-i loop
# ============================================================

@fieldwise_init
struct TwoNNResult(Movable, Copyable):
    """Output of the Two-NN MLE."""
    var id_hat: Float64
    var n_valid: Int
    var sum_log_mu: Float64


def two_nn(mut cloud: Cloud, num_workers: Int) -> TwoNNResult:
    """For each point, find r1² and r2² via brute-force NN scan, accumulate
    (1/2)·log(r2²/r1²) per worker, then reduce across workers."""
    var n = cloud.n
    var d = cloud.d
    if n < 3:
        return TwoNNResult(Float64(0.0), 0, Float64(0.0))

    var workers = num_workers
    if workers < 1: workers = 1
    if workers > n: workers = n

    # Per-worker partial accumulators (no shared mutable state in the worker).
    var partial_sum = List[Float64]()
    var partial_valid = List[Int]()
    for _ in range(workers):
        partial_sum.append(0.0)
        partial_valid.append(0)

    var vals_ptr = cloud.vals.unsafe_ptr()
    var sum_ptr = partial_sum.unsafe_ptr()
    var valid_ptr = partial_valid.unsafe_ptr()

    var _n = n
    var _d = d
    var _workers = workers

    @parameter
    def worker(worker_id: Int):
        var chunk = ceildiv(_n, _workers)
        var start = worker_id * chunk
        var end = start + chunk
        if end > _n: end = _n
        var local_sum: Float64 = 0.0
        var local_valid: Int = 0
        var i = start
        while i < end:
            var d1: Float32 = Float32(1e30)
            var d2: Float32 = Float32(1e30)
            var pi = vals_ptr + i * _d
            var j = 0
            while j < _n:
                if j == i:
                    j += 1
                    continue
                var pj = vals_ptr + j * _d
                # inline SIMD width-8 squared distance
                var acc = SIMD[DType.float32, 8](Float32(0.0))
                var k = 0
                while k + 8 <= _d:
                    var a = SIMD[DType.float32, 8](
                        pi[k], pi[k+1], pi[k+2], pi[k+3],
                        pi[k+4], pi[k+5], pi[k+6], pi[k+7])
                    var b = SIMD[DType.float32, 8](
                        pj[k], pj[k+1], pj[k+2], pj[k+3],
                        pj[k+4], pj[k+5], pj[k+6], pj[k+7])
                    var diff = a - b
                    acc += diff * diff
                    k += 8
                var dist = acc.reduce_add()
                while k < _d:
                    var dd = pi[k] - pj[k]
                    dist += dd * dd
                    k += 1
                if dist < d1:
                    d2 = d1
                    d1 = dist
                elif dist < d2:
                    d2 = dist
                j += 1
            if d1 > Float32(0.0) and d2 > d1:
                var ratio = Float64(d2) / Float64(d1)
                local_sum += 0.5 * log(ratio)
                local_valid += 1
            i += 1
        sum_ptr[worker_id] = local_sum
        valid_ptr[worker_id] = local_valid

    parallelize[worker](workers, workers)

    var sum_log_mu: Float64 = 0.0
    var n_valid: Int = 0
    for w in range(workers):
        sum_log_mu += partial_sum[w]
        n_valid += partial_valid[w]
    if n_valid < 1 or sum_log_mu <= 0.0:
        return TwoNNResult(Float64(0.0), n_valid, sum_log_mu)
    return TwoNNResult(Float64(n_valid) / sum_log_mu, n_valid, sum_log_mu)


# ============================================================
# Main
# ============================================================

def main() raises:
    var args = argv()
    if len(args) < 2:
        print("usage: two_nn <points.txt> [num_workers]")
        return
    var path = String(args[1])
    var workers = 128  # default worker count; pass argv[2] to override
    if len(args) >= 3:
        workers = Int(atof(String(args[2])))
    var t0 = perf_counter_ns()
    var cloud = parse_points(path)
    var t1 = perf_counter_ns()
    var result = two_nn(cloud, workers)
    var t2 = perf_counter_ns()

    print("# n_points=" + String(cloud.n) + " d=" + String(cloud.d))
    print("# estimator=facco-2017-two-nn-mle dtype=Float32 simd=8 workers="
          + String(workers))
    print("# n_valid=" + String(result.n_valid)
          + " (filtered duplicate-NN and tie cases)")
    print("# sum_log_mu=" + String(result.sum_log_mu))
    print("# parse_ms=" + String((t1 - t0) / 1_000_000))
    print("# compute_ms=" + String((t2 - t1) / 1_000_000))
    print("ID=" + String(result.id_hat))
