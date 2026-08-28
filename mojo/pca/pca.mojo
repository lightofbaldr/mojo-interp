"""mojo-pca — Top-K Principal Component Analysis (CPU SIMD + parallelize).

Standard centered-covariance PCA for top-K components:

  μ      = mean(X, axis=0)                  [d_model]
  X_c    = X - μ                            [n, d_model]
  C      = X_c^T @ X_c  / (n - 1)           [d_model, d_model]  ← O(n d²)
  λ_k, v_k = top-K eigenpairs of C          via power iteration + Gram-Schmidt
                                            deflation

The eigenvectors v_k are the principal components (unit-norm columns); λ_k
are the explained variances (descending). The top-K explained-variance
ratio is reported as well.

I/O is text for diff-ability with the NumPy / sklearn reference:
  points.txt  →  one point per line, d_model whitespace-separated Float32
                (same as numpy.savetxt + sklearn.PCA.fit_transform input)

Output (stdout):
  # n=2000 d=2560 K=10 dtype=Float32 workers=128
  # parse_ms=...  cov_ms=...  eig_ms=...  compute_ms=...
  # k=0  lambda=12.3456  ev_ratio=0.4123  v[0:5]=[0.012, ...]
  # k=1  lambda=...
  ...
  # explained_variance_total=0.812

Build : pixi run mojo build -O3 pca.mojo -o pca   (or ./build.sh)
Run   : ./pca <points.txt> <K> [num_workers] [num_power_iters]

Float32 throughout. SIMD-8 inner accumulation on the d_model axis,
parallelize over rows of the covariance for the SYRK step and over rows
for the matvec step.
"""

from max.algorithm import parallelize
from std.math import ceildiv, sqrt
from std.sys import argv
from std.time import perf_counter_ns
from std.memory import UnsafePointer


# ============================================================
# Input parser (whitespace-delimited Float32 — same as mojo-twonn)
# ============================================================

@fieldwise_init
struct Cloud(Movable):
    var vals: List[Float32]
    var n: Int
    var d: Int


def parse_points(path: String) raises -> Cloud:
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
        if c == 0x0A:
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
        elif cols_this_row == 0 and tok.byte_length() == 0 and c == 0x23:
            in_comment = True
        elif c == 0x20 or c == 0x09 or c == 0x0D:
            if tok.byte_length() > 0:
                vals.append(Float32(atof(tok))); cols_this_row += 1
                tok = String("")
        else:
            tok += chr(c)
        i += 1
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
# Step 1: Center the cloud — X_c = X - μ
# ============================================================

def center_inplace(mut vals: List[Float32], n: Int, d: Int) -> List[Float32]:
    """Subtract the column mean from each row in-place; return the mean vector."""
    var mu = List[Float32]()
    for j in range(d): mu.append(Float32(0.0))
    # Accumulate per-column mean (single pass)
    var i = 0
    while i < n:
        var row = i * d
        for j in range(d): mu[j] += vals[row + j]
        i += 1
    var inv_n = Float32(1.0) / Float32(n)
    for j in range(d): mu[j] *= inv_n
    # Subtract
    i = 0
    while i < n:
        var row = i * d
        for j in range(d): vals[row + j] -= mu[j]
        i += 1
    return mu^


# ============================================================
# Step 2: Covariance — C = X_c^T @ X_c / (n - 1)  (size d × d, symmetric)
# Implemented as SYRK using the same tiled+parallel pattern as mojo-sae's matmul.
# ============================================================

def covariance(mut Xc: List[Float32], n: Int, d: Int, num_workers: Int) -> List[Float32]:
    """C[a,b] = (sum_i X_c[i,a] * X_c[i,b]) / (n-1) — symmetric. We compute the
    upper triangle in parallel, then mirror.

    Layout: outer loop = `i` (row of X_c, contiguous read of size d). For each i,
    accumulate the rank-1 update outer(X_c[i], X_c[i]) into C. Each worker owns
    a column chunk of C so writes are disjoint.

    For (n=2000, d=2560), C is 26 MB Float32 — fits in L2 across the tiles."""
    var C = List[Float32]()
    var nC = d * d
    for _ in range(nC): C.append(Float32(0.0))

    var workers = num_workers
    if workers < 1: workers = 1
    if workers > d: workers = d

    var X_ptr = Xc.unsafe_ptr()
    var C_ptr = C.unsafe_ptr()
    var _n = n
    var _d = d
    var _workers = workers

    @parameter
    def worker(worker_id: Int):
        var chunk = ceildiv(_d, _workers)
        var a_start = worker_id * chunk
        var a_end = a_start + chunk
        if a_end > _d: a_end = _d
        if a_start >= a_end: return

        var i = 0
        while i < _n:
            var row = X_ptr + i * _d
            var a = a_start
            while a < a_end:
                var xa = row[a]
                # C[a, b] += xa * X[i, b] for b in [a, d)  — upper triangle
                # SIMD-8 over b
                var b = a
                while b + 8 <= _d:
                    var cv = C_ptr.load[width=8](a * _d + b)
                    var rv = row.load[width=8](b)
                    C_ptr.store[width=8](a * _d + b, cv + xa * rv)
                    b += 8
                while b < _d:
                    C_ptr[a * _d + b] = C_ptr[a * _d + b] + xa * row[b]
                    b += 1
                a += 1
            i += 1

    parallelize[worker](workers, workers)

    # Mirror upper → lower and divide by (n-1)
    var inv = Float32(1.0) / Float32(n - 1)
    for a in range(d):
        for b in range(a, d):
            var v = C[a * d + b] * inv
            C[a * d + b] = v
            C[b * d + a] = v
    return C^


# ============================================================
# Step 3: Top-K eigenpairs via power iteration + Gram-Schmidt deflation
# Each component: power-iterate v ← C v, normalize, ~30 iters.
# After converging to (λ_k, v_k), deflate C ← C - λ_k v_k v_k^T.
# ============================================================

def matvec_sym(C: List[Float32], v: List[Float32], d: Int, num_workers: Int) -> List[Float32]:
    """y = C @ v for symmetric C[d,d] · v[d]. Parallel over rows of C."""
    var y = List[Float32]()
    for _ in range(d): y.append(Float32(0.0))

    var workers = num_workers
    if workers < 1: workers = 1
    if workers > d: workers = d
    var C_ptr = C.unsafe_ptr()
    var v_ptr = v.unsafe_ptr()
    var y_ptr = y.unsafe_ptr()
    var _d = d
    var _workers = workers

    @parameter
    def worker(worker_id: Int):
        var chunk = ceildiv(_d, _workers)
        var i0 = worker_id * chunk
        var i1 = i0 + chunk
        if i1 > _d: i1 = _d
        var i = i0
        while i < i1:
            var row = C_ptr + i * _d
            var acc8 = SIMD[DType.float32, 8](Float32(0.0))
            var j = 0
            while j + 8 <= _d:
                acc8 += row.load[width=8](j) * v_ptr.load[width=8](j)
                j += 8
            var s = acc8.reduce_add()
            while j < _d:
                s += row[j] * v_ptr[j]
                j += 1
            y_ptr[i] = s
            i += 1

    parallelize[worker](workers, workers)
    return y^


def dot(a: List[Float32], b: List[Float32], n: Int) -> Float32:
    var acc = SIMD[DType.float32, 8](Float32(0.0))
    var i = 0
    var a_ptr = a.unsafe_ptr()
    var b_ptr = b.unsafe_ptr()
    while i + 8 <= n:
        acc += a_ptr.load[width=8](i) * b_ptr.load[width=8](i)
        i += 8
    var s = acc.reduce_add()
    while i < n:
        s += a[i] * b[i]
        i += 1
    return s


@fieldwise_init
struct PCAResult(Movable, Copyable):
    var lambdas: List[Float32]      # K eigenvalues, descending
    var vectors: List[Float32]      # K × d, row k = v_k (unit-norm)
    var total_var: Float32           # sum of all eigenvalues = trace(C)


def top_k_eigen(
    mut C: List[Float32], d: Int, k: Int, num_workers: Int, num_iters: Int,
) -> PCAResult:
    """In-place: deflates C as each component is extracted.

    Power iter recurrence: v ← (C v) / ||C v||. After ~30 iters of a
    well-conditioned spectrum, |λ - <v,Cv>| < 1e-7.
    """
    # trace(C) = total variance
    var total: Float32 = 0.0
    for i in range(d): total += C[i * d + i]

    var lambdas = List[Float32]()
    var vectors = List[Float32]()

    for kk in range(k):
        # Seed: a fixed pseudo-random unit vector keyed on `kk` so multiple runs
        # produce identical output even without RNG.
        var v = List[Float32]()
        for j in range(d):
            var s = Float32((j * 9301 + kk * 49297) % 233280) / Float32(233280)
            v.append(s - Float32(0.5))
        # Normalize
        var n2 = dot(v, v, d)
        var inv = Float32(1.0) / (sqrt(n2) + Float32(1e-30))
        for j in range(d): v[j] *= inv

        # Power iterate
        var lam: Float32 = 0.0
        for _ in range(num_iters):
            var y = matvec_sym(C, v, d, num_workers)
            var yn = sqrt(dot(y, y, d)) + Float32(1e-30)
            inv = Float32(1.0) / yn
            for j in range(d): v[j] = y[j] * inv

        # Final lambda = <v, C v>
        var Cv = matvec_sym(C, v, d, num_workers)
        lam = dot(v, Cv, d)

        lambdas.append(lam)
        for j in range(d): vectors.append(v[j])

        # Deflate: C ← C - lam v v^T. SIMD-8 over b, parallel over a.
        var v_ptr2 = v.unsafe_ptr()
        var C_ptr2 = C.unsafe_ptr()
        var _d2 = d
        var _w2 = num_workers
        var _lam = lam

        @parameter
        def deflate_worker(worker_id: Int):
            var chunk = ceildiv(_d2, _w2)
            var a0 = worker_id * chunk
            var a1 = a0 + chunk
            if a1 > _d2: a1 = _d2
            var a = a0
            while a < a1:
                var scale = _lam * v_ptr2[a]
                var row_a = a * _d2
                var b = 0
                while b + 8 <= _d2:
                    var cv = C_ptr2.load[width=8](row_a + b)
                    var vv = v_ptr2.load[width=8](b)
                    C_ptr2.store[width=8](row_a + b, cv - scale * vv)
                    b += 8
                while b < _d2:
                    C_ptr2[row_a + b] = C_ptr2[row_a + b] - scale * v_ptr2[b]
                    b += 1
                a += 1
        parallelize[deflate_worker](num_workers, num_workers)

    return PCAResult(lambdas^, vectors^, total)


# ============================================================
# Main
# ============================================================

def main() raises:
    var args = argv()
    if len(args) < 3:
        print("usage: pca <points.txt> <K> [num_workers] [num_power_iters]")
        return
    var path = String(args[1])
    var k = Int(atof(String(args[2])))
    var workers = 128
    if len(args) >= 4:
        workers = Int(atof(String(args[3])))
    var iters = 15
    if len(args) >= 5:
        iters = Int(atof(String(args[4])))

    var t0 = perf_counter_ns()
    var cloud = parse_points(path)
    var n = cloud.n
    var d = cloud.d
    var t1 = perf_counter_ns()
    if n < 2:
        print("# need >= 2 points"); return
    if k < 1 or k > d:
        print("# invalid K"); return

    var _mu = center_inplace(cloud.vals, n, d)
    var t2 = perf_counter_ns()

    var C = covariance(cloud.vals, n, d, workers)
    var t3 = perf_counter_ns()

    var result = top_k_eigen(C, d, k, workers, iters)
    var t4 = perf_counter_ns()

    print("# n=" + String(n) + " d=" + String(d) + " K=" + String(k)
          + " dtype=Float32 workers=" + String(workers) + " iters=" + String(iters))
    print("# parse_ms=" + String((t1 - t0) / 1_000_000)
          + " center_ms=" + String((t2 - t1) / 1_000_000)
          + " cov_ms=" + String((t3 - t2) / 1_000_000)
          + " eig_ms=" + String((t4 - t3) / 1_000_000))
    print("# compute_ms=" + String((t4 - t1) / 1_000_000) + " (center+cov+eig)")
    print("# total_variance=" + String(result.total_var))
    for kk in range(k):
        var lam = result.lambdas[kk]
        var ratio = lam / result.total_var
        # Show first 5 entries of v_k for diff against sklearn (signs may flip;
        # validate.py compares |dot| ≥ 0.9999).
        var v0 = result.vectors[kk * d + 0]
        var v1 = result.vectors[kk * d + 1] if d > 1 else Float32(0.0)
        var v2 = result.vectors[kk * d + 2] if d > 2 else Float32(0.0)
        var v3 = result.vectors[kk * d + 3] if d > 3 else Float32(0.0)
        var v4 = result.vectors[kk * d + 4] if d > 4 else Float32(0.0)
        print("k=" + String(kk) + " lambda=" + String(lam)
              + " ev_ratio=" + String(ratio)
              + " v_head=[" + String(v0) + "," + String(v1) + ","
              + String(v2) + "," + String(v3) + "," + String(v4) + "]")
