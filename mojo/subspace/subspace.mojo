"""mojo-subspace — top-k SVD basis + principal-angles primitives over
residual-stream activation clouds.

Validated bit-close (1e-5 fp32 ULP-ish) against a NumPy reference and
scipy.linalg.subspace_angles.

Algorithm choices:
  - top_k_basis uses the Gram-matrix shortcut for tall-thin X (d >> n):
      G  = X @ X.T          (n × n)   ← small
      G  = U Λ U.T          (Jacobi)
      vᵢ = X.T uᵢ / ‖X.T uᵢ‖           ← top-k right singular vec
    For our shapes (n≈50, d=5376) the dominant cost is the d-axis SIMD
    inner products (Gram + back-project), all SIMD-16 over Float32.
  - principal_angles uses M = A.T @ B; angles = arccos(clip(σ_i(M))).
    For k≤16, M is tiny (k×k) so we Jacobi-eigendecompose M.T @ M and take
    sqrt(eigenvalue) as the singular value — no second SVD primitive needed.
  - Jacobi eigendecomposition for symmetric matrices: classical cyclic-sweep,
    Float64 throughout (precision matters; matrix is small so cost is fine).

Numerical posture:
  - Storage Float32; accumulation Float64 for inner products + eigendecomps.
  - Singular values clipped to [-1, 1] before arccos for floating-point safety
    (matches the Python ref).

Build:
  pixi run mojo build src/subspace.mojo -o subspace

CLI:
  ./subspace pairdist <cloud_a.txt> <cloud_b.txt> [k=1] [metric=sin_theta1]
  ./subspace basis    <cloud.txt>    [k=1] [center=0]
"""

from max.algorithm import parallelize
from std.math import sqrt, acos, cos, sin
from std.sys import argv
from std.time import perf_counter_ns
from std.memory import UnsafePointer

# Concrete-origin pointer aliases for @export FFI surface.
# Per Mojo 1.0, @export functions can't use parametric origin (`_`);
# concrete `MutAnyOrigin` is the C-FFI-compatible choice. Matches the
# shared-library (.so) FFI export pattern.
comptime FPtr = UnsafePointer[Float32, MutAnyOrigin]
comptime IPtr = UnsafePointer[Int32, MutAnyOrigin]


# ============================================================
# Input — same text-file parser as mojo-twonn, swapped to Float32
# ============================================================

@fieldwise_init
struct Cloud(Movable):
    """A parsed point cloud: row-major Float32, n rows × d cols."""
    var vals: List[Float32]
    var n: Int
    var d: Int


def parse_points(path: String) raises -> Cloud:
    """Parse whitespace-delimited point cloud. Same format as numpy.savetxt.
    Lines starting with '#' are treated as comments."""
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
# Small dense matrix — Float64 storage, row-major
# ============================================================

@fieldwise_init
struct Mat(Movable, Copyable):
    """Small dense Float64 row-major matrix."""
    var data: List[Float64]
    var rows: Int
    var cols: Int

    def get(self, r: Int, c: Int) -> Float64:
        return self.data[r * self.cols + c]

    def set(mut self, r: Int, c: Int, v: Float64):
        self.data[r * self.cols + c] = v


def mat_zeros(rows: Int, cols: Int) -> Mat:
    var data = List[Float64]()
    for _ in range(rows * cols):
        data.append(0.0)
    return Mat(data^, rows, cols)


def mat_eye(n: Int) -> Mat:
    var M = mat_zeros(n, n)
    for i in range(n):
        M.set(i, i, 1.0)
    return M^


# ============================================================
# Gram matrix G = X @ X.T  (n × n) — SIMD-16 inner product
# ============================================================

def gram_matrix(cloud: Cloud, centered: Bool) -> Mat:
    """G[i, j] = <X[i], X[j]> in Float64. If centered, subtract column mean
    from X first (computed in Float64 for stability).

    The d-axis inner product is the hotspot; SIMD-16 over Float32 with
    Float64 reduction."""
    var n = cloud.n
    var d = cloud.d
    var G = mat_zeros(n, n)
    var vals_ptr = cloud.vals.unsafe_ptr()

    # Compute column means in Float64 if centered
    var col_mean = List[Float64]()
    for _ in range(d):
        col_mean.append(0.0)
    if centered:
        for r in range(n):
            for c in range(d):
                col_mean[c] += Float64(vals_ptr[r * d + c])
        var inv_n = 1.0 / Float64(n)
        for c in range(d):
            col_mean[c] *= inv_n

    var mean_ptr = col_mean.unsafe_ptr()
    var _n = n
    var _d = d
    var _centered = centered

    # Parallel over rows i; compute upper triangle of G then mirror.
    var workers = 16
    if workers > n:
        workers = n
    if workers < 1:
        workers = 1

    var scratch = List[Float64]()
    for _ in range(n * n):
        scratch.append(0.0)
    var scratch_ptr = scratch.unsafe_ptr()

    var _workers = workers

    @parameter
    def worker(worker_id: Int):
        var chunk = (_n + _workers - 1) // _workers
        var start = worker_id * chunk
        var end = start + chunk
        if end > _n: end = _n
        var i = start
        while i < end:
            var pi = vals_ptr + i * _d
            var j = i
            while j < _n:
                var pj = vals_ptr + j * _d
                # SIMD-16 dot product, Float64 accumulator
                var acc = Float64(0.0)
                var k = 0
                while k + 16 <= _d:
                    var a = SIMD[DType.float32, 16](
                        pi[k+0], pi[k+1], pi[k+2], pi[k+3],
                        pi[k+4], pi[k+5], pi[k+6], pi[k+7],
                        pi[k+8], pi[k+9], pi[k+10], pi[k+11],
                        pi[k+12], pi[k+13], pi[k+14], pi[k+15])
                    var b = SIMD[DType.float32, 16](
                        pj[k+0], pj[k+1], pj[k+2], pj[k+3],
                        pj[k+4], pj[k+5], pj[k+6], pj[k+7],
                        pj[k+8], pj[k+9], pj[k+10], pj[k+11],
                        pj[k+12], pj[k+13], pj[k+14], pj[k+15])
                    if _centered:
                        var ma = SIMD[DType.float32, 16](
                            Float32(mean_ptr[k+0]), Float32(mean_ptr[k+1]),
                            Float32(mean_ptr[k+2]), Float32(mean_ptr[k+3]),
                            Float32(mean_ptr[k+4]), Float32(mean_ptr[k+5]),
                            Float32(mean_ptr[k+6]), Float32(mean_ptr[k+7]),
                            Float32(mean_ptr[k+8]), Float32(mean_ptr[k+9]),
                            Float32(mean_ptr[k+10]), Float32(mean_ptr[k+11]),
                            Float32(mean_ptr[k+12]), Float32(mean_ptr[k+13]),
                            Float32(mean_ptr[k+14]), Float32(mean_ptr[k+15]))
                        a = a - ma
                        b = b - ma
                    var prod = a * b
                    for li in range(16):
                        acc += Float64(prod[li])
                    k += 16
                # tail
                while k < _d:
                    var av = Float64(pi[k])
                    var bv = Float64(pj[k])
                    if _centered:
                        av -= mean_ptr[k]
                        bv -= mean_ptr[k]
                    acc += av * bv
                    k += 1
                scratch_ptr[i * _n + j] = acc
                if i != j:
                    scratch_ptr[j * _n + i] = acc
                j += 1
            i += 1

    parallelize[worker](workers, workers)

    for i in range(n):
        for j in range(n):
            G.set(i, j, scratch[i * n + j])
    return G^


# ============================================================
# Jacobi eigendecomposition for symmetric matrices
# ============================================================

def jacobi_eigen(A_in: Mat, max_sweeps: Int = 64,
                tol: Float64 = 1e-14) -> Tuple[List[Float64], Mat]:
    """Symmetric Jacobi eigendecomposition.

    Args:
        A_in: symmetric (n, n) matrix in Float64
        max_sweeps: max cyclic Jacobi sweeps; ~30 plenty for n ≤ 100
        tol: convergence threshold on off-diagonal mass

    Returns:
        (eigvalues_descending, eigvectors_columns_descending)
        eigvalues sorted descending; eigvectors aligned columns.
    """
    var n = A_in.rows
    var A = mat_zeros(n, n)
    for i in range(n):
        for j in range(n):
            A.set(i, j, A_in.get(i, j))
    var V = mat_eye(n)

    var sweep = 0
    while sweep < max_sweeps:
        var off = Float64(0.0)
        for p in range(n):
            for q in range(p + 1, n):
                var a = A.get(p, q)
                off += a * a
        if off < tol:
            break

        for p in range(n):
            for q in range(p + 1, n):
                var apq = A.get(p, q)
                if abs(apq) < 1e-20:
                    continue
                var app = A.get(p, p)
                var aqq = A.get(q, q)
                var theta = (aqq - app) / (2.0 * apq)
                var t: Float64 = 0.0
                if theta >= 0.0:
                    t = 1.0 / (theta + sqrt(1.0 + theta * theta))
                else:
                    t = 1.0 / (theta - sqrt(1.0 + theta * theta))
                var c = 1.0 / sqrt(1.0 + t * t)
                var s = t * c

                A.set(p, p, app - t * apq)
                A.set(q, q, aqq + t * apq)
                A.set(p, q, 0.0)
                A.set(q, p, 0.0)
                for r in range(n):
                    if r != p and r != q:
                        var arp = A.get(r, p)
                        var arq = A.get(r, q)
                        A.set(r, p, c * arp - s * arq)
                        A.set(p, r, c * arp - s * arq)
                        A.set(r, q, s * arp + c * arq)
                        A.set(q, r, s * arp + c * arq)
                for r in range(n):
                    var vrp = V.get(r, p)
                    var vrq = V.get(r, q)
                    V.set(r, p, c * vrp - s * vrq)
                    V.set(r, q, s * vrp + c * vrq)
        sweep += 1

    var eigs = List[Float64]()
    var idx = List[Int]()
    for i in range(n):
        eigs.append(A.get(i, i))
        idx.append(i)
    for i in range(n):
        var best = i
        for j in range(i + 1, n):
            if eigs[idx[j]] > eigs[idx[best]]:
                best = j
        var tmp = idx[i]; idx[i] = idx[best]; idx[best] = tmp

    var eigs_sorted = List[Float64]()
    var V_sorted = mat_zeros(n, n)
    for k in range(n):
        eigs_sorted.append(eigs[idx[k]])
        for r in range(n):
            V_sorted.set(r, k, V.get(r, idx[k]))
    return Tuple(eigs_sorted^, V_sorted^)


# ============================================================
# Top-k right singular vectors via Gram + back-projection
# ============================================================

def top_k_basis(cloud: Cloud, k: Int, centered: Bool = False) -> Mat:
    """Top-k right singular vectors of (n, d) cloud, returned as columns of a
    (d, k) matrix. Equivalent to Vt[:k].T of numpy.linalg.svd(X, full=False).

    Method: G = X @ X.T (n×n) → eigendecomp G = U Λ U.T → vᵢ = X.T uᵢ / σᵢ
    where σᵢ = sqrt(λᵢ). Stable for d >> n (our regime).
    """
    var n = cloud.n
    var d = cloud.d
    var G = gram_matrix(cloud, centered)
    var eig_result = jacobi_eigen(G)
    var eigvals = eig_result[0].copy()
    var U = eig_result[1].copy()

    var V = mat_zeros(d, k)
    var vals_ptr = cloud.vals.unsafe_ptr()

    var col_mean = List[Float64]()
    for _ in range(d):
        col_mean.append(0.0)
    if centered:
        for r in range(n):
            for c in range(d):
                col_mean[c] += Float64(vals_ptr[r * d + c])
        var inv_n = 1.0 / Float64(n)
        for c in range(d):
            col_mean[c] *= inv_n

    for kk in range(k):
        var lam = eigvals[kk]
        if lam <= 0.0:
            continue
        var sigma = sqrt(lam)
        var inv_sigma = 1.0 / sigma
        for c in range(d):
            var acc = Float64(0.0)
            for i in range(n):
                var xic = Float64(vals_ptr[i * d + c])
                if centered:
                    xic -= col_mean[c]
                acc += U.get(i, kk) * xic
            V.set(c, kk, acc * inv_sigma)

    return V^


# ============================================================
# Principal angles between two subspaces
# ============================================================

def principal_angles(basis_a: Mat, basis_b: Mat) -> List[Float64]:
    """Return principal angles (ascending, radians) between two subspaces
    given as (d, k_a) and (d, k_b) Float64 column-orthonormal bases.

    Method: M = A.T @ B is (k_a, k_b). σᵢ(M) = sqrt(eigenvalue_i(M.T @ M)).
    θᵢ = arccos(clip(σᵢ, -1, 1)).
    """
    var d = basis_a.rows
    var k_a = basis_a.cols
    var k_b = basis_b.cols
    var k_min = k_a if k_a < k_b else k_b

    var M = mat_zeros(k_a, k_b)
    for i in range(k_a):
        for j in range(k_b):
            var acc = Float64(0.0)
            for r in range(d):
                acc += basis_a.get(r, i) * basis_b.get(r, j)
            M.set(i, j, acc)

    var MtM = mat_zeros(k_b, k_b)
    for i in range(k_b):
        for j in range(k_b):
            var acc = Float64(0.0)
            for r in range(k_a):
                acc += M.get(r, i) * M.get(r, j)
            MtM.set(i, j, acc)

    var eig_result = jacobi_eigen(MtM)
    var eigvals = eig_result[0].copy()

    var thetas = List[Float64]()
    for i in range(k_min):
        var lam = eigvals[i]
        if lam < 0.0:
            lam = 0.0
        var sigma = sqrt(lam)
        if sigma > 1.0: sigma = 1.0
        if sigma < -1.0: sigma = -1.0
        thetas.append(acos(sigma))
    return thetas^


# ============================================================
# Distance metrics on principal-angle vectors
# ============================================================

def dist_mu2017_cos(thetas: List[Float64]) -> Float64:
    """Mu 2017: 1 - mean(cos(thetas))."""
    if len(thetas) == 0:
        return 0.0
    var acc = Float64(0.0)
    for i in range(len(thetas)):
        acc += cos(thetas[i])
    return 1.0 - acc / Float64(len(thetas))


def dist_sin_theta1(thetas: List[Float64]) -> Float64:
    """sin(theta_1) — smallest principal angle (first in ascending order).
    Per literature convention this measures the closest alignment direction
    between the two subspaces; small = nearly aligned, π/2 = orthogonal.
    WARNING: non-discriminative for retrieval on real L20 RSV banks (measured
    0.038 top-1 vs 0.759 with sin_theta_max, 2026-06-10). Use sin_theta_max."""
    if len(thetas) == 0:
        return 0.0
    return sin(thetas[0])


def dist_sin_theta_max(thetas: List[Float64]) -> Float64:
    """sin(theta_max) — LARGEST principal angle (last in ascending order).
    Equals sqrt(1 - σ_min²), σ_min = smallest cross-Gram singular value — the
    exact semantics of the proven numpy retrieval metric (rank_l20_paraphrases
    2026-06-05: np.abs(svd(Q @ B.T)).min()). Demands the WHOLE query subspace
    align, not just one shared direction. THE mission retrieval metric."""
    if len(thetas) == 0:
        return 0.0
    return sin(thetas[len(thetas) - 1])


def dist_hamm_lee_chordal(thetas: List[Float64]) -> Float64:
    """sqrt(sum sin²(thetaᵢ)) — Frobenius-on-projectors equivalent."""
    var acc = Float64(0.0)
    for i in range(len(thetas)):
        var s = sin(thetas[i])
        acc += s * s
    return sqrt(acc)


def dist_hamm_lee_geodesic(thetas: List[Float64]) -> Float64:
    """sqrt(sum thetaᵢ²) — Grassmann manifold geodesic."""
    var acc = Float64(0.0)
    for i in range(len(thetas)):
        acc += thetas[i] * thetas[i]
    return sqrt(acc)


# ============================================================
# Hot-path helpers — SIMD-16 inner products on raw pointers
# ============================================================

def dot_simd16(a: FPtr, b: FPtr, d: Int) -> Float64:
    """Float32 dot product with SIMD-16 lanes, Float64 reduction."""
    var acc = Float64(0.0)
    var k = 0
    while k + 16 <= d:
        var va = SIMD[DType.float32, 16](
            a[k+0], a[k+1], a[k+2], a[k+3],
            a[k+4], a[k+5], a[k+6], a[k+7],
            a[k+8], a[k+9], a[k+10], a[k+11],
            a[k+12], a[k+13], a[k+14], a[k+15])
        var vb = SIMD[DType.float32, 16](
            b[k+0], b[k+1], b[k+2], b[k+3],
            b[k+4], b[k+5], b[k+6], b[k+7],
            b[k+8], b[k+9], b[k+10], b[k+11],
            b[k+12], b[k+13], b[k+14], b[k+15])
        var prod = va * vb
        for li in range(16):
            acc += Float64(prod[li])
        k += 16
    while k < d:
        acc += Float64(a[k]) * Float64(b[k])
        k += 1
    return acc


def _per_atom_distance(
    query_basis: FPtr,   # (k_q, d) row-major
    atom_basis: FPtr,    # (k_a, d) row-major
    d: Int, k_q: Int, k_a: Int,
    metric_id: Int,
) -> Float64:
    """Compute one (query, atom) subspace distance.

    Recipe: M = query_basis @ atom_basis.T  shape (k_q, k_a)
            MtM = M.T @ M                  shape (k_a, k_a), symmetric
            eig(MtM) → σ² → σ → θ = arccos(σ)
            distance = metric(θ vector)

    For typical (k_q, k_a) ≤ 5 the M/MtM/eig step is microseconds; the SIMD-16
    dot products in M dominate. Total cost per atom ≈ k_q * k_a * d ops.
    """
    var k_min = k_q if k_q < k_a else k_a

    # ---- M (row-major, k_q × k_a) on stack via small List buffer ----
    var M = List[Float64]()
    for _ in range(k_q * k_a):
        M.append(0.0)
    for i in range(k_q):
        var qi = query_basis + i * d
        for j in range(k_a):
            var aj = atom_basis + j * d
            M[i * k_a + j] = dot_simd16(qi, aj, d)

    # ---- MtM (k_a × k_a, symmetric) ----
    var MtM_data = List[Float64]()
    for _ in range(k_a * k_a):
        MtM_data.append(0.0)
    for i in range(k_a):
        for j in range(k_a):
            var acc = Float64(0.0)
            for r in range(k_q):
                acc += M[r * k_a + i] * M[r * k_a + j]
            MtM_data[i * k_a + j] = acc

    # Wrap MtM in a Mat for jacobi_eigen
    var MtM_mat = Mat(MtM_data^, k_a, k_a)
    var eig_result = jacobi_eigen(MtM_mat)
    var eigvals = eig_result[0].copy()

    # ---- arccos(sqrt(eigenvalues)) → θ vector (ascending; eigvals descending) ----
    var thetas = List[Float64]()
    for i in range(k_min):
        var lam = eigvals[i]
        if lam < 0.0:
            lam = 0.0
        var sigma = sqrt(lam)
        if sigma > 1.0: sigma = 1.0
        if sigma < -1.0: sigma = -1.0
        thetas.append(acos(sigma))
    # eigvals[0] is largest σ² → smallest θ; eigvals are descending, so thetas
    # are ASCENDING when we iterate kk = 0..k_min — same convention as the
    # standalone principal_angles function.

    # ---- distance ----
    if metric_id == 0:
        return dist_mu2017_cos(thetas)
    elif metric_id == 1:
        return dist_sin_theta1(thetas)
    elif metric_id == 2:
        return dist_hamm_lee_chordal(thetas)
    elif metric_id == 3:
        return dist_hamm_lee_geodesic(thetas)
    elif metric_id == 4:
        return dist_sin_theta_max(thetas)
    return Float64(0.0)


# ============================================================
# @export FFI surface — C ABI for Go / Python / kernel callers
# ============================================================

@export
def subspace_top_k_basis(
    cloud_ptr: FPtr,
    n: Int32, d: Int32, k: Int32,
    center: Int32,
    basis_ptr_out: FPtr,  # (k, d) row-major — same as numpy.linalg.svd Vt[:k]
) -> Int32:
    """C ABI wrapper for top_k_basis.

    Input cloud: (n, d) row-major fp32.
    Output basis: (k, d) row-major fp32 — i-th row is the i-th right singular vec.
    Returns 0 on success, < 0 on error.
    """
    if n <= 0 or d <= 0 or k <= 0 or k > n:
        return -1
    var nn = Int(n)
    var dd = Int(d)
    var kk = Int(k)
    var vals = List[Float32]()
    for i in range(nn * dd):
        vals.append(cloud_ptr[i])
    var cloud = Cloud(vals^, nn, dd)
    var V = top_k_basis(cloud, kk, Int(center) != 0)
    # V is (d, k) Float64 column-major. Transpose to (k, d) row-major fp32 output.
    for col in range(kk):
        for row in range(dd):
            basis_ptr_out[col * dd + row] = Float32(V.get(row, col))
    return 0


@export
def subspace_query_topk(
    query_basis_ptr: FPtr,    # (k_q, d) row-major fp32
    atom_bases_ptr: FPtr,     # (n_atoms, k_a, d) row-major fp32, stacked
    n_atoms: Int32, d: Int32, k_q: Int32, k_a: Int32,
    metric_id: Int32,         # 0=mu2017 1=sin1 2=chordal 3=geodesic
    top_k: Int32,
    out_indices: IPtr,        # (top_k,)
    out_distances: FPtr,      # (top_k,)
) -> Int32:
    """C ABI: rank all atoms by subspace distance from query, return top-K.

    The production hot path. Parallel over atoms, SIMD-16 inner products.
    Returns 0 on success, < 0 on error.
    """
    if n_atoms <= 0 or d <= 0 or k_q <= 0 or k_a <= 0 or top_k <= 0:
        return -1
    var _n = Int(n_atoms)
    var _d = Int(d)
    var _kq = Int(k_q)
    var _ka = Int(k_a)
    var _metric = Int(metric_id)
    var _topk = Int(top_k)
    if _topk > _n:
        return -2

    # Compute all N distances in parallel
    var distances = List[Float64]()
    for _ in range(_n):
        distances.append(0.0)
    var dist_ptr = distances.unsafe_ptr()
    var atom_stride = _ka * _d

    var workers = 16
    if workers > _n: workers = _n
    if workers < 1: workers = 1
    var _workers = workers

    @parameter
    def worker(worker_id: Int):
        var chunk = (_n + _workers - 1) // _workers
        var start = worker_id * chunk
        var end = start + chunk
        if end > _n: end = _n
        var i = start
        while i < end:
            var atom_ptr = atom_bases_ptr + i * atom_stride
            dist_ptr[i] = _per_atom_distance(
                query_basis_ptr, atom_ptr, _d, _kq, _ka, _metric)
            i += 1

    parallelize[worker](workers, workers)

    # Selection: pick top-K smallest distances. For typical top_k ≤ 100 and
    # n_atoms ≤ 100K, partial selection (K passes over N) is O(N * K) which
    # is fine. For larger top_k we should switch to a heap.
    var picked = List[Int]()
    var seen = List[Bool]()
    for _ in range(_n):
        seen.append(False)
    for _ in range(_topk):
        var best_idx = -1
        var best_val = Float64(1e300)
        for j in range(_n):
            if seen[j]:
                continue
            if distances[j] < best_val:
                best_val = distances[j]
                best_idx = j
        if best_idx < 0:
            break
        seen[best_idx] = True
        picked.append(best_idx)

    for r in range(_topk):
        if r >= len(picked):
            out_indices[r] = -1
            out_distances[r] = Float32(0.0)
        else:
            out_indices[r] = Int32(picked[r])
            out_distances[r] = Float32(distances[picked[r]])
    return 0


# ============================================================
# CLI driver — for validate.py parity checks
# ============================================================

def _print_basis(V: Mat, k: Int):
    """Print full basis values, one column per line, for validate.py parity."""
    var d = V.rows
    for col in range(k):
        print("basis[" + String(col) + "]=[", end="")
        for r in range(d):
            print(String(V.get(r, col)), end="")
            if r != d - 1:
                print(",", end="")
        print("]")


def cmd_basis(path: String, k: Int, centered: Bool) raises:
    var t0 = perf_counter_ns()
    var cloud = parse_points(path)
    var t1 = perf_counter_ns()
    var V = top_k_basis(cloud, k, centered)
    var t2 = perf_counter_ns()
    print("# cloud n=" + String(cloud.n) + " d=" + String(cloud.d)
          + " k=" + String(k) + " centered=" + String(centered))
    print("# parse_ms=" + String((t1 - t0) / 1_000_000))
    print("# compute_ms=" + String((t2 - t1) / 1_000_000))
    _print_basis(V, k)


def cmd_pairdist(path_a: String, path_b: String, k: Int, metric: String) raises:
    var t0 = perf_counter_ns()
    var ca = parse_points(path_a)
    var cb = parse_points(path_b)
    var t1 = perf_counter_ns()
    var Va = top_k_basis(ca, k, False)
    var Vb = top_k_basis(cb, k, False)
    var t2 = perf_counter_ns()
    var thetas = principal_angles(Va, Vb)
    var t3 = perf_counter_ns()

    var d: Float64 = 0.0
    if metric == "mu2017_cos":
        d = dist_mu2017_cos(thetas)
    elif metric == "sin_theta1":
        d = dist_sin_theta1(thetas)
    elif metric == "hamm_lee_chordal":
        d = dist_hamm_lee_chordal(thetas)
    elif metric == "hamm_lee_geodesic":
        d = dist_hamm_lee_geodesic(thetas)
    elif metric == "sin_theta_max":
        d = dist_sin_theta_max(thetas)
    else:
        raise Error("unknown metric: " + metric)

    var t4 = perf_counter_ns()
    print("# cloud_a n=" + String(ca.n) + " d=" + String(ca.d))
    print("# cloud_b n=" + String(cb.n) + " d=" + String(cb.d))
    print("# k=" + String(k) + " metric=" + metric)
    print("# parse_ms=" + String((t1 - t0) / 1_000_000))
    print("# basis_ms=" + String((t2 - t1) / 1_000_000))
    print("# angles_ms=" + String((t3 - t2) / 1_000_000))
    print("# dist_ms=" + String((t4 - t3) / 1_000_000))
    print("thetas=[", end="")
    for i in range(len(thetas)):
        print(String(thetas[i]), end="")
        if i != len(thetas) - 1:
            print(",", end="")
    print("]")
    print("distance=" + String(d))


def main() raises:
    var args = argv()
    if len(args) < 2:
        print("usage: subspace <command> [args...]")
        print("  basis    <cloud.txt> [k=1] [center=0|1]")
        print("  pairdist <cloud_a.txt> <cloud_b.txt> [k=1] [metric=sin_theta1]")
        return
    var cmd = String(args[1])
    if cmd == "basis":
        if len(args) < 3:
            raise Error("basis needs <cloud.txt>")
        var path = String(args[2])
        var k = 1
        if len(args) >= 4:
            k = Int(atof(String(args[3])))
        var centered = False
        if len(args) >= 5:
            centered = Int(atof(String(args[4]))) != 0
        cmd_basis(path, k, centered)
    elif cmd == "pairdist":
        if len(args) < 4:
            raise Error("pairdist needs <cloud_a.txt> <cloud_b.txt>")
        var path_a = String(args[2])
        var path_b = String(args[3])
        var k = 1
        if len(args) >= 5:
            k = Int(atof(String(args[4])))
        var metric = String("sin_theta1")
        if len(args) >= 6:
            metric = String(args[5])
        cmd_pairdist(path_a, path_b, k, metric)
    else:
        raise Error("unknown command: " + cmd)
