"""mojo-tda sinkhorn — entropic-regularized Wasserstein (Cuturi 2013), CPU oracle.

Approximates the Wasserstein distance between two persistence diagrams by
entropic optimal transport: instead of the exact combinatorial matching (see
wasserstein.mojo / Hungarian), soften it with a regularizer eps and solve by
alternating row/column rescalings of the kernel exp(-C/eps). Each iteration is
a pair of (log-domain) matrix-vector reductions over the k x k cost matrix —
the shape that maps onto GPU matmul kernels and scales past where the exact
Hungarian dies.

As eps -> 0 the Sinkhorn cost converges to the exact Wasserstein distance, so
the exact Hungarian is this routine's validation oracle.

Numerics: costs are O(1-30) and forbidden cells carry BIG, so exp(-C/eps)
under/overflows for small eps. We run fully in the LOG DOMAIN (log-sum-exp with
max-subtraction), which is stable at the small eps needed for a tight
approximation. Marginals are unit mass (1 per point) so the converged transport
cost equals the matched cost directly (no rescale).

This is the CPU reference; the GPU kernel (next) must match it (dual-impl oracle).

Build: pixi run mojo build sinkhorn.mojo -o sinkhorn
Run:   ./sinkhorn pd_a.txt pd_b.txt [eps] [iters]
"""

from std.math import sqrt, exp, log
from std.sys import argv
from std.time import perf_counter_ns


comptime BIG: Float64 = 1.0e15


# ============================================================
# Input + cost matrix (identical convention to wasserstein.mojo)
# ============================================================

@fieldwise_init
struct Diagram(Movable):
    """A persistence diagram: parallel birth/death lists with finite deaths."""
    var birth: List[Float64]
    var death: List[Float64]


def parse_diagram(path: String) raises -> Diagram:
    """Parse a 'birth death' point file into a Diagram, dropping non-finite rows."""
    var raw = List[UInt8]()
    with open(path, "r") as f:
        raw = f.read_bytes()
    var nums = List[Float64]()
    var tok = String("")
    for i in range(len(raw)):
        var c = Int(raw[i])
        if c == 0x20 or c == 0x09 or c == 0x0D or c == 0x0A:
            if tok.byte_length() > 0:
                if tok != String("inf") and tok != String("-inf") \
                   and tok != String("nan"):
                    nums.append(atof(tok))
                else:
                    nums.append(BIG)
                tok = String("")
        else:
            tok += chr(c)
    if tok.byte_length() > 0:
        nums.append(atof(tok))
    var b = List[Float64]()
    var d = List[Float64]()
    var k = 0
    while k + 1 < len(nums):
        var bb = nums[k]
        var dd = nums[k + 1]
        if dd < BIG:
            b.append(bb)
            d.append(dd)
        k += 2
    return Diagram(b^, d^)


def diag_dist(b: Float64, d: Float64) -> Float64:
    """Distance from persistence point (b,d) to the diagonal = (d-b)/sqrt(2)."""
    return (d - b) / sqrt(2.0)


def l2(b1: Float64, d1: Float64, b2: Float64, d2: Float64) -> Float64:
    """Euclidean distance between two persistence points."""
    var db = b1 - b2
    var dd = d1 - d2
    return sqrt(db * db + dd * dd)


def build_cost(s: Diagram, t: Diagram, m: Int, n: Int) -> List[Float64]:
    """Build the (m+n)x(m+n) persim cost matrix (row-major). See wasserstein.mojo."""
    var k = m + n
    var cost = List[Float64](capacity=k * k)
    for _ in range(k * k):
        cost.append(0.0)
    for r in range(k):
        for c in range(k):
            var val: Float64
            if r < m and c < n:
                val = l2(s.birth[r], s.death[r], t.birth[c], t.death[c])
            elif r < m and c >= n:
                val = diag_dist(s.birth[r], s.death[r]) if (c - n) == r else BIG
            elif r >= m and c < n:
                val = diag_dist(t.birth[c], t.death[c]) if (r - m) == c else BIG
            else:
                val = 0.0
            cost[r * k + c] = val
    return cost^


# ============================================================
# Log-domain Sinkhorn (CPU reference)
# ============================================================

def sinkhorn_cost(cost: List[Float64], k: Int, eps: Float64, iters: Int) -> Float64:
    """Entropic-OT transport cost on a kxk cost matrix, log-domain stabilized.
    Unit marginals (mass 1 per point); f,g are the dual potentials. Each sweep
    updates f by a row-wise log-sum-exp and g by a column-wise one over
    (potential - cost)/eps. Returns sum_ij P_ij C_ij with P the converged plan."""
    var f = List[Float64](capacity=k)
    var g = List[Float64](capacity=k)
    for _ in range(k):
        f.append(0.0)
        g.append(0.0)

    for _it in range(iters):
        # f_i = -eps * logsumexp_j[ (g_j - C_ij)/eps ]
        for i in range(k):
            var base = i * k
            var mx = -BIG
            for j in range(k):
                var z = (g[j] - cost[base + j]) / eps
                if z > mx: mx = z
            var ssum = 0.0
            for j in range(k):
                ssum += exp((g[j] - cost[base + j]) / eps - mx)
            f[i] = -eps * (mx + log(ssum))
        # g_j = -eps * logsumexp_i[ (f_i - C_ij)/eps ]
        for j in range(k):
            var mx = -BIG
            for i in range(k):
                var z = (f[i] - cost[i * k + j]) / eps
                if z > mx: mx = z
            var ssum = 0.0
            for i in range(k):
                ssum += exp((f[i] - cost[i * k + j]) / eps - mx)
            g[j] = -eps * (mx + log(ssum))

    # transport cost = sum_ij exp((f_i+g_j-C_ij)/eps) * C_ij
    var total = 0.0
    for i in range(k):
        var base = i * k
        for j in range(k):
            var c = cost[base + j]
            var p = exp((f[i] + g[j] - c) / eps)
            total += p * c
    return total


def main() raises:
    var av = argv()
    if len(av) < 3:
        print("usage: ./sinkhorn <pd_a.txt> <pd_b.txt> [eps=0.01] [iters=200]")
        return
    var eps = atof(String(av[3])) if len(av) > 3 else 0.01
    var iters = Int(atol(String(av[4]))) if len(av) > 4 else 200

    var s = parse_diagram(String(av[1]))
    var t = parse_diagram(String(av[2]))
    if len(s.birth) == 0: s.birth.append(0.0); s.death.append(0.0)
    if len(t.birth) == 0: t.birth.append(0.0); t.death.append(0.0)
    var m = len(s.birth)
    var n = len(t.birth)
    var cost = build_cost(s, t, m, n)

    var t0 = perf_counter_ns()
    var w = sinkhorn_cost(cost, m + n, eps, iters)
    var ms = Float64(perf_counter_ns() - t0) / 1.0e6

    print("# mojo-tda Sinkhorn (entropic Wasserstein, log-domain CPU)")
    print("# |PD_a| = ", m, "   |PD_b| = ", n, "   eps = ", eps, "   iters = ", iters, sep="")
    print("# compute_ms: ", ms, sep="")
    print(w)
