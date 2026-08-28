"""mojo-tda wasserstein — exact Wasserstein distance between persistence diagrams.

The optimal-matching distance between two persistence diagrams (Wasserstein-1
with an L2 ground metric), matching persim.wasserstein bit-for-bit. Points in
one diagram are matched to points in the other, or "killed" by projecting onto
the diagonal; the distance is the total L2 cost of the optimal matching.

Construction (persim convention): a (M+N)x(M+N) cost matrix solved by the
Hungarian algorithm —
    top-left  MxN : L2 distance between every pair of PD points
    top-right MxM : each S-point's distance to the diagonal (own slot; inf else)
    bot-left  NxN : each T-point's distance to the diagonal (own slot; inf else)
    bot-right     : 0  (diagonal-to-diagonal, free)
The diagonal distance of (b,d) is (d-b)/sqrt(2) (a pi/4 rotation's y-coord).

This is the real per-query bottleneck: persim's Hungarian runs in
single-threaded scipy. Here it's a tight O(k^3) kernel, k=M+N. (A GPU Sinkhorn
approximation is the next step; this exact version is the correctness anchor.)

Build:  pixi run mojo build wasserstein.mojo -o wasserstein
Run:    ./wasserstein pd_a.txt pd_b.txt      # prints the distance
PD file: one point per line, "birth death" (whitespace-separated).
"""

from std.math import sqrt
from std.sys import argv
from std.time import perf_counter_ns


comptime BIG: Float64 = 1.0e15  # stand-in for inf forbidden cells (a feasible
                                # finite assignment always exists via diagonals)


# ============================================================
# Input: a persistence diagram = list of (birth, death) rows
# ============================================================

@fieldwise_init
struct Diagram(Movable):
    """A persistence diagram: parallel birth/death lists with finite deaths."""
    var birth: List[Float64]
    var death: List[Float64]


def parse_diagram(path: String) raises -> Diagram:
    """Parse a 'birth death' point file into a Diagram, dropping non-finite
    death rows (persim ignores essential classes in Wasserstein matching)."""
    var raw = List[UInt8]()
    with open(path, "r") as f:
        raw = f.read_bytes()
    var nums = List[Float64]()
    var tok = String("")
    for i in range(len(raw)):
        var c = Int(raw[i])
        if c == 0x20 or c == 0x09 or c == 0x0D or c == 0x0A:
            if tok.byte_length() > 0:
                # "inf"/"nan" tokens are skipped (kept finite-only)
                if tok != String("inf") and tok != String("-inf") \
                   and tok != String("nan"):
                    nums.append(atof(tok))
                else:
                    nums.append(BIG)  # sentinel; row dropped below
                tok = String("")
        else:
            tok += chr(c)
    if tok.byte_length() > 0:
        nums.append(atof(tok))
    var b = List[Float64]()
    var d = List[Float64]()
    var k = 0
    while k + 1 < len(nums):          # consume (birth, death) pairs
        var bb = nums[k]
        var dd = nums[k + 1]
        if dd < BIG:                  # finite death only
            b.append(bb)
            d.append(dd)
        k += 2
    return Diagram(b^, d^)


# ============================================================
# Cost matrix (persim convention)
# ============================================================

def diag_dist(b: Float64, d: Float64) -> Float64:
    """Distance from persistence point (b,d) to the diagonal = (d-b)/sqrt(2)."""
    return (d - b) / sqrt(2.0)


def l2(b1: Float64, d1: Float64, b2: Float64, d2: Float64) -> Float64:
    """Euclidean distance between two persistence points."""
    var db = b1 - b2
    var dd = d1 - d2
    return sqrt(db * db + dd * dd)


def build_cost(s: Diagram, t: Diagram, m: Int, n: Int) -> List[Float64]:
    """Build the (m+n)x(m+n) persim cost matrix, row-major, with BIG for the
    forbidden (off-own-slot diagonal) cells and 0 for the diagonal-diagonal
    block. Returns a flat List of length (m+n)^2."""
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
                # top-right: S point r may only use its own diagonal slot c-n
                if (c - n) == r:
                    val = diag_dist(s.birth[r], s.death[r])
                else:
                    val = BIG
            elif r >= m and c < n:
                # bottom-left: T point r-m may only use its own slot c
                if (r - m) == c:
                    val = diag_dist(t.birth[c], t.death[c])
                else:
                    val = BIG
            else:
                val = 0.0  # diagonal-to-diagonal: free
            cost[r * k + c] = val
    return cost^


# ============================================================
# Hungarian algorithm — exact min-cost perfect assignment, O(k^3)
# ============================================================

def hungarian(cost: List[Float64], k: Int) -> Float64:
    """Minimum-cost perfect assignment on a kxk matrix (potentials method).
    Returns the optimal total matched cost. Forbidden cells carry BIG and are
    never chosen when a finite assignment exists (it always does here)."""
    # 1-indexed internal arrays (index 0 is the sentinel column/row)
    var u = List[Float64](capacity=k + 1)
    var v = List[Float64](capacity=k + 1)
    var p = List[Int](capacity=k + 1)
    var way = List[Int](capacity=k + 1)
    for _ in range(k + 1):
        u.append(0.0); v.append(0.0); p.append(0); way.append(0)

    for i in range(1, k + 1):
        p[0] = i
        var j0 = 0
        var minv = List[Float64](capacity=k + 1)
        var used = List[Bool](capacity=k + 1)
        for _ in range(k + 1):
            minv.append(BIG * 1000.0); used.append(False)
        # grow an augmenting path until we hit an unmatched column (p[j0]==0)
        while True:
            used[j0] = True
            var i0 = p[j0]
            var delta = BIG * 1000.0
            var j1 = -1
            for j in range(1, k + 1):
                if not used[j]:
                    var cur = cost[(i0 - 1) * k + (j - 1)] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(k + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        # flip the matching along the path
        while True:
            var j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    var total = 0.0
    for j in range(1, k + 1):
        var row = p[j]
        if row != 0:
            total += cost[(row - 1) * k + (j - 1)]
    return total


# ============================================================
# Driver
# ============================================================

def wasserstein(mut s: Diagram, mut t: Diagram) -> Float64:
    """Exact Wasserstein distance between two diagrams (empty -> a (0,0) point,
    matching persim). Builds the cost matrix and runs the Hungarian solve.
    Takes the diagrams mutably to synthesize the empty-PD (0,0) point in place
    (avoids copying the List-backed Diagram)."""
    # persim: an empty diagram is replaced by a single (0,0) point
    if len(s.birth) == 0:
        s.birth.append(0.0); s.death.append(0.0)
    if len(t.birth) == 0:
        t.birth.append(0.0); t.death.append(0.0)
    var m = len(s.birth)
    var n = len(t.birth)
    var cost = build_cost(s, t, m, n)
    return hungarian(cost, m + n)


def main() raises:
    var av = argv()
    if len(av) < 3:
        print("usage: ./wasserstein <pd_a.txt> <pd_b.txt>")
        print("  each file: one 'birth death' pair per line")
        return
    var s = parse_diagram(String(av[1]))
    var t = parse_diagram(String(av[2]))
    var t0 = perf_counter_ns()
    var w = wasserstein(s, t)
    var ms = Float64(perf_counter_ns() - t0) / 1.0e6
    print("# mojo-tda Wasserstein (exact, Hungarian, L2 ground metric)")
    print("# |PD_a| = ", len(s.birth), "   |PD_b| = ", len(t.birth), sep="")
    print("# compute_ms: ", ms, sep="")
    print(w)
