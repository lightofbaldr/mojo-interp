"""mojo-tda H0 — zeroth persistent homology (β₀) of a Vietoris-Rips filtration.

Computes the H0 persistence diagram of a point cloud: the birth/death of
connected components as the Rips parameter grows. The whole of H0 needs no
boundary-matrix reduction — it is exactly single-linkage clustering:

    H0 deaths  ==  the merge heights of single-linkage  ==  the MST edge weights

Every vertex is born at filtration value 0 and components only ever *die* by
merging, so a Kruskal sweep (sort edges ascending, union-find) yields n-1
finite pairs (0, d) plus one essential class (0, inf). This is the constant
-factor win over Python ripser: pairwise distances are SIMD/embarrassingly
parallel, the rest is a sort + near-linear union-find — no approximation.

Input : a text file of points, one per line, d whitespace-separated floats.
Output: the H0 diagram (birth=0 always) + a β₀ summary (largest persistence gap).

Build (via a solved sibling env — see build.sh):
    pixi run mojo build h0.mojo -o h0
Run:
    ./h0 testdata/blobs.txt
"""

from std.math import sqrt
from std.sys import argv
from std.time import perf_counter_ns


# ============================================================
# Input
# ============================================================

@fieldwise_init
struct Cloud(Movable):
    """A parsed point cloud: row-major values (length n*d), point count, dim."""
    var vals: List[Float64]
    var n: Int
    var d: Int


def parse_points(path: String) raises -> Cloud:
    """Parse a whitespace-delimited point cloud into a Cloud (flat values,n,d).
    Values are stored row-major in a flat list of length n*d. The dimension d
    is inferred from the first non-empty line and assumed constant."""
    var raw = List[UInt8]()
    with open(path, "r") as f:
        raw = f.read_bytes()
    var vals = List[Float64]()
    var ncols_first = 0
    var nrows = 0
    var cols_this_row = 0
    var tok = String("")

    for i in range(len(raw)):
        var c = Int(raw[i])
        if c == 0x0A:  # newline: end of row
            if tok.byte_length() > 0:
                vals.append(atof(tok)); cols_this_row += 1; tok = String("")
            if cols_this_row > 0:
                if nrows == 0: ncols_first = cols_this_row
                nrows += 1
                cols_this_row = 0
        elif c == 0x20 or c == 0x09 or c == 0x0D:  # space / tab / CR
            if tok.byte_length() > 0:
                vals.append(atof(tok)); cols_this_row += 1; tok = String("")
        else:
            tok += chr(c)
    # trailing token / row with no final newline
    if tok.byte_length() > 0:
        vals.append(atof(tok)); cols_this_row += 1
    if cols_this_row > 0:
        if nrows == 0: ncols_first = cols_this_row
        nrows += 1
    return Cloud(vals^, nrows, ncols_first)


# ============================================================
# Distance
# ============================================================

def dist2(flat: List[Float64], d: Int, i: Int, j: Int) -> Float64:
    """Squared Euclidean distance between points i and j (SIMD across dims).
    Sorting by squared distance gives the same edge order as the true metric,
    so we defer the sqrt to the n-1 surviving deaths only."""
    var bi = i * d
    var bj = j * d
    var acc = SIMD[DType.float64, 4](0.0)
    var k = 0
    # width-4 SIMD chunks over the dimension axis
    while k + 4 <= d:
        var a = SIMD[DType.float64, 4](
            flat[bi+k], flat[bi+k+1], flat[bi+k+2], flat[bi+k+3])
        var b = SIMD[DType.float64, 4](
            flat[bj+k], flat[bj+k+1], flat[bj+k+2], flat[bj+k+3])
        var diff = a - b
        acc += diff * diff
        k += 4
    var s = acc.reduce_add()
    # scalar remainder (and the whole of small-d clouds)
    while k < d:
        var diff = flat[bi+k] - flat[bj+k]
        s += diff * diff
        k += 1
    return s


# ============================================================
# Sort (heapsort on an index permutation — O(E log E) guaranteed)
# ============================================================

def sift_down(mut order: List[Int], keys: List[Float64], start: Int, n: Int):
    """Restore the max-heap property at `start` over order[0:n], keyed by keys.
    Heapsort avoids quicksort's worst case — edge-weight inputs can be adversarial
    (many ties / pre-sorted), and we want a hard O(E log E) bound."""
    var root = start
    while True:
        var child = 2 * root + 1
        if child >= n: break
        if child + 1 < n and keys[order[child]] < keys[order[child+1]]:
            child += 1
        if keys[order[root]] < keys[order[child]]:
            var t = order[root]; order[root] = order[child]; order[child] = t
            root = child
        else:
            break


def argsort_ascending(keys: List[Float64]) -> List[Int]:
    """Return an index permutation that orders `keys` ascending, via heapsort."""
    var n = len(keys)
    var order = List[Int](capacity=n)
    for i in range(n): order.append(i)
    if n < 2: return order^
    # build max-heap
    var start = (n - 2) // 2
    while start >= 0:
        sift_down(order, keys, start, n)
        start -= 1
    # pop max to the back -> ascending order
    var end = n - 1
    while end > 0:
        var t = order[0]; order[0] = order[end]; order[end] = t
        sift_down(order, keys, 0, end)
        end -= 1
    return order^


# ============================================================
# Union-Find
# ============================================================

def uf_find(mut parent: List[Int], x: Int) -> Int:
    """Find the root of x with full path compression."""
    var r = x
    while parent[r] != r:
        r = parent[r]
    # compress
    var cur = x
    while parent[cur] != r:
        var nxt = parent[cur]
        parent[cur] = r
        cur = nxt
    return r


# ============================================================
# H0 persistence
# ============================================================

def h0_deaths(flat: List[Float64], n: Int, d: Int) raises -> List[Float64]:
    """Compute the n-1 finite H0 death values (births all 0) via Prim's MST.
    H0 deaths == MST edge weights, and the cloud is a *complete* geometric
    graph, so Prim's O(n^2) / O(n) memory dominates Kruskal's O(n^2 log n) +
    O(n^2) edge materialization. Distances are computed on the fly (SIMD); no
    edge list, no sort over E. Each vertex added to the tree contributes one
    death = its distance to the tree at the moment it joins (an MST weight)."""
    var deaths = List[Float64]()
    if n < 2:
        return deaths^

    # mindist2[j] = squared distance from vertex j to the current tree
    var mindist2 = List[Float64](capacity=n)
    var intree = List[Bool](capacity=n)
    for _ in range(n):
        mindist2.append(1.0e308)
        intree.append(False)

    # seed the tree with vertex 0
    intree[0] = True
    for j in range(1, n):
        mindist2[j] = dist2(flat, d, 0, j)

    for _step in range(n - 1):
        # pick the nearest non-tree vertex -> its key is the next MST weight
        var best = -1
        var bestd = 1.0e308
        for j in range(n):
            if not intree[j] and mindist2[j] < bestd:
                bestd = mindist2[j]
                best = j
        intree[best] = True
        deaths.append(sqrt(bestd))
        # relax: update every non-tree vertex's distance to the grown tree
        for j in range(n):
            if not intree[j]:
                var dj = dist2(flat, d, best, j)
                if dj < mindist2[j]:
                    mindist2[j] = dj

    # diagram convention: deaths ascending (n-1 values — cheap to sort)
    var order = argsort_ascending(deaths)
    var sorted_deaths = List[Float64](capacity=len(deaths))
    for k in range(len(order)):
        sorted_deaths.append(deaths[order[k]])
    return sorted_deaths^


def main() raises:
    var av = argv()
    if len(av) < 2:
        print("usage: ./h0 <points.txt>")
        print("  points: one per line, d whitespace-separated floats")
        return
    var path = String(av[1])
    var parsed = parse_points(path)
    var n = parsed.n
    var d = parsed.d
    if n < 1:
        print("no points parsed from", path)
        return

    var t0 = perf_counter_ns()
    var deaths = h0_deaths(parsed.vals, n, d)  # borrowed, no copy
    var compute_ms = Float64(perf_counter_ns() - t0) / 1.0e6

    print("# mojo-tda H0 persistence (Vietoris-Rips, single-linkage)")
    print("# points: ", n, "   dim: ", d, sep="")
    print("# H0: ", len(deaths), " finite pairs + 1 essential (0, inf)", sep="")
    print("# compute_ms: ", compute_ms, sep="")
    print("# birth death")
    for i in range(len(deaths)):
        print("0.000000 ", deaths[i], sep="")
    print("0.000000 inf")

    # β₀ summary: the largest gap between consecutive sorted deaths is the
    # natural scale separating clusters; #deaths above it + 1 surviving = β₀.
    if len(deaths) >= 2:
        var best_gap = 0.0
        var best_at = 0.0
        for i in range(1, len(deaths)):
            var gap = deaths[i] - deaths[i-1]
            if gap > best_gap:
                best_gap = gap
                best_at = deaths[i-1]
        var survivors = 1  # the essential component
        for i in range(len(deaths)):
            if deaths[i] > best_at + best_gap * 0.5:
                survivors += 1
        print("# longest-lived gap at filtration ", best_at, " (width ", best_gap, ")", sep="")
        print("# => natural beta0 = ", survivors, sep="")
