"""mojo-tda persimage — persistence images (Adams 2017), exact vs persim.

Vectorizes a persistence diagram into a fixed-size image: place a weighted
Gaussian at each (birth, persistence) point and integrate it over a pixel grid.
The result is a fixed-length feature vector usable by any downstream model —
the PD -> vector half of the retrieval pair (Wasserstein being the PD -> scalar
distance half).

Exact persim convention (default isotropic Gaussian):
  - skew to birth-persistence: persistence = death - birth
  - weight per point = persistence^n  (persim default n=1)
  - each pixel value = the Gaussian's *integral* over that pixel, computed by
    inclusion-exclusion of the separable joint normal CDF at the 4 pixel corners:
        w * [ Phi(b+)Phi(p+) - Phi(b-)Phi(p+) - Phi(b+)Phi(p-) + Phi(b-)Phi(p-) ]
    with Phi(z) = 0.5*(1 + erf(z / sqrt(2))) the standard normal CDF.
  Not point-sampling — exact integration, the same as persim's `gaussian` kernel.

Per-pixel independent (no sequential dependency) -> a clean SIMD/GPU splat; this
CPU version is the exact oracle (the GPU kernel must match it).

Build: pixi run mojo build persimage.mojo -o persimage
Run:   ./persimage <pd.txt> [b0 b1 p0 p1 pixel sigma]
       defaults: 0 1 0 1 0.2 1.0   (PD file: 'birth death' per line)
"""

from std.math import sqrt, erf
from std.sys import argv
from std.time import perf_counter_ns


comptime INV_SQRT2: Float64 = 0.7071067811865476  # 1/sqrt(2)


def norm_cdf(z: Float64) -> Float64:
    """Standard normal CDF Phi(z) = 0.5*(1 + erf(z/sqrt(2)))."""
    return 0.5 * (1.0 + erf(z * INV_SQRT2))


@fieldwise_init
struct Diagram(Movable):
    """A persistence diagram: parallel birth/death lists (finite deaths only)."""
    var birth: List[Float64]
    var death: List[Float64]


def parse_diagram(path: String) raises -> Diagram:
    """Parse a 'birth death' point file into a Diagram (finite-death rows only)."""
    var raw = List[UInt8]()
    with open(path, "r") as f:
        raw = f.read_bytes()
    var nums = List[Float64]()
    var tok = String("")
    for i in range(len(raw)):
        var c = Int(raw[i])
        if c == 0x20 or c == 0x09 or c == 0x0D or c == 0x0A:
            if tok.byte_length() > 0:
                if tok != String("inf") and tok != String("nan"):
                    nums.append(atof(tok))
                else:
                    nums.append(1.0e308)
                tok = String("")
        else:
            tok += chr(c)
    if tok.byte_length() > 0:
        nums.append(atof(tok))
    var b = List[Float64]()
    var d = List[Float64]()
    var k = 0
    while k + 1 < len(nums):
        if nums[k + 1] < 1.0e308:
            b.append(nums[k])
            d.append(nums[k + 1])
        k += 2
    return Diagram(b^, d^)


def linspace(lo: Float64, hi: Float64, npix: Int) -> List[Float64]:
    """The npix+1 pixel-corner coordinates from lo to hi (matches persim grid)."""
    var pts = List[Float64](capacity=npix + 1)
    var step = (hi - lo) / Float64(npix)
    for i in range(npix + 1):
        pts.append(lo + Float64(i) * step)
    return pts^


def persistence_image(
    dg: Diagram, b0: Float64, b1: Float64, p0: Float64, p1: Float64,
    pixel: Float64, sigma: Float64,
) -> List[Float64]:
    """Compute the Adams-2017 persistence image as a flat row-major list of
    length nb*np_ (rows = birth pixels, cols = persistence pixels). Weight n=1
    (weight = persistence). Each pixel is the exact Gaussian integral over it."""
    var nb = Int((b1 - b0) / pixel + 0.5)
    var np_ = Int((p1 - p0) / pixel + 0.5)
    var bc = linspace(b0, b1, nb)      # nb+1 birth corners
    var pc = linspace(p0, p1, np_)     # np_+1 pers corners

    var img = List[Float64](capacity=nb * np_)
    for _ in range(nb * np_):
        img.append(0.0)

    var n = len(dg.birth)
    for i in range(n):
        var bi = dg.birth[i]
        var pi = dg.death[i] - dg.birth[i]   # skew to persistence
        var w = pi                            # persistence weight, n=1
        # 1-D normal CDFs at the corners (separable kernel)
        var ncdf_b = List[Float64](capacity=nb + 1)
        for a in range(nb + 1):
            ncdf_b.append(norm_cdf((bc[a] - bi) / sigma))
        var ncdf_p = List[Float64](capacity=np_ + 1)
        for c in range(np_ + 1):
            ncdf_p.append(norm_cdf((pc[c] - pi) / sigma))
        # accumulate the corner-difference (exact pixel integral) into each pixel
        for a in range(nb):
            for c in range(np_):
                var val = ncdf_b[a + 1] * ncdf_p[c + 1] \
                          - ncdf_b[a] * ncdf_p[c + 1] \
                          - ncdf_b[a + 1] * ncdf_p[c] \
                          + ncdf_b[a] * ncdf_p[c]
                img[a * np_ + c] += w * val
    return img^


def main() raises:
    var av = argv()
    if len(av) < 2:
        print("usage: ./persimage <pd.txt> [b0 b1 p0 p1 pixel sigma]")
        return
    var b0 = atof(String(av[2])) if len(av) > 2 else 0.0
    var b1 = atof(String(av[3])) if len(av) > 3 else 1.0
    var p0 = atof(String(av[4])) if len(av) > 4 else 0.0
    var p1 = atof(String(av[5])) if len(av) > 5 else 1.0
    var pixel = atof(String(av[6])) if len(av) > 6 else 0.2
    var sigma = atof(String(av[7])) if len(av) > 7 else 1.0

    var dg = parse_diagram(String(av[1]))
    var nb = Int((b1 - b0) / pixel + 0.5)
    var np_ = Int((p1 - p0) / pixel + 0.5)

    var t0 = perf_counter_ns()
    var img = persistence_image(dg, b0, b1, p0, p1, pixel, sigma)
    var ms = Float64(perf_counter_ns() - t0) / 1.0e6

    var total = 0.0
    for i in range(len(img)):
        total += img[i]
    print("# mojo-tda persistence image (Adams 2017, exact Gaussian integral)")
    print("# points: ", len(dg.birth), "   resolution: ", nb, "x", np_,
          "   sigma: ", sigma, sep="")
    print("# compute_ms: ", ms, "   img_sum: ", total, sep="")
    print("# image (row-major, rows=birth, cols=persistence):")
    for a in range(nb):
        var line = String("")
        for c in range(np_):
            if c > 0: line += " "
            line += String(img[a * np_ + c])
        print(line)
