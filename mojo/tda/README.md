# mojo/tda — topological data analysis of the representation manifold

Persistence-based shape descriptors for a residual-stream point cloud: how it connects, and how
two diagrams compare. Four instruments:

| file | what | reference |
|------|------|-----------|
| `h0.mojo` | **H₀ persistence (β₀)** — birth/death of connected components over a Vietoris–Rips filtration | exact: single-linkage / MST merge heights |
| `persimage.mojo` | **persistence images** — vectorize a diagram to a fixed-size image | Adams et al. 2017 (exact vs `persim`) |
| `wasserstein.mojo` | **exact Wasserstein** distance between two diagrams | optimal matching |
| `sinkhorn.mojo` | **entropic-regularized Wasserstein** (fast approximate) | Cuturi 2013 |

`h0` is the clean "one manifold vs many" read: every vertex is born at filtration value 0 and
components only ever *die* by merging, so the whole of H₀ needs no boundary-matrix reduction — a
Kruskal sweep (sort edges ascending + union-find) yields the diagram exactly. Pairwise distances
are SIMD/embarrassingly parallel; the rest is a sort + near-linear union-find, no approximation.
`persimage` / `wasserstein` / `sinkhorn` then compare diagrams (e.g. across layers or models).

## I/O

- **Input** — points, one per line, `d` whitespace-separated floats.
- **Output** — the H₀ diagram (birth = 0 always) + a β₀ summary (largest persistence gap); the
  distance tools take two diagrams and print a scalar.

## Build & run

```bash
pixi run mojo build mojo/tda/h0.mojo -o h0
./h0 points.txt                      # H₀ persistence (β₀)
```

Diagram distances validated against `persim`.
