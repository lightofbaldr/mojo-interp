# mojo-interp

A kit of **interpretability instruments** for large language models, written in Mojo (with a
few Python tools where the math calls for it). Each instrument reads the **residual-stream
activations** of a transformer — the per-layer hidden states, shaped `[N positions × L layers ×
D model-dims]` — and produces a geometric, topological, spectral, or dynamical readout of what the
model is representing internally.

The unifying idea: a model's forward pass leaves a trail of high-dimensional activations, and each
of these instruments is a different, well-founded lens on that trail. Together they turn raw hidden
states into legible structure.

## Notice
General-purpose interpretability tooling, Apache-2.0. This repository does not implement or describe
any separately-maintained proprietary technology; public release follows patent-counsel review.

## The instruments

Given a residual-stream capture `[N, L, D]`:

| Tool | Lens | What it reveals |
|------|------|-----------------|
| `mojo/sae` | sparse autoencoder features | which learned/monosemantic features are active |
| `mojo/pca` | principal components | the dominant variance directions of the representation |
| `mojo/twonn` | intrinsic dimension (Facco 2017) | the *true* local dimensionality of the point cloud |
| `mojo/tda` | topological data analysis — H₀ persistence, persistence images, Wasserstein/Sinkhorn | connectedness and shape of the representation manifold |
| `mojo/subspace` | top-k SVD basis + principal angles | how two representations' subspaces relate |
| `mojo/sipit` | topology / SIPIT sweep | per-layer structure across depth |
| `mojo/jspace` | global-workspace readout in Mojo (Jacobian lens) | which concepts the workspace is "poised to verbalize" at each layer — offline + a folded one-matvec live path, byte-exact validated, ranking-lossless fold |
| `python/koopman` | Dynamic Mode Decomposition spectrum (Schmid 2010) | the dynamical *phase portrait* across depth — collapse (\|λ\|<1), ignition (\|λ\|>1), oscillation/loops (complex λ≈1), and base-vs-trained *bifurcation*; reports a reconstruction-error guardrail marking where the linear read is trustworthy |
| `python/jspace` | the same workspace readout in Python | applies an off-the-shelf published `*_jacobian_lens.pt` + logit-lens to any HF model's capture — the reproduce-anywhere companion to `mojo/jspace` |

## Build

Mojo tools need a **Mojo 1.0.0 stable** toolchain (via `pixi`); Python tools need Python 3.12+ with
`numpy`, `scipy`, and `torch`.

```bash
pixi run mojo build mojo/twonn/two_nn.mojo -o twonn
./twonn points.txt

pixi run mojo build mojo/tda/h0.mojo -o h0
./h0 points.txt                    # H₀ persistence (Vietoris–Rips, single-linkage)

python python/koopman/koopman_dmd.py capture.npz    # DMD spectrum vs depth
```

Each tool reads a simple, documented input (a whitespace point-cloud text file, or an `.npz` with a
`sample[N, L, D]` array) and prints a self-describing report.

## Method references

- **Global workspace / verbalizable representations** — Anthropic, *"Verbalizable Representations
  Form a Global Workspace"* (transformer-circuits, 2026). The `jspace` readout is an implementation
  of this public method.
- **Dynamic Mode Decomposition** — Schmid, *J. Fluid Mech.* (2010); Koopman (1931).
- **TwoNN intrinsic dimension** — Facco, d'Errico, Rodriguez, Laio, *Sci. Rep.* (2017).
- **Persistent homology / persistence images** — standard TDA; distances validated against `persim`.
- **Sparse autoencoders for feature interpretability** — standard SAE literature.

## License

Apache-2.0. See `LICENSE`.
