# mojo/twonn — TwoNN intrinsic dimension (Facco 2017)

Estimates the *true* local dimensionality of a point cloud from nearest-neighbor ratios — the
intrinsic dimension of a "thought," independent of the ambient `d_model`.

## Method

For each point, `μ = r₂ / r₁` (2nd- over 1st-nearest-neighbor distance). Under a manifold of
intrinsic dimension `d`, `log μ` is Exponential(rate `d`), giving the maximum-likelihood estimator

```
d̂ = N_valid / Σ_i log(μ_i)
```

where `N_valid` drops degenerate `μ = 1` (duplicate points / NN ties).

Reference: Facco, d'Errico, Rodriguez, Laio, *"Estimating the intrinsic dimension of datasets by a
minimal neighborhood information"* (Sci. Rep. 2017).

## I/O

- **Input** — points, one per line, `d` whitespace-separated floats.
- **Output** — `n`, `d`, `N_valid`, the intrinsic dimension, and timing.

## Build & run

```bash
pixi run mojo build mojo/twonn/two_nn.mojo -o two_nn
./two_nn points.txt [num_workers]
```

Float32; width-8 SIMD over coordinates; parallelized with per-worker partial accumulators.
