# mojo/pca — top-K PCA (centered covariance)

Top-K principal components of a residual-stream activation cloud — the dominant variance
directions of the representation. CPU SIMD + parallelized.

## Method

```
μ        = mean(X, axis=0)
X_c      = X − μ
C        = X_cᵀ X_c / (n−1)              # covariance
λ_k, v_k = top-K eigenpairs of C          # power iteration + Gram–Schmidt deflation
```

The eigenvectors `v_k` are the principal components (unit-norm); `λ_k` are the explained
variances (descending). The top-K explained-variance ratio is reported.

## I/O

- **Input** `points.txt` — one point per line, `d` whitespace-separated Float32 (same format as
  `numpy.savetxt`, the input to `sklearn.PCA`).
- **Output** — per-component `λ` and explained-variance ratio, the leading vector entries, and timing.

## Build & run

```bash
pixi run mojo build mojo/pca/pca.mojo -o pca
./pca points.txt K [num_workers] [num_power_iters]
```

Float32 throughout; SIMD-8 on the `d_model` axis, parallelized over covariance/matvec rows.
Validated against NumPy / scikit-learn.
