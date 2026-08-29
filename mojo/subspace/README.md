# mojo/subspace — top-k SVD basis + principal angles

How two representations relate: the leading subspace of an activation cloud, and the principal
angles between two subspaces.

## Method

- **`basis`** — top-k right singular vectors via the Gram-matrix shortcut for tall-thin `X`
  (`d ≫ n`): `G = X Xᵀ` (`n × n`, small) → Jacobi eigendecomposition → back-project
  `vᵢ = Xᵀ uᵢ / ‖·‖`.
- **`pairdist`** — principal angles between subspaces `A`, `B`: `M = Aᵀ B`, angles
  `= arccos(clip(σᵢ(M)))`; for small `k`, eigendecompose `Mᵀ M` and take `√λ` (no second SVD needed).

Storage Float32, accumulation Float64 for inner products and eigendecompositions; singular values
clipped to `[−1, 1]` before `arccos`. Validated bit-close (~1e-5 fp32) against a NumPy reference and
`scipy.linalg.subspace_angles`.

## Build & run

```bash
pixi run mojo build mojo/subspace/subspace.mojo -o subspace
./subspace basis    cloud.txt [k=1] [center=0]
./subspace pairdist cloud_a.txt cloud_b.txt [k=1] [metric=sin_theta1]
```

(`subspace.mojo` is the CLI; `libsubspace.mojo` is the primitives library it imports.)
