# python/koopman — Koopman / DMD spectral phase portrait

The dynamical read on a forward pass: treat each token's layer-sequence `h₀ … h_L` as a trajectory
of a linearized dynamical system, fit the local Koopman/DMD operator per layer transition, and read
its eigenvalue spectrum as a phase portrait of depth.

## Method

Per transition `L → L+1`, fit the reduced operator `A_L` from the position ensemble
(DMD = SVD + eigendecomposition, Schmid 2010) and read the spectrum:

- `|λ| < 1` — compression / **collapse**
- `|λ| > 1` — expansion / **ignition**
- complex `λ`, `|λ| ≈ 1` — **oscillation / loop** (reflection / "collapse-more-than-once")
- base-vs-trained spectral shift — training **bifurcation** (a spectral fingerprint of training)

**Guardrail (know where the linear surrogate lies):** per-layer manifold-reconstruction error is
reported alongside the spectrum — a high recon-error layer means the linear read is untrustworthy
there.

## I/O

- **Input** — a `hidden_sample.npz` with `sample[N, L, D]` (the same capture the `tda` / participation-
  ratio tools consume).
- **Output** — the per-layer eigenvalue spectrum + the reconstruction-error guardrail.

## Run

```bash
python python/koopman/koopman_dmd.py capture.npz
```

Uses torch (GPU if available) for the SVD/eig, with a CPU fallback. References: Schmid,
*J. Fluid Mech.* (2010); Koopman (1931).
