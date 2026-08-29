# mojo/jspace — Jacobian-lens workspace readout (Mojo)

A **live-interpretability** readout in Mojo: given a residual-stream activation `h` at layer ℓ,
project it through the layer's **Jacobian** `J_ℓ`, apply the model's final RMSNorm (logit-lens
convention), decode into a concept dictionary `E` (a slice of the unembedding), and report the top
concepts the **workspace** lights up. Sibling of `mojo/sae`. Byte-exact diff-validated against a
NumPy oracle at every step.

Method: Anthropic, *"Verbalizable Representations Form a Global Workspace"* (transformer-circuits,
2026); reference implementation `anthropics/jacobian-lens`.

## Two readout paths

| | file | what |
|---|---|---|
| **Offline** | `jspaces_encode.mojo` | `h → J_ℓ·h → rmsnorm·g → E·x → TopK`, with `--rownorm` / `--baseline` sharpen modes. Two matvecs + a nonlinear norm. |
| **Live (folded)** | `jlens_live.mojo` | The offline readout **folded into one matvec** — a resident kernel that loads the fold once and reads one activation per token. |

### The fold — why the live path is one matvec

```
M_ℓ = diag(1/‖E_c‖) · E · diag(g) · J_ℓ        # [K_c, D]  — precompute ONCE, offline
b_ℓ = M_ℓ · h_ref                               # [K_c]     — foldable baseline
live readout per token:  raw = M_ℓ·h − b_ℓ ; TopK          # ONE matvec, no rmsnorm
```

`rmsnorm(J_ℓ·h)` scales the whole vector by a single positive scalar `1/rms(J_ℓ·h)` —
**rank-invariant**, so it drops out of `TopK`. `TopK(M_ℓ·h)` is therefore *exactly* the offline
rownorm readout's `TopK` — **measured ranking-lossless: top-16 concept agreement = 1.0000** on real
probes (the fold is model-agnostic). The baseline subtract is the one lossy fold-step (exact only
when `rms(J·h) ≈ rms(J·h_ref)`) — measured, not assumed.

## Build

```bash
pixi run mojo build mojo/jspace/jspaces_encode.mojo -o jspaces_encode
pixi run mojo build mojo/jspace/jlens_live.mojo    -o jlens_live
```

### GPU variants

`jspaces_encode_gpu.mojo` and `jlens_live_gpu.mojo` run the decode matvec on an NVIDIA GPU (the
host does the cheap `J·h`/RMSNorm pre-step and the TopK). The live GPU kernel keeps the fold matrix
`M_l` resident and reads one activation per token — a `--fp32` fast path trades the Float64 byte-exact
guarantee for ~half the resident memory and µs-scale launches (validated on TopK-index agreement).
`K_c` must be a multiple of 8.

```bash
pixi run mojo build mojo/jspace/jspaces_encode_gpu.mojo -o jspaces_encode_gpu
pixi run mojo build mojo/jspace/jlens_live_gpu.mojo     -o jlens_live_gpu
```

Mojo bakes a single GPU target arch into each binary, so **build on the target arch** (validated on
discrete Blackwell, `sm_120`); the Float64 kernels are byte-exact to the NumPy oracle and the CPU tools.

## Run

```bash
# offline: h, the layer Jacobian, and a concept dictionary (rows of the unembedding)
./jspaces_encode h.txt J_l.txt E_concept.txt K [num_workers] [--rownorm] [--baseline=h_ref.txt]

# live folded: load the fold M (binary = fast), stream T activation records, one readout each
./jlens_live M_l.bin h_records.txt K [b_l.bin] [num_workers] [--dim=D]
```

All inputs are whitespace text (or raw little-endian fp32 `.bin` for the fold matrix) so results
diff byte-for-byte against a NumPy reference. Reductions accumulate in `Float64`; `TopK` ties break
by value-descending then concept-index-ascending, matching the oracle's stable argsort.

## Input shapes

- `h.txt` — one vector, `D` values (the residual-stream activation)
- `J_l.txt` — `D × D` row-major (the layer's workspace Jacobian; produced by an offline fit step)
- `E_concept.txt` — `K_c × D` row-major (`K_c` rows of the unembedding = the concept dictionary)
- `M_l.bin` / `.txt` — `K_c × D` folded readout matrix for the live path
- `norm_g.txt`, `b_l` — optional final-norm weight and foldable baseline

## Validation

Both kernels reproduce a NumPy oracle to 6 decimals on synthetic fixtures, and the fold's
rank-invariance (`folded TopK ≡ offline TopK`) holds exactly. Float64 accumulation gives
cross-implementation bit-exactness.

## References

- Anthropic, *"Verbalizable Representations Form a Global Workspace"* (transformer-circuits, 2026)
- `anthropics/jacobian-lens` — reference implementation
- Sibling readout: [`../sae`](../sae) (SAE encode + TopK)
