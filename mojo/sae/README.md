# mojo/sae — sparse-autoencoder encode + TopK

The standard SAE inference path — which learned / monosemantic features fire on a residual-stream
vector.

## Method

```
x_norm = x / (‖x‖ + 1e-6)          normalize
x_c    = x_norm − b_dec             center
pre    = x_c @ W_enc + b_enc        encode (matvec + bias)
z      = TopK(pre, K)               sparsify — keep top-K values, ReLU the rest
```

References: Bricken et al. 2023; Gao et al. 2024 (TopK SAEs). Decode is a follow-on kernel using
the same weights.

## I/O

- **Input** — `input.txt` (one `d_model` vector), `W_enc.txt` (`d_model × d_sae`, row-major),
  `b_enc.txt`, `b_dec.txt`, all whitespace-separated Float32.
- **Output** — the K nonzero `(feature_index, value)` pairs of `z`, plus timing.

## Build & run

```bash
pixi run mojo build mojo/sae/sae_encode.mojo -o sae_encode
./sae_encode input.txt W_enc.txt b_enc.txt b_dec.txt K [num_workers]
```

Float32; SIMD-8 on the `d_model` axis, parallelized over `d_sae` features; TopK via a size-K
min-heap. Validated against a NumPy reference.
