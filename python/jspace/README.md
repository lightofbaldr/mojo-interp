# jspace — global-workspace (Jacobian-lens) readout

`jspace_readout.py` reads a transformer's **residual-stream capture** and decodes, at each
layer, which concepts the model is *poised to verbalize* — its internal **workspace** —
using a fitted **Jacobian lens**, alongside the plain logit-lens as a baseline.

## Method

Anthropic, *"Verbalizable Representations Form a Global Workspace"* (transformer-circuits,
2026); reference implementation [`anthropics/jacobian-lens`]. At source layer `L`:

```
workspace_logits(L) = unembed( J_L @ h_L )     # what layer L is poised to say
logit_lens(L)       = unembed( h_L )           # baseline: no lens
unembed(x)          = (rmsnorm(x) * norm_w) @ W_U^T
```

A Jacobian lens `J_L : R^D → R^D` maps layer-`L` residuals into the model's final-layer
basis. Fitted lenses for several open models are published on the Hugging Face Hub as
`*_jacobian_lens.pt` checkpoints — the tool consumes one of those plus the target model's
final RMSNorm weight and unembedding (`lm_head`).

## Inputs

| flag | what |
|------|------|
| `--capture` | `.npz` with `sample` `[N, L, D]` (residual stream: positions × layers × d_model) and optional `meta` `[N, 2]` = (item_index, token_position) |
| `--lens` | Jacobian-lens checkpoint `.pt` — `{J: {layer: [D,D]}, source_layers, d_model}` |
| `--norm-weight` | final RMSNorm weight `[D]` (`.npy`, or raw fp32 `.bin` with `--d-model`) |
| `--lm-head` | unembedding `[vocab, D]` (`.npy`, or raw fp32 `.bin` with `--vocab --d-model`) |
| `--tokenizer` | HF tokenizer id/path, to decode concept ids |
| `--rmsnorm-offset` | `1.0` for `(1 + weight)` RMSNorm families (Gemma, Qwen3); `0.0` otherwise |
| `--slot-offset` | capture slot for source-layer `L` is `L + slot_offset` (default `1`: slot 0 = embeddings) |

## Run

```bash
python jspace_readout.py \
  --capture residuals.npz --lens model_jacobian_lens.pt \
  --norm-weight norm_weight.npy --lm-head lm_head.npy \
  --tokenizer <hf-tokenizer-id> --rmsnorm-offset 1.0 --topk 6
```

## Export the unembed from any HF model

```python
m = AutoModelForCausalLM.from_pretrained(ID, torch_dtype="float32")
np.save("norm_weight.npy", m.model.norm.weight.detach().numpy())
np.save("lm_head.npy",     m.lm_head.weight.detach().numpy())   # if tied: m.model.embed_tokens.weight
```

## References

- Anthropic, *"Verbalizable Representations Form a Global Workspace"* (transformer-circuits, 2026)
- `anthropics/jacobian-lens` — reference implementation
- Published fitted lenses: `*_jacobian_lens.pt` on the Hugging Face Hub
