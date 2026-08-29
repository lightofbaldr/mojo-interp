#!/usr/bin/env python3
"""jspace_readout — the global-workspace (Jacobian-lens) readout.

Reads a transformer's residual-stream capture and, at each layer, decodes which
concepts the model is "poised to verbalize" — its internal *workspace* — with a
fitted Jacobian lens, and compares that to the plain logit-lens at the same layer.

Method: Anthropic, "Verbalizable Representations Form a Global Workspace"
(transformer-circuits, 2026); reference implementation `anthropics/jacobian-lens`.
A Jacobian lens is a per-source-layer linear map J_L : R^D -> R^D into the model's
final-layer basis. The readout at source layer L is:

    workspace_logits(L) = unembed( J_L @ h_L )     # what layer L is poised to say
    logit_lens(L)       = unembed( h_L )           # baseline: no lens
    unembed(x)          = (rmsnorm(x) * norm_w) @ W_U^T

Fitted lenses for several open models are published on the Hugging Face Hub as
`*_jacobian_lens.pt` checkpoints. This tool consumes such a lens plus the target
model's final RMSNorm weight and unembedding (lm_head) matrix — nothing else.

INPUTS
  --capture     .npz with `sample` [N, L, D] (residual stream: positions x layers x
                d_model) and optional `meta` [N, 2] = (item_index, token_position).
                Capture hidden states however you like; only the array shapes matter.
  --lens        Jacobian-lens checkpoint (.pt): dict with
                  J             : {source_layer:int -> Tensor[D, D]}
                  source_layers : list[int]
                  d_model       : int
  --norm-weight final RMSNorm weight [D]      (.npy, or raw fp32 .bin with --d-model)
  --lm-head     unembedding matrix [vocab, D] (.npy, or raw fp32 .bin with --vocab --d-model)
  --tokenizer   HF tokenizer id/path, for decoding token ids to text

Export norm_weight + lm_head from any HF model in three lines:
    m = AutoModelForCausalLM.from_pretrained(ID, torch_dtype="float32")
    np.save("norm_weight.npy", m.model.norm.weight.detach().numpy())
    np.save("lm_head.npy",     m.lm_head.weight.detach().numpy())   # if tied: m.model.embed_tokens.weight

NOTES
  * RMSNorm offset: some families (Gemma, Qwen3) use x_normed * (1 + weight). If your
    exported norm weight is the RAW parameter for such a model, pass --rmsnorm-offset 1.0
    (default 0.0 = use the weight as-is).
  * Slot offset: if capture slot i is the OUTPUT of layer (i - offset) — e.g. slot 0 =
    embeddings, slot k = layer (k-1) output — pass --slot-offset 1 (the default), so lens
    source-layer L reads capture slot L + slot_offset.
"""
import argparse
import numpy as np
import torch


def load_matrix(path, shape=None):
    """Load a [.npy] array, or a raw little-endian fp32 [.bin] reshaped to `shape`."""
    if path.endswith(".npy"):
        return np.load(path)
    if shape is None:
        raise SystemExit(f"raw .bin input {path!r} needs an explicit shape (--d-model / --vocab)")
    return np.fromfile(path, np.float32).reshape(shape)


def main():
    ap = argparse.ArgumentParser(description="Jacobian-lens global-workspace readout.")
    ap.add_argument("--capture", required=True, help=".npz with sample[N,L,D] (+ optional meta[N,2])")
    ap.add_argument("--lens", required=True, help="Jacobian-lens checkpoint (.pt)")
    ap.add_argument("--norm-weight", required=True, help="final RMSNorm weight [D] (.npy or fp32 .bin)")
    ap.add_argument("--lm-head", required=True, help="unembedding [vocab, D] (.npy or fp32 .bin)")
    ap.add_argument("--tokenizer", required=True, help="HF tokenizer id/path")
    ap.add_argument("--d-model", type=int, default=None, help="D, for raw .bin inputs")
    ap.add_argument("--vocab", type=int, default=None, help="vocab size, for a raw .bin lm-head")
    ap.add_argument("--rms-eps", type=float, default=1e-6)
    ap.add_argument("--rmsnorm-offset", type=float, default=0.0,
                    help="1.0 for (1 + weight) RMSNorm families (Gemma/Qwen3); 0.0 otherwise")
    ap.add_argument("--slot-offset", type=int, default=1,
                    help="capture slot for source-layer L is L + slot_offset (default 1)")
    ap.add_argument("--items", type=int, default=3, help="how many capture items to read (needs meta)")
    ap.add_argument("--position", default="last",
                    help="'last' token of each item, or an integer token position")
    ap.add_argument("--layers", default=None,
                    help="comma-separated source layers to show (default: an even sweep of the lens)")
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    # --- unembedding: final RMSNorm weight + lm_head, in the lens's final-layer basis ---
    norm_w = load_matrix(args.norm_weight, None if args.norm_weight.endswith(".npy") else (args.d_model,))
    norm_w = torch.tensor(np.asarray(norm_w, np.float32), device=dev) + args.rmsnorm_offset
    D = norm_w.shape[0]
    wu_shape = None if args.lm_head.endswith(".npy") else (args.vocab, args.d_model)
    W_U = torch.tensor(np.asarray(load_matrix(args.lm_head, wu_shape), np.float32), device=dev)
    if W_U.shape[1] != D:
        W_U = W_U.T.contiguous()
    print(f"unembed: norm[{D}] (offset {args.rmsnorm_offset}), lm_head{tuple(W_U.shape)}", flush=True)

    def unembed(x):  # x: [D] final-basis -> logits [vocab]
        xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + args.rms_eps) * norm_w
        return xn @ W_U.T

    # --- the Jacobian lens (third-party published artifact) ---
    ck = torch.load(args.lens, map_location="cpu", weights_only=True)
    J, src = ck["J"], list(ck["source_layers"])
    print(f"lens: {len(J)} source layers {src[0]}..{src[-1]}, d_model={ck.get('d_model', D)}", flush=True)

    if args.layers:
        layers = [int(x) for x in args.layers.split(",")]
    else:  # an even sweep across the available source layers
        layers = sorted({src[round(i * (len(src) - 1) / 7)] for i in range(8)})

    # --- the residual capture ---
    hs = np.load(args.capture, allow_pickle=False)
    sample = hs["sample"]                       # [N, L, D]
    meta = hs["meta"] if "meta" in hs.files else None
    N, Lslots, Dc = sample.shape
    if Dc != D:
        raise SystemExit(f"capture d_model {Dc} != unembed D {D}")

    def topk(logits, k):
        _, idx = logits.topk(k)
        return [repr(tok.decode([int(t)])) for t in idx]

    if meta is not None:
        items = list(dict.fromkeys(meta[:, 0].tolist()))[: args.items]
        def pick_row(it):
            rows = np.where(meta[:, 0] == it)[0]
            if args.position == "last":
                return rows[meta[rows, 1].argmax()]
            want = int(args.position)
            hit = rows[meta[rows, 1] == want]
            return int(hit[0]) if len(hit) else rows[meta[rows, 1].argmax()]
        selected = [(it, pick_row(it)) for it in items]
    else:  # no meta: treat the capture as one item's positions
        row = N - 1 if args.position == "last" else int(args.position)
        selected = [(0, row)]

    final_slot = Lslots - 1
    for it, row in selected:
        resid = torch.tensor(sample[row].astype(np.float32), device=dev)  # [L, D]
        print(f"\n=== item {it} @ token row {row} ===")
        print(f"  model next-token (final slot, plain unembed): {topk(unembed(resid[final_slot]), args.topk)}")
        print(f"  {'layer':>6}  {'workspace (J-lens: poised-to-verbalize)':<52} logit-lens")
        for L in layers:
            if L not in J:
                continue
            slot = L + args.slot_offset
            if not (0 <= slot < Lslots):
                continue
            h = resid[slot]
            ws = topk(unembed(h @ J[L].float().to(dev).T), args.topk)
            ll = topk(unembed(h), args.topk)
            print(f"  L{L:>4}  {str(ws):<52} {ll}")


if __name__ == "__main__":
    main()
