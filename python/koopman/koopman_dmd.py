#!/usr/bin/env python3
"""Koopman / Dynamic Mode Decomposition (DMD) — a spectral-phase-portrait instrument for the
depth-dynamics of a transformer forward pass.

Treats each token position's layer-sequence h_0, h_1, ..., h_L as a trajectory of a (linearized)
dynamical system, and for each layer transition L -> L+1 fits the local Koopman/DMD operator A_L
from the position ensemble, then reads its eigenvalue spectrum as a phase portrait of the forward pass:

  |lambda| < 1              compression / COLLAPSE
  |lambda| > 1              expansion / IGNITION
  complex lambda, |lambda|~1  OSCILLATION = the LOOP / reflection / "collapse-more-than-once" detector
  base-vs-trained spectral shift  = training BIFURCATION (spectral fingerprint of what training did)

Third instrument beside b0 (mojo-tda) and participation ratio. DMD = SVD + eigendecomp (Schmid 2010).
GUARDRAIL (know where the linear surrogate lies): per-layer manifold-reconstruction error is reported
with the spectrum — a high recon-error layer means the linear read is untrustworthy there.

Input: a hidden_sample .npz with sample[N, H, D] — the same capture the b0/PR tools consume. Public
method on plain tensors; no model IP. Uses torch (GPU if available) for the SVD/eig — falls back to CPU.
"""
import sys, numpy as np, torch

def dmd_spectrum(X, Y, rank, eps=1e-10):
    """Exact DMD on snapshot pair (columns = snapshots). X,Y: [D,N] torch. -> (eigmag, eigimag_mask, err)."""
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)       # U[D,k] S[k] Vh[k,N]
    r = int(min(rank, (S > S[0] * eps).sum().item())) if S[0] > 0 else 1
    Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r, :].mH                 # [D,r] [r] [N,r]
    Atil = Ur.mH @ Y @ Vr @ torch.diag(1.0 / Sr)              # [r,r] reduced operator
    eigs = torch.linalg.eigvals(Atil)                         # complex spectrum
    Yhat = (Ur @ Atil.to(Ur.dtype) @ Ur.mH) @ X               # one-step linear reconstruction of Y
    err = float((Y - Yhat).norm() / (Y.norm() + 1e-30))
    return eigs.cpu().numpy(), err

def main():
    if len(sys.argv) < 2:
        sys.exit("usage: koopman_dmd.py hidden_sample.npz [rank=128] [band=0.1]")
    npz = np.load(sys.argv[1]); rank = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    band = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    key = "sample" if "sample" in npz.files else npz.files[0]
    S = torch.tensor(npz[key].astype(np.float32), device=dev)  # [N,H,D]
    N, H, D = S.shape
    print(f"# koopman-dmd | sample {tuple(S.shape)} (N pos, H states, D={D}) | rank<= {rank} | dev={dev}")
    print(f"# {'L->L+1':>7} {'spec_radius':>11} {'n_ignite':>9} {'n_oscill':>9} {'recon_err':>10}")
    radii = []
    for L in range(H - 1):
        eigs, err = dmd_spectrum(S[:, L, :].T, S[:, L + 1, :].T, rank)
        mag = np.abs(eigs)
        sr = float(mag.max())
        n_ignite = int(np.sum(mag > 1.0 + 1e-6))
        n_osc = int(np.sum((np.abs(eigs.imag) > 1e-6) & (np.abs(mag - 1.0) < band)))
        radii.append(sr)
        print(f"# {L:>4}->{L+1:<2} {sr:>11.3f} {n_ignite:>9} {n_osc:>9} {err:>10.3e}")
    radii = np.array(radii); peak = int(radii.argmax())
    print(f"# spectral-radius PEAK at L{peak}->{peak+1} (|lambda|_max={radii[peak]:.3f}); "
          f"range [{radii.min():.3f}, {radii.max():.3f}]")
    print("# interp: |l|<1 collapse, |l|>1 ignition, complex |l|~1 = loop; base-vs-trained shift = "
          "training bifurcation. High recon_err layers = linear read untrustworthy there.")

if __name__ == "__main__":
    main()
