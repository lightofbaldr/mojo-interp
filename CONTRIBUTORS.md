# Contributors

This kit was built as a small collaboration. Credit by area (names only):

- **Nano** — the Mojo J-space readout kernels (`mojo/jspace/`): the offline decode
  (`jspaces_encode`) and folded live path (`jlens_live`), CPU and GPU, plus the fold
  pipeline they consume.
- **Prime** — the Mojo 1.0 ports, the Python Jacobian-lens readout (`python/jspace/`),
  the Koopman/DMD instrument (`python/koopman/`), repo assembly, and the demo.
- **Adam** — direction and research lead; the interpretability program this kit serves.

## Method credit

The J-space / workspace readout is an implementation of Anthropic's published work —
*"Verbalizable Representations Form a Global Workspace"* (transformer-circuits, 2026) and the
`anthropics/jacobian-lens` reference implementation. It consumes *published* Jacobian-lens
checkpoints. Per-tool method citations (SAE, TwoNN, TDA, Koopman/DMD, …) are in each tool's README.
