# mojo/sipit — SIPIT nearest-neighbor scorer

Batch nearest-neighbor scoring between an embedding set and an activation set — the per-layer
structure primitive (how each activation relates to a reference embedding set across depth).
Python I/O (numpy), Mojo compute.

## Method

Loads `.npy` arrays via numpy, copies them into Mojo-owned memory (avoids Python-GC hazards), then
runs SIMD-vectorized parallel nearest-neighbor scoring (SIMD width 16).

## I/O

- **Input** — `emb.npy`, `act.npy` (Float32 arrays).
- **Output** — score arrays written under `<out_prefix>`.

## Build & run

```bash
pixi run mojo run mojo/sipit/sipit_scorer.mojo -- emb.npy act.npy out_prefix
```
