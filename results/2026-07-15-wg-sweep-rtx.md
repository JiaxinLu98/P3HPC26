# Workgroup-size sweep, join family — RTX 3060 (platform #1 of the grid)

Knob: `?wg=64|128|256` rewrites @workgroup_size + the 2D-linearization
factor of the JOIN kernels only (count/result and their bs/cap/soa
variants — the kernels host-dispatched via ceil-div; kernels covered by
the 256-based indirect args writers stay fixed). Default 256 = frozen
baseline. This is the ONLY block-shape knob WGSL exposes: no register
pressure control, no sub-group width pinning (AMD wave32/64 can even vary
per dispatch) — the CRK-HACC register×sub-group sweep is INEXPRESSIBLE in
WebGPU, which is itself a §5/§6 finding (tuning surface removed by the
portability model; recommendation: WGSL sub-group size control).

## linux, V1, single runs (GPU ms per stage; correctness exact everywhere)

| config | join:compute-size | join:fetch-result | analysis wall |
|---|---|---|---|
| hash wg=64 | 47.3 | 46.9 | 6.94 s |
| hash wg=128 | 47.6 | 50.0 | 6.45 s |
| hash wg=256 (baseline) | 46.2 | 48.2 | 6.38 s |
| bs wg=64 | 33.0 | 37.5 | 5.89 s |
| bs wg=128 | 28.1 | 33.3 | 5.85 s |
| bs wg=256 (baseline) | 28.4 | 33.6 | 5.84 s |

## Reading (Ampere cell of the per-platform grid)

- Hash probe: FLAT within ±4% — the memory-bound probe kernels saturate
  regardless of block shape; Ampere's occupancy machinery absorbs it.
- Binary search: only wg=64 degrades (~15%) — divergent search rounds need
  enough resident warps; ≥128 is equivalent to 256.
- So on Ampere the knob is a no-op at 256 vs 128. The per-platform question
  (does the optimum DRIFT on Intel's narrow EUs / Apple's UMA, or does
  WebGPU's uniform model stay flat everywhere?) is scheduled with B1–B3 —
  either answer feeds §5.4.
