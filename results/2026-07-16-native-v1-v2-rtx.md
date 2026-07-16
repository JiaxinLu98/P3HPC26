# Native V1/V2 (wgpu-native C++) — the full protocol ladder without a browser

**Date:** 2026-07-16 · **Device:** RTX 3060 Laptop (6GB), driver 592.27, Vulkan
**Code:** `native/engine_v1.hpp` + `engine_v2.hpp` — C++ ports of src/v1 and
src/v2. V1 = browser-V1 defaults (indirect dispatch, hash join, 32-bit sort).
V2 = the browser CHAMPION config, fixed (bs join, fused dedup−setdiff pool
merge, sortbits auto→24, calibrated capacity policy, pool 27,262,976 rows).
**Protocol:** 7 process runs, discard 2, median of 5; counts gate every run
(exact Souffle match, 14/14 PASS; toy gate 3/3 variants PASS).

## Results (linux, analysis SCC medians)

| engine | browser (Chrome/D3D12) | native (wgpu/Vulkan) | browser tax | native vs CUDA 6568 ms |
|---|---|---|---|---|
| V0 faithful | 14,676 ms | 5,264 ms | 9.4 s (64%) | 1.25× |
| V1 indirect dispatch | 6,383 ms | **3,862 ms** | 2.5 s (39%) | 1.70× |
| V2+knobs champion | 2,996 ms | **1,360 ms** | 1.6 s (55%) | **4.83×** |

Native e2e medians: V1 4,003 ms · V2 1,510 ms. Spread <2% (V1), <1% (V2).

Protocol counters (native, linux): V1 submits=1975 / waits=558 / readbacks=541;
V2 submits=1721 / waits=131 / readbacks=118 — matching the browser variants'
counters (555 / ~128 waits): **the port is protocol-faithful by construction
and by measurement.**

## Findings

1. **The full ladder survives leaving the browser, and the gains compound.**
   Native V2 champion runs the complete CSPA in 1.36 s on a 6GB laptop GPU —
   **4.8× the CUDA reference on the same GPU** — with exact counts.
2. **Browser tax is NOT just wait-count × 3 ms.** V2 has only ~131 waits
   (≈0.4 s at browser rates) yet loses 1.6 s in Chrome: no-wait submits
   (~1,700 per run) and JS-side command recording carry their own tax.
   V1's 2.5 s tax over 558 waits tells the same story. The protocol axis
   and the runtime axis interact — each variant's browser tax must be
   measured, not extrapolated from the microbench alone.
3. **A100 outlook:** native V2's remaining time is mostly GPU work; with the
   A100's kernel times (~3× faster than this RTX per the browser E2 brackets)
   native V2 should land near CUDA's 794 ms on the same card. To be measured
   (E7 on the a100-run branch).
4. Port scope note: native V1/V2 are FIXED configurations (ladder rungs), not
   the full knob matrix — the knob ablation remains browser-side by design.
   V2's non-fused/hash paths are not ported (champion is fused+bs).

## Reproduce

```
cmake --build native/build --config Release
./cspa_native <dataset> <dataDir> v0|v1|v2      # CSPA_POOL / CSPA_ITER_LOG env
```
