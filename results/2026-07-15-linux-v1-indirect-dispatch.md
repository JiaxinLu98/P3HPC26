# Run record: linux, V1 (indirect dispatch) vs V0 — first variant-ladder rung

Hardware: RTX 3060 Laptop (forced via `--force_high_performance_gpu`; puppeteer
headed, Chrome 150). Dataset: linux. Both variants same session conditions,
single run each. Correctness: all three relations match Souffle ground truth
exactly (VF 5,509,641 / VA 30,938,106 / MA 13,777,625) for BOTH variants.

## What V1 changes (and only this)

Same algorithm, same kernels, same slicing. Per RA op / merge step the
intra-op host synchronisation is removed:
- sort→dedup(→index) and split→set-op→pack chains recorded into ONE encoder,
  submitted once; GPU-computed sizes flow via meta/args buffers +
  `dispatchWorkgroupsIndirect` (index_meta.wgsl derives map_size on GPU with
  the integer load-factor formula; host mirrors use the identical formula).
- TDR slices submitted back-to-back without per-slice waits.
- Remaining host syncs per join: result total (for the output allocation,
  the sync gdlog also has) + final newt count. Whole merge phase: ONE
  readback for all relations' (delta, full) counts via a counters buffer.
- Memory trade: capacity-bound allocation (dedup out ≤ in, diff ≤ newt,
  map ≤ mapSize(capacity)) instead of exact post-readback sizes.

## Headline numbers (same-session pair)

| metric | V0 | V1 | ratio |
|---|---|---|---|
| end-to-end | 16.74 s | 7.40 s | **2.26×** |
| analysis scc | 15.06 s | 6.09 s | **2.47×** |
| init scc | 346 ms | 253 ms | 1.37× |
| host waits | 3440 | 555 | **6.2×** |
| readbacks | 1157 | 541 | 2.1× |
| submits | 3440 | 1968 | 1.7× |
| peak tracked GPU mem | 1.99 GB | 3.96 GB | 0.50× (cost) |
| GPU kernel time (sum) | ~2.7 s | ~2.9 s | ~parity |

- GPU time is unchanged (same kernels/algorithm) — the entire win is
  orchestration, confirming the V0 diagnosis (83% orchestration share).
- **V1 analysis (6.09 s) is now FASTER than CUDA gdlog on the same machine
  (7.35 s chrono / 6.79 s timer, WSL2)** — with the WSL2 measurement caveat.
- Remaining V1 overhead: 555 waits × ~5-8 ms ≈ 3-4 s — matches the gap
  between 6.09 s wall and ~2.9 s GPU. V2's batched-readback target.

## Incidents / findings for §4-§5

1. **WGSL reserved word**: `meta` is reserved; an invalid shader module made
   every encoder that referenced its pipeline silently drop ALL its commands
   (uncaptured validation errors only) — set-op outputs read back as 0 and
   the fixpoint "converged" early with wrong results. Migration-productivity
   anecdote: reserved-word collisions fail late and non-locally in WebGPU.
2. **Batching vs TDR tension**: on the Intel iGPU (headless default), V1's
   batched command buffers exceed the ~2 s Windows TDR budget that V0's
   per-stage submits stayed under — `DXGI_ERROR_DEVICE_HUNG` in analysis
   iter 1. The faithful V0 is accidentally TDR-safe; the optimised variant
   must re-introduce packet-size control on slow adapters. (On RTX 3060 the
   longest packet is well under budget.)
3. **Adapter selection**: `powerPreference: 'high-performance'` is ignored
   on Windows Chrome (crbug.com/369219127) even headed; the working knob is
   the `--force_high_performance_gpu` browser flag. Environment-archive the
   adapter line every run.
4. Memory doubles (capacity allocation + in-flight batching). On 6 GB VRAM
   this is fine for linux; for httpd it will make the V0 OOM worse — V2's
   pooling must address it.

## V1 per-stage GPU (ms, RTX 3060)

join:sort 948 | lie:merge-full 543 | lie:index-full 536 | lie:set-diff 277 |
lie:rebuild-delta 126 | join:reduce-scan 77 | join:merge 60 | join:fetch 48 |
join:compute-size 46 | join:unique 30 | join:build-index 10 | copy:project 4
(load:sort 119 one-time). CPU walls: join ops 2.87 s total, merge phase
2.90 s total, copies 0.52 s.
