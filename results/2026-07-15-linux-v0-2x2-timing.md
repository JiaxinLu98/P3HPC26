# Run record: linux, WebGPU faithful V0 — complete 2×2 per-stage timing

Hardware: RTX 3060 Laptop, Chrome 152, native Windows. Dataset: linux.
CPU column = per-stage wall (submit + wait + readback; semantics match gdlog's
cudaEvent brackets). GPU column = timestamp-query kernel time.
Debug instrumentation (device.lost listener, per-iteration log) disabled.

## Totals

- CPU (wall across stages): ≈ 15.84 s
- GPU (kernel execution):   ≈ 2.70 s
- Orchestration (non-GPU):  ≈ 13.14 s (**83%**)
- Bracketed phase calls: ≈ 1,960 → **avg 6.7 ms wall per phase, 1.4 ms GPU**
  → fixed cost per WebGPU submit/readback roundtrip ≈ 5-8 ms, vs tens of µs
  for a cudaDeviceSynchronize. This ~100-1000× per-roundtrip gap is the
  structural difference V1/V2 must attack.

## Per-stage table (ms)

| Stage | CPU | GPU | non-GPU | calls |
|---|---|---|---|---|
| lie:merge-full | 2733.9 | 580.0 | 2153.9 | 120 |
| join:reduce-scan | 2254.8 | 75.9 | 2178.9 | 282 |
| join:sort | 1835.0 | 934.6 | 900.4 | 228 |
| lie:set-diff | 1764.1 | 268.3 | 1495.8 | 123 |
| join:unique | 1369.4 | 25.9 | 1343.5 | 228 |
| join:fetch-result | 1270.1 | 46.1 | 1224.0 | 265 |
| join:compute-size | 1269.4 | 45.3 | 1224.1 | 282 |
| join:merge | 1047.8 | 54.5 | 993.3 | 100 |
| lie:index-full | 1004.1 | 490.2 | 513.9 | 94 |
| lie:rebuild-delta | 417.9 | 33.9 | 384.0 | 120 |
| load:sort | 384.0 | 90.1 | 293.9 | 3 |
| copy:project | 190.5 | 3.8 | 186.7 | 56 |
| join:build-index | 165.8 | 8.4 | 157.4 | 49 |
| load:unique | 50.4 | 2.4 | 48.0 | 3 |
| load:index | 41.6 | 23.8 | 17.8 | 3 |
| lie:init-delta | 37.3 | 16.4 | 20.9 | 4 |

## Findings

1. **join:sort is the only GPU-bound stage** (GPU = 51% of its wall) — the
   sole stage where kernel-level optimisation pays; everywhere else the fix
   is control flow, not kernels. This is the §5 hotspot-selection evidence.
2. Highest-leverage orchestration stages: join:reduce-scan (30× overhead,
   282 calls — scan + two 4-byte readbacks per join), lie:merge-full,
   lie:set-diff, join:unique (53×).
3. Cross-check vs CUDA segment timers (results/2026-07-14): e.g.
   compute-size wall 1.27 s vs CUDA 0.085 s (15×) while GPU time (45 ms) is
   comparable-or-better — every row repeats the same story: kernels are
   competitive, roundtrips are not.
4. Wall total slightly above the uninstrumented run (15.8 vs 14.9 s):
   CPU-bracket instrumentation + run variance; note when quoting.
