# CUDA gdlog baseline — formal 2+5 protocol + 3-way correctness (C1)

Same machine (RTX 3060 Laptop), gdlog compiled in WSL2 (nvcc 12.6, sm_86),
dataset linux. Protocol mirrors the WebGPU side: 2 discarded warmups + 5
measured runs, 60 s cooldown. Timing basis: `std::chrono` wall clock around
the analysis SCC — the exact counterpart of the WebGPU side's
performance.now() bracket (gdlog's internal per-stage timer sums ~2-8%
lower; per-stage comparisons use timer-vs-timestamp separately).

## Result

- analysis SCC (chrono): **median 6 568 ms** (6 503–6 660, ±1.2%);
  runs: 6640*, 6568*, 6594, 6503, 6568, 6660, 6532 (*warmup, discarded)
- init SCC ~312 ms
- WSL2 measurement caveat applies (documented since the first baseline).

## 3-way correctness table (linux) — now complete

| relation | WebGPU (all variants) | CUDA gdlog | Souffle |
|---|---|---|---|
| value_flow | 5 509 641 | 5 509 641 | 5 509 641 |
| memory_alias | 13 777 625 | 13 777 625 | 13 777 625 |
| value_alias | 30 938 106 | 30 938 106 | 30 938 106 |

(gdlog's count printing was commented out upstream; restored and rebuilt.
Counts identical across all 7 CUDA runs.)

## Corrected application-efficiency ratios (median ÷ median)

| config | analysis | vs CUDA |
|---|---|---|
| V0 faithful | 14 676 ms | 0.45× |
| V1 | 6 383 ms | **1.03× (parity)** |
| V1 + 4 knobs | 5 634 ms | 1.17× |
| **V2 + bs+fused+sortbits** | **2 996 ms** | **2.19×** |

CORRECTION over earlier single-run denominators (6 790/7 350 ms): the
formal CUDA median is faster, so all WebGPU leads narrow — "V1 beats CUDA"
becomes "V1 reaches parity (1.03×)"; the headline V2+knobs figure is
**2.19×**, not 2.4–2.6×. Earlier docs quoting the old ratios are
superseded by this record.
