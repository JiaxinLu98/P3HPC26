# Native V0 end-to-end (wgpu-native C++, linux dataset)

**Date:** 2026-07-15
**Code:** measure-v1 frozen kernels, `native/` C++ port (eclat-style, eliemichel WebGPU-distribution `wgpu-v24.0.0.2`, backend switchable to Dawn via `-DWEBGPU_BACKEND=DAWN`)
**Device:** NVIDIA GeForce RTX 3060 Laptop GPU (6GB), driver 592.27, Windows 11
**Protocol:** 7 process-level runs, discard first 2, median of last 5. Counts gate on every run.
Protocol deltas vs the browser bench (footnotes for the paper): inter-run gap
5 s instead of 60 s (single light config, ~5.4 s/run, 2 GB working set; no
monotonic drift in the measured 5 — max spread 1.3%); each run is a fresh
process, so pipelines compile cold every run but *before* the timers start
(`pipelines ready` precedes t0), whereas the browser warmups also warm Dawn's
pipeline cache.

## Purpose

Isolate the **browser tax** at end-to-end scale: the same V0 faithful engine
(identical WGSL kernels byte-for-byte, identical control flow — submit+wait per
stage, readback at every decision point) run natively instead of in Chrome.

## Result (three-runtime column, same binary source, same WGSL)

| runtime | WebGPU impl / driver backend | end-to-end (linux) | vs CUDA gdlog (6568 ms) |
|---|---|---|---|
| Chrome V0 (formal median) | Dawn / D3D12, browser process model | 7533 ms | 0.87× |
| native V0, wgpu backend | wgpu-native v24 / Vulkan | 5423 ms | 1.21× |
| **native V0, Dawn backend** | **Dawn 7187 / Vulkan** | **5207 ms** | **1.26×** |

wgpu runs (ms, end-to-end): warmup 5418, 5412 · measured 5417, 5379, 5423, 5450, 5514 → **median 5423** (spread <1.3%).
Dawn runs (ms, end-to-end): warmup 5208, 5240 · measured 5207, 5194, 5213, 5168, 5230 → **median 5207** (spread <1.2%); analysis median 5029 ms.
init scc ≈ 152 ms (wgpu) / 178 ms (Dawn), analysis scc ≈ 5264 / 5029 ms.
Correctness: PASS all 14 runs (VF=5,509,641 / VA=30,938,106 / MA=13,777,625, exact Souffle match).
Protocol counters: submits=3675, waits=3671, readbacks=1157 on both (matches browser V0 stats).

Backend note: both native columns run on **Vulkan** (the Dawn 7187 prebuilt's
D3D12 backend is unavailable — "DXC dlls were built, but are not available" —
and wgpu-native also selects Vulkan on this machine). That makes the
wgpu-vs-Dawn pair a clean same-driver comparison of the WebGPU implementation
layer (Dawn 4% faster). Chrome runs Dawn over **D3D12**, so Chrome-vs-native-Dawn
(7533 → 5207 ms, **2.33 s / 31%**) is the browser-tax bound including the
D3D12/Vulkan difference; Chrome-vs-native-wgpu gives 2.11 s / 28%. Either way,
the browser process model — not the WebGPU API — is the dominant tax.
Dawn's blocking fence here is OnSubmittedWorkDone + ProcessEvents (no
wgpuDevicePoll in Dawn's C API — another API-surface divergence), which is
also exactly the browser V0's wait primitive.

## Interpretation

1. **Browser tax on V0 ≈ 2.1 s (28%)** — 7533→5423 ms with identical kernels and
   protocol. Consistent with the roundtrip microbench (native sync ≈0.103 ms vs
   Chrome decision point ≈3 ms): 3671 waits × ~(3−0.1) ms ≈ 10.6 s *worst-case
   serialization*, but browser V0 overlaps part of it; the realized tax is 2.1 s.
2. **The naive prediction (≈3.1 s = 2.7 s GPU + waits×0.103 ms) undershot.**
   The 2.7 s figure is the *timestamp-query sum*, which misses unattributed GPU
   work — per-op buffer allocation zero-init (wgpu zero-initializes like Dawn)
   and copy/readback traffic. The same effect was measured in the V2 alloc-churn
   pathology. Native V0's extra ~2.3 s over the timestamp sum is that
   unattributed work plus host-side per-op alloc churn, not API overhead.
3. **Native V0 already beats CUDA gdlog (1.21×)** before any protocol/kernel
   optimization. The optimized ladder (V1 2.30×, V2+knobs 2.19× formal) is
   therefore not an artifact of comparing against a slow browser baseline.
4. **Portability findings (implementation axis):** two Tint↔Naga dialect
   divergences surfaced and were fixed to keep one WGSL tree for both runtimes:
   - Naga v24 rejects `enable subgroups;` as an unknown enable-extension while
     Tint requires it; subgroup builtins are ungated in Naga. Native loader
     strips the directive under the wgpu backend (`wgpu_boot.hpp makeShader`).
   - Naga v24 does not unify abstract-int in `select(0, u32_expr, cond)`
     (infers i32 reject value); Tint materializes to u32. Fixed in source:
     `select(0u, …)` in `prefix_sum.wgsl` (valid for both).
   - API surface: wgpu-native v24 C header has no subgroup-size query
     (`adapter.info.subgroupMinSize/MaxSize` exist only in the JS API and Dawn).
     Native build assumes 32, override via `CSPA_SUBGROUP_SIZE`.
5. Toy correctness gate: PASS (VF=57 / VA=114 / MA=42), including the
   subgroup-based balanced-path DPI kernel under Naga.

## Reproduce

```
cd native && cmake -S . -B build && cmake --build build --config Release
cd build/Release && ./cspa_native.exe linux <repo>/public/data/cspa
# Dawn column:
cmake -S . -B build-dawn -DWEBGPU_BACKEND=DAWN && cmake --build build-dawn --config Release
cd build-dawn/Release && ./cspa_native.exe linux <repo>/public/data/cspa
```
