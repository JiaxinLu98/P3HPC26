# Host-device round-trip microbenchmark (browser WebGPU)

Tool: `public/roundtrip.html` + `tools/roundtrip_test.js` (300 iterations
after 50 warmup, per-op wall clock). Run on BOTH adapters of the same
laptop, same Chrome 150.

## Results (p50 / p90, ms)

| operation | RTX 3060 (headed) | Intel gen-12lp (headless) |
|---|---|---|
| A. empty submit + onSubmittedWorkDone | 0.10 / 0.20 | 0.11 / 0.20 |
| B. 1-workgroup dispatch + wait | **3.00 / 4.00** | **3.00 / 4.00** |
| C. 4-byte copy + mapAsync readback | **2.97 / 4.00** | **3.24 / 4.10** |
| D. submit without wait (amortised) | **0.012** | 0.022 |

## Readings (§4 evidence)

1. **The decision-point cost is ~3 ms minimum** (p50 of B/C), rising to
   5–8 ms for real stages with fuller command buffers — the aggregate
   estimate from V0's 1,960 stage calls is now backed by a direct
   distribution. Against CUDA's ~10–20 µs synchronisation this is the
   150–300× structural gap at the heart of the study.
2. **It is a software-stack constant, not a hardware property**: the RTX
   3060 and the Intel iGPU — wildly different GPUs — show the SAME ~3 ms
   p50. The tax lives in the browser/driver pipeline (renderer→GPU-process
   IPC, command translation, completion signalling), not in silicon.
   (Prediction for B4: native Dawn should cut the browser share; whatever
   remains is the WebGPU API model's share.)
3. **Fire-and-forget submits are ~250× cheaper than synchronised ones**
   (D: 12 µs vs B: 3 ms) — the quantitative justification for the V1/V2
   design rule "submit freely, wait only at true decision points". V0's
   3,440 waits × ~3–7 ms ≈ its entire 8–13 s orchestration overhead;
   V2+knobs' 125 waits × ~3 ms ≈ 0.4 s, matching its measured profile.
4. Curiosity: an EMPTY submit+wait is ~0.1 ms — the pipeline fast-paths
   command buffers with no GPU work; the cost materialises with the first
   real dispatch. "Number of waits" only hurts when there is work in
   flight to drain — consistent with the V2 sync-drain accounting
   (join:tmpread-wall absorbing queued GPU work).

## Addendum (2026-07-18): CUDA-side decision-point measurement

The CUDA anchor previously cited as "tens of microseconds" is now measured
with a symmetric bracket (tools/cuda_roundtrip.cu; WSL2, nvcc 12.6 +
g++-12, same environment as the CUDA baseline): trivial kernel launch +
cudaDeviceSynchronize + 4-byte cudaMemcpy D2H, N=1000.

    p50 = 41.3 us   (p10 37.6, p90 59.1)

Timing boundaries mirror the browser bracket (host-side clock from
"decide to read a GPU value" to "4 bytes usable on host"; trivial GPU
work isolates the protocol floor). Paper numbers updated accordingly:
browser ~3 ms vs CUDA ~40 us = ~73x per decision point (supersedes the
~20 us / 100-1000x phrasing).
