# Run record: linux, CUDA gdlog baseline vs WebGPU faithful V0 — same GPU

Hardware: NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), driver 592.27 (nvidia-smi in WSL: 590.70 / CUDA 13.1 runtime)
CUDA side: gdlog compiled in WSL2 Ubuntu 22.04, nvcc 12.6, `-DCMAKE_CUDA_ARCHITECTURES=86`, RelWithDebInfo
WebGPU side: Chrome 152 (native Windows), faithful V0, timestamp-query GPU times
Dataset: linux (assign 1,981,259; dereference 7,502,956); Souffle ground truth VF=5,509,641 / VA=30,938,106 / MA=13,777,625
WebGPU correctness vs Souffle: exact match (all three relations).

## Headline

| | CUDA (gdlog) | WebGPU V0 (faithful) | ratio |
|---|---|---|---|
| analysis SCC wall | 7.351 s (chrono; internal timer 6.786 s) | 14.868 s | **2.02x** |
| end-to-end | 10.77 s real (incl. fscanf parse of 9.5M text lines) | 16.75 s (incl. .bin fetch + init 0.36 s) | — |

Application efficiency of the out-of-box faithful port ≈ **0.49** on the same
GPU — the V0 data point for the cascade plot.

## join_detail segment comparison (seconds)

| segment | CUDA (event timers) | WebGPU V0 (GPU timestamps) |
|---|---|---|
| compute size | 0.085 | 0.046 |
| reduce + scan | 0.102 | 0.077 |
| fetch result | 0.194 | 0.047 |
| sort | 0.737 | 0.948 (join:sort) + 0.121 (load:sort) |
| build index (newt) | 0 | 0.008 |
| merge | 0.047 | 0.055 |
| unique | 0.156 | 0.029 |

CUDA lie-loop detail: memory alloc 0.505, Join 1.554, merge full 0.142,
rebuild full (index) 2.209, rebuild delta 0.128, set diff 0.212.
WebGPU lie-loop GPU time: merge-full 0.594, index-full 0.496, set-diff 0.274,
rebuild-delta 0.034.

## Findings

1. **Kernel-for-kernel, WebGPU is competitive**: every join_detail segment is
   within ~1.3x of CUDA (several are faster — different timing methodology
   caveat applies: CUDA events bracket host sync, WebGPU timestamps are
   GPU-side only). The 2x end-to-end gap is NOT in the kernels.
2. **The gap is host orchestration**: WebGPU V0 GPU-busy total ≈ 2.8 s of
   14.9 s wall (19% utilisation) — per-iteration readbacks, per-op submits,
   chunk binary-search readbacks. This is precisely what the V1/V2 variants
   (indirect dispatch, batched readback) attack; parity with CUDA is a
   plausible target.
3. **CUDA's own hotspot is full-index rebuild** (2.21 s of 6.8 s), which its
   join_detail table does not even show — reproducing gdlog's op ordering
   faithfully also reproduced its cost structure.
4. Methodology caveats to state in the paper: CUDA measured under WSL2
   (small launch-latency overhead vs native Linux); WebGPU under native
   Windows Chrome; both on the identical physical GPU. gdlog's internal
   timer (6.79) vs chrono (7.35) discrepancy mirrors the timer-validation
   practice of the CRK-HACC paper.
5. ~~gdlog's CSPA binary prints no final relation counts~~ RESOLVED: patched
   cspa.cu to print full sizes; CUDA output VF=5,509,641 / MA=13,777,625 /
   VA=30,938,106 — exact three-way agreement (CUDA = Souffle = WebGPU).

## Addendum: CUDA API profile (nsys under WSL2, same run)

Kernel-level GPU trace is unavailable under WSL2 nsys ("does not contain CUDA
kernel data") — documented methodology limitation; gdlog's internal cudaEvent
timers vs chrono (6.79 vs 7.35 s, 8%) serve as the timer cross-check instead.
The CUDA API summary is itself a finding — **gdlog's CUDA baseline is also
host-orchestration-heavy**:

| API | calls | total time |
|---|---|---|
| cudaDeviceSynchronize | 3,713 | 4.47 s (incl. kernel-wait) |
| cudaMemcpy | 1,186 | 1.14 s |
| cudaStreamSynchronize | 2,314 | 1.12 s |
| cudaMalloc | 4,771 | 0.50 s |
| cudaFree | 4,692 | 0.45 s |
| cudaLaunchKernel | 6,610 | 0.07 s |

6,610 kernel launches ≈ the WebGPU port's ~6,300 dispatches — faithful
structure confirmed at the launch-count level too.

## Addendum: WebGPU per-stage CPU wall brackets (2×2 timing complete)

The WebGPU build now records per-stage CPU wall time (submit + wait +
readback, semantics matching gdlog's cudaEvent brackets) alongside GPU
timestamps; the report's non-GPU column = per-stage orchestration overhead.
Re-run linux headed to obtain the at-scale table.
