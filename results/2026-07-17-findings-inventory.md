# Findings inventory — everything the paper can claim, with sources

Compiled 2026-07-17, after all three platforms closed. Categories:
[P] positive result · [N] negative/limitation result · [M] methodological.
Every number traces to a formal 2+5 archive; single-run/sanity numbers are
marked. Sources are results/ docs unless noted.

## Headline results

- **H1 [P] The protocol ladder carries WebGPU from 0.45× to parity-and-beyond
  vs same-card CUDA.** RTX browser: V0 0.45× → V2+knobs 2.19×. A100 native:
  v0 7.7× slower → v2 1.25×; postgresql v2 **0.73× (27% faster than CUDA)**;
  httpd v2 (Dawn) 1.05×. (rtx3060-summary, a100-summary)
- **H2 [P] Native PP=0.84 across three platforms; CUDA cannot even cover
  them.** Cascade/navigation: 0.33 code divergence buys 5.4× PP (0.155→0.843).
  (figs/2026-07-17-cascade, navigation; sloc-divergence)
- **H3 [P] The capacity-inversion verdict, three platforms deep**: 6GB WDDM
  inverts pure V2 (53.8s, ±2.6× spread); 40GB dGPU (+5.1%, no inversion) and
  24GB UMA (1.69× V0, ±0.6%) do not. Pre-registered, adjudicated.
  (linux-v2-batched-readback, a100 E2 record, m4pro-linux-matrix)

## Protocol axis (§4)

- **F1 [P] V0-vs-CUDA decomposes into three independently measured
  components**: sync unit price (µs vs ms vs 3ms browser × 3,671 waits),
  allocation model (forced zero-init, unattributed-wall bracket), kernel
  implementations (ours 2.8s vs gdlog 4.7s device-side; nsys-grade:
  calculate_index_hash = 35% of gdlog kernels). Sums close on all three
  runtimes. (native-v0-end-to-end, cuda-baseline-formal, a100 N5)
- **F2 [P] Protocol cost is the portability variable that hardware cannot
  fix**: A100 makes CUDA 8.3× faster but makes v0/v1 *slower* than a laptop
  (per-op ≈2×); only the batched protocol (v2) exploits the big card
  (37% faster than RTX). "Optimization" on consumer, "necessity" on HPC.
  (a100-native-ladder)
- **F3 [P] Browser tax is not wait-count × roundtrip**: V2 loses 1.6s over
  131 waits on RTX (no-wait submits + JS recording carry their own tax);
  M4 shows Chrome≈native-Dawn (+11%) while native-wgpu is 2.7× slower than
  the browser. Revised model: runtime tax = implementation × backend ×
  process model. (native-v1-v2-rtx, m4pro-native-ladder)
- **F4 [M] Three measurement scales agree quantitatively** (RTX V0): 3ms/
  roundtrip micro × 3,671 = 10.6s ≈ per-iteration floors (440 vs 167 ms/iter)
  ≈ end-to-end tax 10.1s/65%. (roundtrip-microbench, delta-protocol-tax,
  native-v0-end-to-end)

## Implementation × platform matrix (§5)

- **F5 [N] No WebGPU implementation dominates.** Two pathological cells,
  one per implementation: wgpu/Metal empty wait = 1.29ms (28× its Windows
  price; dose-response across the ladder); Dawn/Linux-Vulkan per-iteration
  ~105ms per-object churn fee (exonerated on Windows & Metal by rtbench).
  (m4pro-native-ladder, a100-native-ladder N6)
- **F6 [N] The 2^31 single-binding ceiling is an implementation×backend
  artifact**: wgpu clamps at 2GB on D3D12/Vulkan (kills httpd V2; VA merge
  target needs 2.17GB), Dawn grants 4GB−4 everywhere, Chrome inherits its
  platform's Dawn (2GB on Windows, 4GB−4 on Metal). Bigger GPUs fix capacity
  inversion but not 32-bit binding addressing; switching implementation
  does. CUDA is exempt (64-bit pointers). (a100-native-bigdata,
  m4pro-bigdata drift table)
- **F7 [P] Unit-price matrix (7 primitives × 2 impls × 3 platforms)** —
  readback: 0.13–2.3ms (17×) across cells; HPC readback tax is
  implementation-dependent. The instrument that localized F5.
  (a100-summary, m4pro-summary rtbench tables)
- **F8 [N] Watchdog behavior is a platform axis**: Windows TDR fast-and-loud
  (~2s, DXGI error); Metal silent-and-sticky (600s wedge, zero errors,
  eventual system deadlock); Intel iGPU killed V1's batching. (m4pro-bigdata,
  freeze-notes, httpd-rtx3060-devicelost)
- **F9 [N] WebGPU's HPC perimeter = GPUs with Vulkan drivers**: NVIDIA
  datacenter ships it (A100 works); Intel PVC (Aurora) and AMD CDNA do not —
  complementary to SYCL's coverage. (analysis note; verify-by-vulkaninfo
  footnote optional)

## Kernel axis + code (§4/§6)

- **F10 [P] Kernel knobs are switchable and compose**: bs −16.7%/−9%,
  sortbits −5/−22%, fused −3/−10% (M4/RTX); interaction with capacity:
  enabler on 6GB (rescues V2 from inversion via −1.43GB), accelerator on
  40GB/UMA. (linux-v1-kernel-variants, v2-knobs-uninversion, a100 E2, m4 E2)
- **F11 [N] CRK-HACC's register×subgroup tuning is inexpressible in WGSL**;
  wg-size sweep flat ±2–4% on all three platforms; RTX's bs@64 −15% anomaly
  does not travel (drift point). Cross-session state (4%) > every knob
  effect. (wg-sweep-rtx, a100 E3, m4 E3)
- **F12 [P] 72% of WGSL is byte-identical across all four implementations**
  (V0/V1/V2/C++); host layers diverge 0.28 mean; the C++ re-host is 1,138
  lines. The portable layer is the kernels. (sloc-divergence)
- **F13 [M] Tint↔Naga dialect divergences (5 recorded)**: enable subgroups
  rejected by Naga; select(0,…) abstract-int; no subgroup-size query in the
  v24 C API; wgpuDevicePoll vs OnSubmittedWorkDone; subgroup feature enum
  split. One WGSL tree survives all of them with a 2-line loader shim.
  (native-v0-end-to-end)

## Memory & capacity (§5)

- **F14 [P] "Same code, add capacity, it runs"**: httpd/postgresql banned on
  6GB, run untouched on 40GB (native) and 24GB UMA (browser V1-all 11.35s
  formal). (a100-native-v0, m4pro-bigdata)
- **F15 [N] Exact-allocation vs capacity-policy trade**: V0 squeaks under
  ceilings V2 cannot (httpd: V0 runs everywhere, V2 needs Dawn's 4GB or
  dies); the calibration-table requirement is V2's price for zero readbacks.
  (a100-native-bigdata, v2-batched-readback)
- **F16 [N] Engine bugs surfaced only at scale**: setop scratch B-side
  missing fullMax (fixed native, recorded browser); wgpu requiredLimits
  sentinel trap (256MB default); Dawn OOM silent cascade → fail-fast rule.
  (a100-native-bigdata, main commits)

## Safety & honesty items (Deviations/Threats)

- CUDA-on-RTX measured under WSL2 (caveat stated; A100 column is clean).
- M4 postgresql browser cells + native bigdata: terminated after a system
  deadlock (operator safety decision) — unmeasured, not unmeasurable.
- v2+fused+hash heisenbug quarantined by config guard (freeze-notes; root
  cause open).
- iGPU column: two negative findings only (TDR kill; garbage-count cascade,
  suspected floating subgroup width) — footnote, not a platform.
- Browser A100 data: recorded findings, not platform cells (deployment
  mismatch; 30ms decision points, champion 35% slower than a laptop).
