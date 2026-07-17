# Native ladder + protocol unit prices: Apple M4 Pro / Metal (wgpu-native vs Dawn)

Environment: Apple M4 Pro (Mac16,8), 24 GB UMA, macOS 26.5.1 (25F80), AC
power. Builds: `WebGPU-distribution` — wgpu-native v24.0.0.2 (prebuilt
aarch64) and Dawn chromium/7187 (prebuilt aarch64), both → Metal
(`backendType: 5`, adapter `Apple M4 Pro`). Kernels: the browser's WGSL
tree verbatim (frozen `measure-v1`). Protocol: 2 discarded warmups + 5
measured per group, 60 s cooldown between every invocation,
`CSPA_ITER_LOG=1` per-run logs archived
(`results/bench/2026-07-17-native-linux-*.log`,
`2026-07-17-native-rtbench-{wgpu,dawn}.log`).

Gates: toy 6/6 (both backends × v0/v1/v2) CORRECTNESS: PASS; linux 42/42
invocations PASS with exact Souffle counts.

## E6. linux ladder — 6 groups, analysis-SCC median (min–max)

| variant | wgpu → Metal | Dawn → Metal |
|---|---|---|
| v0 | 12 122 ms (11 986–12 286) | **3 946 ms** (3 877–4 231) |
| v1 | 4 190 ms (4 152–4 265) | **2 991 ms** (2 916–3 281) |
| v2 | 2 053 ms (2 052–2 063) | **1 565 ms** (1 488–1 646) |

(e2e medians: wgpu 12 343 / 4 353 / 2 223; Dawn 4 046 / 3 080 / 1 684.
Native has no kernel-knob plumbing — these are pure-protocol variants,
hash join, unfused.)

Three-platform native-wgpu line (analysis median, same WGSL):

| | RTX 3060 | A100 | M4 Pro |
|---|---|---|---|
| wgpu v0 | 5 264 | 6 115 | **12 122** |
| wgpu v1 | 3 862 | 4 401 | 4 190 |
| wgpu v2 | 1 360 | 991 | 2 053 |
| Dawn v2 | — | 3 601 | **1 565** |

## Headline 1: the "browser tax" inverts — it was a *library* tax

On RTX the browser cost 65–66% over native (Chrome e2e 15 550 vs native
5 423/5 207). On M4 Pro, for the chattiest protocol (V0):

- Chrome browser: 4 510 ms e2e / 4 234 analysis
- native Dawn: 4 046 ms e2e → browser tax ≈ **+11%** (Chrome's WebGPU *is*
  Dawn on Metal — near-zero tax once the implementation matches)
- native wgpu: 12 343 ms e2e → the "native" build is **2.7× slower than
  the browser**.

Deployment form (browser vs native) is not the axis that prices the
protocol — the WebGPU implementation is. The same conclusion the binding
limits forced (below), now in wall-clock form.

## E6b. rtbench — protocol-primitive unit prices, the Metal columns

| primitive | wgpu/Metal | Dawn/Metal | RTX wgpu | RTX Dawn |
|---|---|---|---|---|
| submit-nowait amortised | 0.0056 | 0.0038 | 0.019 | 0.015 |
| **submit+wait (empty)** | **1.286** | **0.018** | 0.045 | 0.033 |
| submit(copy)+wait | 1.328 | 0.134 | — | — |
| readback 4B | 1.376 | 0.134 | 0.643 | 0.214 |
| 256 MB alloc+init | 7.43 | 7.13 | 11.6 | 9.8 |
| 4 KB create+release amort | 0.0015 | 0.0016 | — | — |
| bindgroup create amort | 0.0007 | 0.0003 | — | — |

(ms; RTX/Windows reference from `docs/a100-followup.md` N6.)

**wgpu-native's wait path on Metal is pathological: an empty submit+wait
costs 1.29 ms** — 28× its own Windows price, 70× Dawn on the same chip.
That single unit price explains the ladder:

- linux V0 issues 3 671 waits + 1 157 readbacks per run. Priced out:
  waits 3 671 × (1.286 − 0.018) ≈ 4.66 s, readbacks
  1 157 × (1.376 − 0.134) ≈ 1.44 s → ≈ 6.1 s of the observed 8.2 s
  wgpu-vs-Dawn v0 gap from these two primitives alone.
- V1 (558 waits): 0.71 s of the 1.20 s gap. V2 (131 waits): 0.17 s of the
  0.49 s gap — the ladder's whole point (V0→V2 removes waits) doubles as
  a dose-response curve for the wgpu wait price.

## Headline 2: two pre-registered questions answered

1. **"Is 4 B readback cheap on UMA (no PCIe)?" — cheaper, not free.**
   Dawn/Metal readback = 0.134 ms vs Dawn/Windows-PCIe 0.214 ms: only
   1.6×. The round-trip is dominated by protocol wait latency, not by the
   bus — UMA removes the copy, not the synchronisation.
2. **"Is Dawn's per-object churn expensive on Metal?" (A100 Dawn v2 =
   3 601 ms, 3.6× wgpu, churn suspicion) — NO.** On Metal, 4 KB
   create/release amortises to 0.0016 ms, bindgroup create to 0.0003 ms,
   and Dawn v2 (1 565 ms) *beats* wgpu v2 (2 053 ms). The A100 anomaly is
   Linux/Vulkan-side, not intrinsic to Dawn — third-platform evidence for
   that attribution.

## Binding-limits drift table — Metal row (E6c's question, answered at linux scale)

| platform | native wgpu | native Dawn | Chrome |
|---|---|---|---|
| RTX 3060 / Windows | 2 GB (2^31) | 4 GB−4 | 2 GB |
| A100 / Linux | 2 GB (2^31) | 4 GB−4 | — |
| **M4 Pro / Metal** | **4 GB−4** | **4 GB−4** | **4 GB−4** |

`maxBufferSize = maxStorageBufferBindingSize = 4 294 967 292` in all three
M4 deployments (`device limits:` prints archived in every log). The wgpu
2^31 clamp — the wall that made A100 httpd V2 need Dawn as an escape
hatch — is a D3D12/Vulkan-backend artifact, absent on Metal. "The ceiling
belongs to the implementation *and its platform backend*", now with a
row where every deployment agrees at 4 GB−4.

## Watchdog note (E5, native leg)

Zero device-lost / watchdog events across all 42 linux invocations and
both rtbench runs on either backend — consistent with the browser linux
matrix. (Metal's tolerance cuts both ways: nothing legitimate was killed,
and — per the big-dataset doc — nothing pathological was killed either.)

## Deviations

- Native big-dataset leg (E6c httpd/postgresql) terminated by operator
  decision after the browser-side system deadlock (see
  `2026-07-17-m4pro-bigdata.md`); the binding-ceiling question it carried
  was answered from `device limits:` prints without loading big data.
- gdlog CUDA baseline: not applicable on Apple silicon (platform fact per
  the brief) — no same-device CUDA anchor in this column.
- Souffle CPU anchor: skipped (optional per brief).
