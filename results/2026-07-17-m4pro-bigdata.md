# Big datasets on M4 Pro 24 GB UMA: browser feasibility, ceilings, and a system deadlock

Environment: Apple M4 Pro (Mac16,8), 24 GB unified memory, macOS 26.5.1,
Chrome 150.0.7871.127 (WebGPU→Metal), AC power. Protocol: 2+5, 60 s
cooldown, `LIE_DEBUG=1` throughout (per-iteration mem/peak lines archived).
Capacity config: A100-calibrated `newtCapInit` entries added for
httpd/postgresql (commit `098182a`, config-only).

**Session outcome up front**: httpd V1-all-knobs completed formally in the
browser (a first across all three platforms); httpd V2 died at an
app-level scratch-capacity throw (NOT the predicted 2 GB binding wall —
that wall does not exist on Chrome/macOS); httpd V0 wedged Chrome's GPU
process and, together with the follow-on load, ended in a **full system
deadlock requiring a machine restart**. Per operator decision after the
restart, all remaining big-dataset experiments (browser postgresql cells,
native E6c) were **terminated** — the postgresql column and the native
big-dataset ladder are recorded as unmeasured. On a 24 GB daily-driver
laptop, the safety envelope, not memory capacity, was the binding
constraint.

## 1. httpd V1-all-knobs (browser): PASS — the "UMA runs what 6 GB VRAM cannot" datapoint

`v1&join=bs&fused=1&sortbits=auto`, 2+5, all 7 runs to fixpoint with
identical counts, exact Souffle match:
VF 1 365 306 / VA 234 237 608 / MA 88 905 342.

| metric | value |
|---|---|
| analysis median | **11 351.9 ms** (11 229.5–11 435.7) |
| e2e median | 11 412.5 ms |
| cold start | 13 745.7 ms |
| spread | ±0.9% |

On the RTX 3060 (6 GB/WDDM) httpd is a hard-banned dataset (~8 GB working
set; one attempt hard-crashed the machine). On M4 Pro the same browser
code completes it in ~11.4 s with ±0.9% spread. System-side observation
during the config: macOS grew swap by ~3 GB during the first warmup, then
held steady (free memory 66–80% between runs) — the UMA pool absorbed the
working set with no instability *for this protocol variant* (V1 = many
small indirect-dispatch command buffers).

## 2. httpd V2+knobs (browser): infeasible — but NOT at the predicted wall

Pre-registered expectation: V2's VA merge target (full 234.2 M + newt cap
51.2 M rows in one buffer) would FATAL against the browser's 2 GB
`maxStorageBufferBindingSize` clamp — "the browser is locked inside its
own implementation's ceiling" (the A100 wgpu-native 2^31 wall, with Dawn
as the native escape hatch).

**Reality on Chrome/macOS: the 2 GB clamp does not exist.**

| deployment | granted maxStorageBufferBindingSize / maxBufferSize |
|---|---|
| Chrome/Windows (RTX 3060) | 2 GB (2^31) |
| Chrome/macOS/Metal (M4 Pro) | **4 294 967 292 (4 GB−4) — both** |
| native wgpu (RTX/A100) | 2 GB clamp (2^31) |
| native Dawn (RTX/A100) | 4 GB−4 |

Chrome on Metal grants the Dawn-native limit in the browser. The final VA
merge target ((234.2 M + 51.2 M) × 1.3 headroom ≈ 2.97 GB) would have
*fit* the binding limit. The "deployment form determines the ceiling"
claim needs a sharper statement: **the ceiling belongs to the WebGPU
implementation's platform backend, not to browser-vs-native** — the same
Chrome grants 2 GB on D3D12 and 4 GB−4 on Metal.

What actually killed it — all 7 runs, deterministically, ~4 s in, at
analysis iteration 8 (recording iteration 9), thrown CPU-side and logged
cleanly (`[ERROR]`, archived):

```
Error: set-op scratch too small: need a=58581614/126914491
b=120870943/99090432 out=58581614/188425185 (capacity-policy bug)
```

Mechanism (from `src/v2/lie_v2.ts` scratch policy + `setops_v2.ts` check):
the shared set-op scratch's B-side capacity is
`max(poolRows, newtBufCap)` = max(94 371 840, ~99 M) — it does **not**
include `fullMax`, while the A-side does. At iteration 8 VA's *full*
relation (120 870 943 rows) is consumed as a B operand and exceeds the
99 090 432-row scratch. The message itself says "capacity-policy bug":
this is an app-level sizing-policy defect surfaced only at httpd scale,
not a platform limit. (Engine code is frozen for this study — recorded,
not fixed. The A100 native run completed httpd V2 at these same caps, so
the native scratch policy must differ; left as a cross-platform code-path
note since the native big-dataset leg was terminated.)

Memory trace before the throw (archived): tracked GPU memory grew
4.65 → 11.19 GB (peak 11.56 GB) over 8 iterations — extrapolating VA/MA
full growth to fixpoint suggests a ~16–18 GB peak had it continued,
marginal against the (24 GB − 8 GB) safety line even without the throw.

## 3. httpd V0 (browser): silent GPU-process wedge → the E5 headline

V0 warmup 1: init phase completed normally (3 iterations, 28.5 ms), then
the first analysis iteration — which on httpd V0 is a giant
host-driven dispatch sequence — produced **no further page-log output for
600 s**. Forensics from the live console stream and 30 s memory sampler:

- System memory FLAT the whole time (free 67–69%, swap constant) — **not
  an OOM**;
- no `device.lost`, no `uncapturederror`, no watchdog kill surfaced to
  WebGPU — the page just stopped progressing;
- after the 600 s timeout, the next Puppeteer operation failed with
  `ProtocolError: Network.enable timed out` — Chrome's browser process
  itself had become unresponsive to DevTools protocol: the GPU process
  was wedged on Metal work;
- bench.js crashed; the wedged Chrome (never closed) stayed resident.
- ~25 min later, with the next benchmark's GPU load on top of the wedged
  process, **the whole system deadlocked** (UI freeze, hard restart).
  Attribution between "wedged Chrome + new GPU load" and "postgresql V1
  load alone" cannot be separated post-hoc; the wedge is the only
  observed anomaly preceding the deadlock.

E5 contrast (three-platform watchdog table): Windows TDR kills a long
dispatch in ~2 s with a loud `DXGI_ERROR_DEVICE_HUNG`; Intel iGPU kills
V1's batched command buffers; **Metal on M4 Pro did the opposite — it let
a pathological workload wedge silently and indefinitely**, with no error
at the WebGPU layer and eventual system-level collapse. Fast-and-loud vs
silent-and-sticky is itself a platform axis. (On the linux dataset, all
56 matrix page-loads ran with zero watchdog events — the wedge needs
big-dataset-scale dispatches.)

Browser V0 on big datasets is **permanently excluded** on this platform.

## 4. postgresql (browser) and native big datasets: terminated, unmeasured

postgresql V1-full was mid-flight at the deadlock (no archive); V2 and V0
never ran. After the restart the operator directed a full stop of all
big-dataset experiments (browser and native E6c). Predicted-but-unmeasured
(for the record, not as data): postgresql V2 would hit the same B-side
scratch throw even earlier (bCap ≈ max(44.0 M pool, ~43 M) vs VA full
crossing 44 M within a few iterations); postgresql V0 carries the same
wedge risk as httpd V0. The native binding-ceiling question (E6c: does
native wgpu/Metal clamp at 2^31 while Dawn/Metal grants 4 GB−4, the third
platform for "the ceiling belongs to the implementation") is answerable
from `device limits:` prints of the linux-scale native ladder (E6/E6b)
without ever loading a big dataset — see the native-ladder doc.

## Deviations

- httpd V0/postgresql cells: terminated for machine-safety reasons after a
  system deadlock (operator decision), not for lack of memory. This is
  itself the §5 finding for this platform: on a 24 GB shared-memory
  daily-use laptop, V1's small-command-buffer protocol is the only one of
  the three that is *safe* at httpd scale in the browser — V2 dies at an
  app policy throw, V0 takes down the machine.
- httpd V0 has no bench archive (the runner crashed with the wedged
  browser); its forensics above are from the driver transcript (console
  stream + 30 s memory sampler), not `results/bench/`.
- `device.lost` diagnostic (app.ts line 115) remained commented out —
  planned for the death-form retry that the stop decision cancelled; the
  wedge evidence is therefore CDP-level, not WebGPU-level.
