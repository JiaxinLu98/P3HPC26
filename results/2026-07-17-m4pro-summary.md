# M4 Pro platform summary — all formal results (paper Table source)

**Compiled:** 2026-07-17 · **Device:** Apple M4 Pro (Mac16,8), 24GB unified
memory, macOS 26.5.1, Chrome 150 (WebGPU→Metal), AC power throughout.
**Protocol:** 2+5, medians, count gates vs Souffle all PASS (browser 8×7,
native 42/42). Sources: `2026-07-17-m4pro-*.md` (m4-run branch, merged).

## Browser column (Chrome / Dawn / Metal — the consumer deployment)

| config | analysis (ms) | vs V0 |
|---|---|---|
| V0 faithful | 4,234 | 1.00× |
| V1 | 3,115 | 1.36× |
| V1+sortbits | 2,966 | 1.43× |
| V1+bs | 2,595 | 1.63× |
| V1+fused | 3,018 | 1.40× |
| V1 all knobs | 2,418 | 1.75× |
| **pure V2** | **2,508** | **1.69× — NO inversion** |
| **V2+knobs champion** | **1,534** | **2.76×** |

**Pre-registered verdict: UMA removes the V2 inversion** (RTX: 53,757ms /
±2.6× spread; M4: 2,508ms / ±0.6%). Third platform closes the capacity
attribution: 6GB WDDM inverts, 40GB dGPU and 24GB UMA do not.

## Native column (linux, analysis medians)

| variant | wgpu → Metal | Dawn → Metal |
|---|---|---|
| v0 | 12,122 | **3,946** |
| v1 | 4,190 | **2,991** |
| v2 (protocol-only, hash/unfused) | 2,053 | **1,565** |

## Key verdicts

1. **"Browser tax" was largely an implementation/backend tax.** Chrome
   (Dawn/Metal) vs native Dawn/Metal on V0: 4,510 vs 4,046ms e2e — the
   browser process model costs **+11%** when the implementation matches.
   Meanwhile native *wgpu* is 2.7× slower than the browser. The RTX 65%
   "browser tax" confounded Chrome-vs-native with Dawn/D3D12-vs-wgpu/Vulkan.
   Revised model: runtime tax = implementation × backend × process model.
2. **wgpu/Metal wait path is pathological**: empty submit+wait = 1.29ms
   (28× its own Windows price, 70× Dawn on the same chip). Dose-response
   across the ladder: explains ~6.1s of the 8.2s wgpu-vs-Dawn v0 gap,
   0.71s of the v1 gap, 0.17s of the v2 gap. Second pathological cell in
   the implementation×platform matrix (first: Dawn/Linux-Vulkan churn).
3. **Binding-limits drift table, Metal row: 4GB−4 everywhere** (wgpu, Dawn,
   Chrome). The 2^31 clamp is a wgpu D3D12/Vulkan-backend artifact; Chrome
   on Metal grants the full 4GB−4 in the browser. Ceiling belongs to the
   implementation's platform backend — not to browser-vs-native.
4. **httpd in the browser: V1-all-knobs 11,352ms formal PASS** — first
   browser big-dataset number in the study ("24GB UMA runs what 6GB VRAM
   cannot"). httpd V2 died at the TS engine's scratch-policy bug (same
   B-side fullMax omission fixed natively on A100; frozen code, recorded);
   NOT at the predicted 2GB wall — that wall doesn't exist on Chrome/Metal.
5. **Watchdog axis**: Windows TDR kills fast-and-loud (~2s, explicit error);
   Metal let httpd V0's giant dispatch sequence wedge Chrome's GPU process
   silently-and-indefinitely (600s, zero errors), ending in a full system
   deadlock after subsequent load. Big-dataset browser V0 permanently
   excluded on this platform; postgresql browser cells + native bigdata
   terminated by operator (safety envelope, not memory, was binding).

## Protocol-primitive unit prices (rtbench, median ms)

| primitive | wgpu/Metal | Dawn/Metal |
|---|---|---|
| submit-nowait amortised | 0.0056 | 0.0038 |
| submit+wait (empty) | **1.286** | 0.018 |
| readback 4B | 1.376 | 0.134 |
| 256MB alloc+init | 7.43 | 7.13 |
| 4KB create+release | 0.0015 | 0.0016 |
| bindgroup create | 0.0007 | 0.0003 |

UMA answers: readback is cheaper (0.134 vs 0.214 PCIe) but not free —
synchronization, not the bus, dominates the round trip. Churn on Metal is
µs-level for both backends (exonerates Dawn-the-implementation; the A100
churn anomaly is Linux/Vulkan-side).

## Cross-session note (methodology)

Same config re-measured in a fresh browser session drifted ~4% — larger
than any within-session spread (≤1.5%) and larger than every wg-knob
effect. Session state is a bigger variable than tuning knobs at this scale.
