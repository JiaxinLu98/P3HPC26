# Native Dawn round-trip microbench — the browser-tax decomposition (B4)

Runtime: dawn-node (npm `webgpu@0.4.0`, latest as of 2026-03), backend
D3D12, same RTX 3060 + driver as all browser numbers. Same four tests as
`public/roundtrip.html` (tools/native_roundtrip.mjs, 300 iters after 50
warmup). Same implementation (Dawn), same shader compiler (Tint), same
backend, same GPU — the ONLY variable vs Chrome is the browser process
architecture.

## Results (p50, ms)

| operation | Chrome (browser) | dawn-node (native) | ratio |
|---|---|---|---|
| A. empty submit + wait | 0.100 | 0.017 | 6× |
| B. 1-wg dispatch + wait | 3.000 | **0.103** | **29×** |
| C. 4-byte readback | 2.970 | **0.093** | **32×** |
| D. submit w/o wait (amortised) | 0.012 | 0.010 | ≈1× |

## The decomposition (§4 headline)

```
3.0 ms per decision point (browser)
├── ~2.9 ms (97%)  browser tax: Chrome process architecture
│                  (renderer↔GPU-process IPC, cross-process scheduling)
└── ~0.1 ms (3%)   WebGPU API-model tax: native sync vs CUDA sync
                   (~0.10 ms vs ~0.015 ms ≈ 5-10×)
```

- Submits were never the problem (D: parity) — only synchronisation.
- Reframing for the paper: V0's 3,440 waits cost ~10 s in the browser but
  would cost ~0.34 s natively — **the protocol pain is ~97% a property of
  the browser deployment form, not of WebGPU itself**. The V1/V2 protocol
  variants are what make the in-browser deployment viable; native
  deployments would tolerate even the faithful port.
- Model-based prediction (to validate on a native end-to-end run):
  V0-native ≈ 2.7 s GPU + 0.34 s ≈ 3.1 s; V1-native ≈ 3.0 s;
  V2+knobs-native ≈ 2.4 s — the protocol ladder nearly COLLAPSES natively.

## Tooling finding

dawn-node (`webgpu@0.4.0`) does NOT expose the `subgroups` feature (tried
allow_unsafe_apis toggles) — the native binding lags the same Dawn that
ships inside Chrome. Our set-ops hard-require subgroups, so the full CSPA
engine cannot run under dawn-node today. Native end-to-end options:
Deno (wgpu — implementation axis mixes in, subgroups support to be
probed; wgpu-native does expose it, cf. the eclat_cpp harness which runs
`enable subgroups;` kernels natively) or building Dawn's node bindings
from tip. Also noteworthy: powerPreference WORKS in native Dawn (picked
the RTX directly) while Chrome on Windows ignores it — same API, different
behaviour by embedding, a small portability datum.

## Follow-up template found in eclat_cpp

`webgpu_library/eclat_cpp` (wgpu-native v24, eliemichel distribution,
backend switchable to Dawn via one CMake var) demonstrates the
WIDTH-AGNOSTIC subgroup pattern (`@builtin(subgroup_size)` read at
runtime, `subgroups_per_wg = WORKGROUP_SIZE / sg_size`) — the fix template
for our compile-time SUBGROUPS_PER_WG specialisation (prime suspect in the
Intel garbage-count failure; measure-v2 candidate #1).
