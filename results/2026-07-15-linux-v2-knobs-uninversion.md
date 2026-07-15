# Run record: V2 × kernel knobs — the ladder un-inverts on 6 GB

Hardware: RTX 3060 Laptop 6 GB, Chrome 150, headed +
`--force_high_performance_gpu`. Dataset linux, pool 26 M. Correctness:
exact Souffle match in every configuration below; toy regression PASS for
all variants after every change.

## The finding

Composing the kernel-axis knobs into the V2 engine plus removing an
alloc-churn pathology turns V2 from the ladder's WORST rung (53.8 s median)
into its best — 2.4–2.6× faster than native CUDA gdlog on the same GPU:

| config | analysis (single runs) | peak tracked | state |
|---|---|---|---|
| V2 plain (matrix, before fixes) | 53.8 s median, 34–90 s spread | 5.86 GB | memory-inverted |
| V2 plain + churn fix | 32.6 s | 6.21 GB | still over VRAM |
| **V2 + join=bs + fused=1 + sortbits=24** | **2.79 s** (8.1 s before churn fix) | **4.78 GB** | fits → protocol advantage materialises |
| (reference: V1 all four knobs) | 5.63 s median | 3.03 GB | |
| (reference: CUDA gdlog, same GPU, WSL2) | 6.8–7.4 s | — | |

**Formal 2+5 protocol result (winning config)**: analysis median
**2 996 ms** (2 860–3 061, ±3.4% — the tight spread itself confirms the
in-memory regime; plain V2's spread was 34–90 s), e2e median 3 732 ms,
cold start 4 523 ms, counts gate passed. Archive:
`results/bench/2026-07-15-linux-pool-27262976-join-bs-fused-1-sortbits-auto-v2.json`.

Final ladder (all 2+5 medians, same machine): V0 14.68 s → V1 6.38 s →
V1+knobs 5.63 s → V2 plain 53.8 s (inverted) → **V2+knobs 3.00 s** =
**4.9× over V0, 2.3–2.4× over native CUDA gdlog**.

## Two-factor attribution

1. **Kernel-axis memory diet is the enabler**: join=bs removes ALL index
   maps and fused=1 removes the dedup pool (now lazily allocated) —
   together −1.43 GB. Plain V2 (6.21 GB) stays WDDM-churned no matter what;
   at 4.78 GB the working set fits and the 125-wait protocol finally shows.
   NEITHER AXIS ALONE SUFFICES on this GPU: V1+knobs can't shed its 552
   waits; V2 without knobs can't fit its working set. The interaction is
   the point (CRK-HACC's "no single variant wins" — here the two axes are
   mutually enabling rather than independent).
2. **Alloc-churn pathology (found via unattributed-wall instrumentation)**:
   per-iteration reallocation of the full merge targets (and a
   per-iteration active-slot shrink pass, a leftover from the 13 GB-era
   memory hunt) generated hundreds of MB of buffer creation per iteration.
   Dawn zero-initialises new buffers as GPU work OUTSIDE any timestamped
   pass, so ~5 s of wall hid inside the sync-point drains
   (join:tmpread-wall 6.8 s → 1.8 s after the fix). Fixes: ×1.3 growth
   headroom on merge targets (realloc every few iterations), shrink pass
   deleted. §4/§7 material: *untimestamped GPU work (zero-fill, clears,
   copies) is invisible to timestamp-query profiling — bracket the sync
   points with wall clocks or the cost lands on the wrong stage.*

## Protocol/method notes

- New wall brackets kept in the engine: `lie:ensure-wall`,
  `join:tmpread-wall` (the V2 mid-iteration drains).
- V2 knob wiring: join_count_bs (shared), new join_result_cap_bs.wgsl
  (pool-guarded + binary search), index builds skipped everywhere under bs,
  fused dedup+subtract-newt inside mergePoolIntoNewt (dedupPool untouched
  → lazy alloc saves 208 MB), sortbits passes through the shared sorter.
- soa remains v1-only (V2's pooled chain would need split pools — future).
