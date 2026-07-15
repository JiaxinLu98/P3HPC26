# Formal measurement matrix: linux, RTX 3060 Laptop 6 GB (2+5 protocol)

Protocol: 2 discarded warmups + 5 measured runs, median (min–max), 60 s
cooldown, one browser session (warm Dawn caches), headed +
`--force_high_performance_gpu` (adapter verified nvidia/ampere in every
archive). Correctness gate (identical relation counts across all 7 runs,
matching Souffle) PASSED for all 8 configs. Archives:
`results/bench/2026-07-15-linux-*.{json,log}`.

## Analysis-SCC wall time (headline metric)

| config | median | min–max | vs V0 | e2e median |
|---|---|---|---|---|
| **V0** faithful | 14 676 ms | 14 061–16 949 | 1.00× | 15 550 ms |
| **V1** indirect dispatch | 6 383 ms | 6 305–6 920 | 2.30× | 7 144 ms |
| V1 + sortbits=24 | 6 164 ms | 6 094–6 345 | 2.38× | 6 870 ms |
| V1 + join=bs | 5 843 ms | 5 693–5 943 | 2.51× | 6 465 ms |
| V1 + fused=1 | 6 388 ms | 6 155–6 643 | 2.30× | 7 175 ms |
| V1 + bs + soa=1 | 5 866 ms | 5 723–6 175 | 2.50× | 6 624 ms |
| **V1 all four knobs** | **5 634 ms** | 5 357–5 749 | **2.61×** | 6 224 ms |
| **V2** batched readback (pool 26M) | 53 757 ms | **34 096–89 734** | 0.27× | 54 616 ms |

Reference points (same machine): CUDA gdlog 6 790–7 350 ms (WSL2 caveat,
single runs) → V1 all-on ≈ **1.2–1.3× faster than native CUDA gdlog**.
Souffle 8-thread: 21.0 s.

## Readings

1. **Protocol axis dominates**: V0→V1 = 2.30× from host-protocol changes
   alone (kernels identical). Kernel axis adds 2.30→2.61× on top.
2. **Kernel-knob ablations (formal)**: bs −8.5% (largest single; also
   −0.93 GB memory), sortbits −3.4%, fused ±0 (linux; expected to matter on
   httpd's 2.3e8-row full), soa ±0 beyond bs under this protocol (its GPU
   saving sits inside the orchestration shadow). Knob effects are
   sub-additive in wall time because V1 remains orchestration-bound
   (~3.3 s = 552 waits); per-stage GPU numbers in
   `2026-07-15-linux-v1-kernel-variants.md` show the isolated effects.
3. **V2's memory inversion is worse and NOISIER under repetition**: median
   53.8 s with a 34–90 s spread and a 110 s cold start — back-to-back runs
   under WDDM residency churn have ~2.6× run-to-run variance, vs ≤5%
   spread for every in-memory config. High variance is itself a signature
   of the working-set-exceeds-VRAM regime (report min–max, not just
   medians). Earlier single runs (31.4 s) sat near this distribution's min.
4. Cold starts (warmup run 1) add ~0.4–0.8 s over steady state for
   in-memory configs — the WebGPU pipeline-compilation cost with no CUDA
   analogue.

## Still open on this machine (see experiment-plan.md)

V2×bs composition (map-memory cut may bring V2 under 6 GB), httpd with
v1+bs+fused, then freeze (git tag) before A100 / M4 Pro runs.
