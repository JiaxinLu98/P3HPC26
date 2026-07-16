# D3 (refocused): protocol tax vs shrinking delta — per-iteration figure

**Date:** 2026-07-15 · **Figure:** `figs/2026-07-15-delta-protocol-tax.{png,pdf}`
**Tool:** `tools/plot_delta_tax.py` · **Data:** `figs/2026-07-15-iterlog-{browser,native}-v0-linux.txt`
(browser: `HEADED=1 LIE_DEBUG=1 node tools/smoke_test.js linux 300 v0`, console-timestamped;
native: `CSPA_ITER_LOG=1 cspa_native linux …`. Same engine V0, same WGSL, same protocol;
single runs — the figure shows shape, the formal medians live in the bench docs.)

## What the figure shows (linux, analysis SCC, 28 iterations)

Grey area (right axis, log): new tuples derived per iteration — falls **six
orders of magnitude**, from ~1.1×10⁷ (iter 1) to ~50 (iter 27). Lines (left
axis, log): wall time per iteration, Chrome V0 vs native V0.

Both wall curves *decouple from the work curve* around iteration ~13: the
work keeps shrinking exponentially, the wall time flattens onto a fixed
per-iteration floor:

| | floor (median of 8 iters with <1000 new tuples) |
|---|---|
| Chrome V0 | ≈ 440 ms/iteration |
| native V0 | ≈ 167 ms/iteration |
| ratio | **2.64× — the per-iteration browser tax, directly visible** |

Aggregate tail cost: iterations ≥14 derive **0.11% of all tuples** but consume
**38% of browser wall (5.4 s of 14.3 s)** and 41% of native wall (2.2 s of
5.4 s).

## Why this is a P3 figure (not workload characterization)

1. **The V0 floor is structural, not incidental**: each fixpoint iteration
   pays a fixed number of submit/wait/readback round trips (~130 waits/iter)
   regardless of delta size. As the semi-naive delta shrinks, that fixed cost
   becomes the whole iteration. This is the §4 visual argument for why the
   protocol axis (V1 indirect dispatch, V2 batched readback) has 5× of
   headroom — and why the cost is a property of the *portability layer's
   host-device protocol*, not of our kernels.
2. **The browser-vs-native gap per iteration** (440 vs 167 ms on identical
   engine+kernels) localizes the browser tax at iteration granularity,
   complementing the end-to-end 10.1 s (65%) and the 3 ms-per-roundtrip
   microbench: three scales, one consistent story.
3. The native floor (167 ms) is itself not GPU work (tail deltas are tens of
   rows): it is per-op fixed cost — API round trips plus size-independent
   kernel structure (e.g. the radix sort's fixed 3840-workgroup pass layout).
   That is the remaining headroom V1/V2 exploit natively on A100 (B1).
4. Capacity-policy footnote (§5): the delta series is non-monotonic (bumps
   around iters 16–17 and 21–22 in the raw logs) — why V2's
   "4×last-delta" heuristic blew up during growth and the calibrated
   capacity table was needed.

## Reproduce

```
HEADED=1 LIE_DEBUG=1 node tools/smoke_test.js linux 300 v0 > browser.log
CSPA_ITER_LOG=1 ./cspa_native.exe linux <data> > native.log
python tools/plot_delta_tax.py browser.log native.log out
```
