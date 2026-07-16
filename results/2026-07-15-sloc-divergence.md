# D1: SLOC table + code divergence (CRK-HACC / Code Base Investigator style)

**Date:** 2026-07-15 · **Code:** measure-v1 + native port (commit 4055939)
**Tool:** `tools/sloc_divergence.py` — SLOC = non-blank, non-comment-only lines;
variant file sets by import closure from each engine's entry modules; divergence
is CBI's SLOC-weighted Jaccard distance d(A,B) = 1 − SLOC(A∩B)/SLOC(A∪B).
Raw per-file listing: `2026-07-15-sloc-divergence-raw.md` (regenerate with the tool).

## SLOC per implementation (engine only)

| implementation | WGSL kernels | host | total | files |
|---|---|---|---|---|
| V0 faithful (TS, browser) | 1920 | 3082 | 5002 | 35 |
| V1 indirect dispatch (TS, browser) | 2299 | 3706 | 6005 | 47 |
| V2 batched readback (TS, browser) | 2511 | 3925 | 6436 | 55 |
| native C++ (V0 port, wgpu/Dawn) | 1818 | 1138 | 2956 | 20 |
| shared program+driver (cspa/app/perf/projections) | 0 | 603 | 603 | 5 |
| CUDA gdlog reference (src+include 1995 + cspa.cu driver 332) | — | 2327 | 2327 | — |
| correctness harness (cpu_reference.ts, excluded from divergence) | 0 | 90 | 90 | 1 |

Notes: V1/V2 totals include the kernel-axis knob WGSL (bs join, fused
dedup−setdiff, SoA variants) since the frozen engines load them; V0 includes
the two bs kernels its ctx also compiles. gdlog SLOC counted with the same
blank/comment-only filter over `~/gdlog/{src,include}` + `test/cspa.cu`.

## Pairwise code divergence

| pair | all | WGSL layer | host layer |
|---|---|---|---|
| V0 vs V1 | 0.28 | 0.16 | 0.35 |
| V0 vs V2 | 0.33 | 0.24 | 0.38 |
| V1 vs V2 | 0.22 | 0.08 | 0.29 |
| V0 vs native | 0.70 | **0.05** | 1.00 |
| V1 vs native | 0.75 | 0.21 | 1.00 |
| V2 vs native | 0.76 | 0.28 | 1.00 |

**Code divergence (mean pairwise, protocol variants V0/V1/V2): 0.28**

## Findings (paper-facing)

1. **The portable layer is the kernels.** 1818 / 2511 WGSL SLOC (**72%**) are
   shared by all four implementations as **byte-identical files** — including
   across the TS→C++ runtime boundary (V0↔native kernel divergence 0.05, the
   residue being two knob kernels the native port doesn't load). Divergence
   lives almost entirely in host orchestration (0.29–0.38 between protocol
   variants; 1.00 across the language boundary by construction).
2. **The protocol axis is cheap in code.** V0→V1 costs +1003 SLOC (+20%),
   V1→V2 +431 (+7%); mean divergence 0.28 across the ladder that spans a
   5.3× performance range — the CRK-HACC-style "performance portability
   without code explosion" argument, but along the *protocol* axis instead
   of the platform axis.
3. **The native port is small.** 1138 SLOC of C++ host code re-hosts the
   entire V0 engine (vs 3082 TS host SLOC — the browser side carries knob
   plumbing, perf brackets, and UI glue); it is 2956 total vs gdlog's 2327
   CUDA — same order of magnitude as the reference implementation.
4. Divergence between browser variants is concentrated where the protocol
   changes live: setops/ra/lie re-implementations. The V1↔V2 pair is the
   closest (0.22) because V2 composes V1's ctx/relation/setops layers.

## Reproduce

```
PYTHONIOENCODING=utf-8 python tools/sloc_divergence.py > results/2026-07-15-sloc-divergence-raw.md
```
