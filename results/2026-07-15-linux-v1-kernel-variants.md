# Run record: linux, kernel-axis variants on V1 — single-run ablations

Hardware: RTX 3060 Laptop, Chrome 150, puppeteer headed +
`--force_high_performance_gpu`. All configs: correctness exactly matches
Souffle (VF 5,509,641 / VA 30,938,106 / MA 13,777,625). Single runs (±~2%);
formal 2+5 bench matrix via tools/bench.js still to be run.

Following the CRK-HACC methodology: each optimization is a SWITCH (URL
knob), not a commit — the matrix {protocol variant} × {kernel knobs} stays
runnable; ablations below toggle one knob at a time on the V1 engine
(the fastest protocol variant on this 6 GB adapter).

## Knobs

| knob | values | what it does |
|---|---|---|
| `sortbits` | 32 (default) / 24 / 16 / auto | radix key width; auto scans the dataset max id (linux: 11,254,433 → 24-bit, 3 passes per column instead of 4). CRK-HACC analogue: `-fsycl-id-queries-fit-in-int`. |
| `join` | hash (default) / bs | bs = binary-search the lex-sorted inner (contiguous key runs) instead of probing gdlog's open-addressing map; ALL index builds skipped (nothing probes them). |
| `fused` | 0 (default) / 1 | merge-phase newt − full via the fused dedup+set-difference kernel: one walk over newt with a lex binary search of full per tuple, O(n·log m) vs merge-path O(n+m). |
| `soa` | 0 (default) / 1, requires join=bs | split-tuple (SoA) join merge chain: materialise SPLIT directly into the sorter's buffers, sort in place (no split/pack), fused dedup+subtract-newt, disjoint merge; pack once at the newt boundary. Containers stay packed (gdlog layout) at op boundaries. |

## Ablations (analysis SCC wall, V1, linux)

| config | analysis | key stage effect | peak mem |
|---|---|---|---|
| V1 baseline | 6.09 s | — | 3.96 GB |
| + sortbits=24 | 6.00 s | join:sort GPU 931→722 ms (−22%) | 3.96 GB |
| + join=bs | 5.83 s | lie:index-full (536 ms) + join:build-index + lie:rebuild-delta GONE; join:compute-size 46→28 ms (−39%, skew argument holds on CSPA) | **3.03 GB** (−0.93: no maps) |
| + fused=1 | 6.10 s | lie:set-diff GPU 277→250 ms (−10%; expected much larger on httpd where full=2.3e8) | 3.96 GB |
| + soa=1 (with bs) | 5.58 s | split/pack passes removed from the join merge chain (sort stage calls 2280→1936) | 3.03 GB |
| **all four** | **5.46 s** | GPU ≈2.1 s; e2e 6.97 s | **3.03 GB** |

- Wall gains compress because V1 is orchestration-bound (~3.3 s = 552 waits
  × ~6 ms); the kernel-axis wins show at full magnitude in the GPU column —
  exactly why the ablation is reported per-stage (CRK-HACC style), and why
  these knobs matter MORE for V2 (whose sync count is already minimal) on a
  bigger-VRAM adapter, and for httpd-scale inputs.
- All-four analysis (5.46 s) vs CUDA gdlog on the same machine: 6.79–7.35 s
  → ~1.3× faster (WSL2 caveat).
- join=bs is the headline for MEMORY: −0.93 GB (all index maps) — the most
  promising lever for making httpd fit 6 GB, compounding with V2's needs.

## Incident: radix-sort payload padding (found by soa=1)

The sorter's zeroing prepass fills keys[num_keys..padded) with 0xFFFFFFFF
and resets the pass counters — pad content therefore never mattered for
any prior path. But payload buffers were allocated at EXACT length: the
lex sort's SWAPPED bind groups put a payload buffer in the keys role, so
the pad fill went out of bounds (clamped/dropped), zero pads sorted to the
FRONT, and per-call small sort buffers (the soa=1 pattern) silently
corrupted — V0 never uses swapped groups and V2's pool-sized persistent
buffers masked it. Fix: pad payload buffers to the same rounded size
(≤15 KB each). §4 material: a latent primitive bug surfaced only under a
specific optimisation composition; WGSL robust access turned OOB into
silent data corruption instead of an error.

## Scope notes

- Knobs are wired into the V1 engine (V0 stays the faithful baseline;
  V2 composition is future work — bs would also cut V2's map memory).
- soa=1 covers the join merge chain (the hot path). Full end-to-end SoA
  containers (TC-paper style, zero conversions anywhere) would additionally
  desugar the merge phase's split/pack and is left as the next increment.
