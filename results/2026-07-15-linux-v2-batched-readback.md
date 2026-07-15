# Run record: linux, V2 (batched readback + double buffering) — second rung

Hardware: RTX 3060 Laptop 6 GB, Chrome 150, puppeteer headed +
`--force_high_performance_gpu`. Dataset: linux, pool=26 M rows (`?pool=`).
Correctness: all three relations exactly match Souffle for every V2
configuration that completed (VF 5,509,641 / VA 30,938,106 / MA 13,777,625).

## What V2 changes vs V1

- Join result total never read back: materialisation into a preallocated
  pool (total_from_scan clamps + flags, join_result_cap guards writes).
- Newt counts fully GPU-resident (persistent per-relation size buffers);
  newt merge = indirect lex sort (shared SortBuffers) → dedup (second pool)
  → fresh = dedup − newt (into the join pool, whose raw content is dead) →
  guarded disjoint merge into per-relation newt PING-PONG buffers. The
  union is decomposed so the capacity guard tests the TRUE newt size.
- ACopy fully recorded (projection dispatched indirectly off the source
  newt count).
- Merge phase into persistent delta buffers + full ping-pong pairs; ONE
  counters readback per iteration (delta/full/newt counts + overflow flags)
  drives termination, host mirrors, and the capacity policy.
- Host syncs per analysis iteration: 4 = three tmp-consumer outer counts
  (TDR slicing needs host sizes) + one counters readback.
- V2-only optimisation: the per-iteration DELTA index rebuild is skipped —
  in CSPA no join ever probes a delta (documented deviation; V0/V1 keep it
  faithfully).
- Exact allocation is replaced by a CALIBRATED capacity policy (app.ts):
  per-relation newt caps from a prior instrumented run (VA 11.56 M, MA
  6.70 M, VF 5.28 M max per-iteration newts ×~1.1), pool 26 M (max join
  total ∈ (21 M, 26 M]), enforced by GPU guards; overflow aborts at the
  sync point. gdlog cudaMallocs exact sizes after the synchronisation V2
  removes — this memory-for-sync trade is THE V2 story.

## Headline numbers (same conditions as the V0/V1 pair)

| metric | V0 | V1 | V2 |
|---|---|---|---|
| end-to-end | 16.74 s | 7.40 s | 31.4 s |
| analysis scc | 15.06 s | 6.09 s | 29.8 s |
| init scc | 346 ms | 253 ms | 339 ms |
| host waits | 3440 | 555 | **128** |
| readbacks | 1157 | 541 | **118** |
| submits | 3440 | 1968 | 1858 |
| GPU kernel time | ~2.7 s | ~2.9 s | ~3.3 s |
| peak tracked GPU mem | 1.99 GB | 3.96 GB | 5.86 GB |

## The finding: memory-capacity portability inverts the ladder

V2 achieves the protocol goal decisively (128 waits ≈ 4/iteration vs
V0's 3440) and its GPU kernel time stays at parity (3.3 s — the extra
set-difference per newt merge and the convergence-tail merges cost ~0.4 s).
But the capacity-reservation memory model needs a ~6.3 GB ACTIVE working
set for linux (5.86 GB tracked + ~0.4 GB untracked sort buffers): pools
0.55 GB, shared set-op scratch 0.85 GB, newt ping-pong 0.6 GB, deltas
0.3 GB, full ping-pong ~1.4 GB, capacity-sized index maps ~0.6 GB, inputs
0.25 GB. On a 6 GB card WDDM residency churn at each of the 1858 submits
dominates: wall 31.4 s against 3.3 s of kernels, concentrated at the 4
per-iteration sync drains (lie:merge-wall 13.7 s; the tmp-count readbacks
absorb the rest).

**Control experiment**: V1 + 2 GB of COLD ballast VRAM (total > 6 GB) runs
unchanged (analysis 6.25 s vs 6.09 s) — WDDM pages idle allocations out
harmlessly. It is V2's HOT working set exceeding VRAM that pays, not
overcommit per se. Corollary: on a ≥8 GB GPU V2's working set fits and the
128-wait protocol should beat V1 (each V1 wait costs 5-8 ms → ~3 s of
V1's 6.1 s is protocol; V2 removes ~80% of it). Cross-GPU verification is
future work (this machine's iGPU shares system RAM but V2's batched
command buffers exceed its ~2 s TDR budget — see the V1 record).

## Capacity-policy iterations (all documented for §4/§5)

1. Union guard v1 tested `a+b <= cap` — fired constantly (union output is
   far below a+b when overlap is high). Fix: decompose union into
   difference + disjoint merge so the guard tests the true size.
2. A 4×last-delta "tight full target" heuristic burst immediately: CSPA
   deltas are NOT smooth across iterations (init iter 2 delta = 5.06 M
   after iter-1 delta 0 via the copy-propagation chain). Only the sound
   |delta| <= newtCap bound survived.
3. Naive per-call capacity allocation piled pool-sized transients into the
   CPU-ahead recording window (13.1 GB peak, 212 s) — the double-buffer /
   shared-scratch/pool design plus eager post-submit destroys brought it
   to 5.86 GB.
4. WGSL/WebGPU notes: buffers may be destroy()ed as soon as their last use
   is SUBMITTED (implementation holds them until execution) — this is what
   makes eager cleanup possible without waits.

## Per-stage GPU (ms)

join:sort 992 | lie:index-full 716 | lie:merge-full 590 | load:sort 256 |
lie:set-diff 219 | join:reduce-scan 160 | join:merge 135 | join:compute-size 48 |
join:fetch-result 40 | join:build-index 37 | join:unique 22 | copy:project 5.
CPU walls: lie:merge-wall 13.7 s (sync drains), join:op-wall 0.05 s (!) —
the ops themselves are pure recording, exactly as designed.
