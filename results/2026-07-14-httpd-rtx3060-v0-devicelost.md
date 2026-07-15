# Run record: httpd, faithful V0, RTX 3060 Laptop — device lost (memory ceiling)

Date: 2026-07-14T23:12:56.922Z
Adapter: NVIDIA GeForce RTX 3060 Laptop GPU (ampere, device=0x2520), 6 GB VRAM
Browser: Chrome 152.0.0.0, features: subgroups + timestamp-query
Limits: maxStorageBufferBindingSize=2147483644, maxBufferSize=2147483648
Dataset: httpd (assign 362,799; dereference 1,147,612)
Souffle ground truth: VF=1,365,306 VA=234,237,608 MA=88,905,342

## Outcome

init SCC: 3 iterations, 199.6 ms. Analysis SCC: died entering iteration 11
with `DEVICE LOST (reason=unknown): A valid external Instance reference no
longer exists` — device removal under memory pressure.

At death (end of iter 10):
- ValueFlow  = 1,361,383 (99.71% of final 1,365,306 — essentially converged)
- MemoryAlias = 58,616,864 (65.9% of final)
- ValueAlias = 158,799,490 (67.8% of final)
- tracked GPU memory: 4.03 GB live, **7.66 GB peak** (ctx-tracked buffers only;
  sort scratch etc. untracked) — peak exceeds the 6 GB physical VRAM from
  iter 8 onward (WDDM oversubscription spills to system RAM until removal).

## Per-iteration record (analysis SCC)

| iter | ΔVF | F(VF) | ΔMA | F(MA) | ΔVA | F(VA) | mem GB | peak GB |
|---|---|---|---|---|---|---|---|---|
| 1 | 100,988 | 1,004,740 | 0 | 541,096 | 1,946,898 | 1,946,898 | 0.16 | 0.32 |
| 2 | 47,549 | 1,052,289 | 1,201,532 | 1,742,628 | 428,886 | 2,375,784 | 0.22 | 0.32 |
| 3 | 90,588 | 1,142,877 | 340,236 | 2,082,864 | 5,272,928 | 7,648,712 | 0.34 | 0.48 |
| 4 | 104,641 | 1,247,518 | 2,719,334 | 4,802,198 | 5,419,734 | 13,068,446 | 0.57 | 0.84 |
| 5 | 51,551 | 1,299,069 | 4,071,319 | 8,873,517 | 12,979,026 | 26,047,472 | 1.00 | 1.53 |
| 6 | 10,763 | 1,309,832 | 7,558,372 | 16,431,889 | 23,387,534 | 49,435,006 | 1.78 | 2.77 |
| 7 | 16,501 | 1,326,333 | 10,622,969 | 27,054,858 | 46,539,174 | 95,974,180 | 3.06 | 4.99 |
| 8 | 16,223 | 1,342,556 | 18,734,234 | 45,789,092 | 24,896,763 | 120,870,943 | 3.83 | 6.54 |
| 9 | 15,328 | 1,357,884 | 8,650,032 | 54,439,124 | 15,483,704 | 136,354,647 | 3.74 | 6.89 |
| 10 | 3,499 | 1,361,383 | 4,177,740 | 58,616,864 | 22,444,843 | 158,799,490 | 4.03 | 7.66 |

(VF/MA maintain reversed copies with identical counts, omitted.)

## Findings

1. **Memory ceiling, quantified**: the faithful V0 (packed containers +
   split/pack set-op adapters) needs a transient peak roughly 1.9× the live
   data, and httpd's live data alone approaches 4 GB before convergence.
   Consistent with gdlog's own requirement of A100-40 GB-class devices for
   full benchmarks. A 6 GB consumer GPU covers linux end-to-end but not
   httpd/postgresql.
2. **WDDM oversubscription is not a safety net**: peak exceeded physical
   VRAM at iter 8 (6.54 GB) and the run survived two more iterations on
   host-RAM spill before device removal — with progressive slowdown; the
   removal reason is reported as `unknown`, not a graceful OOM error.
3. **Delta dynamics**: VA delta peaks at iter 7 (46.5 M new tuples in one
   iteration), VF converges early (iter ~6) while MA/VA keep expanding —
   the per-relation convergence skew is good material for the workload
   irregularity discussion.
