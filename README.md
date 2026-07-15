# CSPA on WebGPU — faithful port of gdlog `test/cspa.cu` + optimisation variants

A WebGPU implementation of context-sensitive pointer analysis (CSPA), ported
from the CUDA Datalog engine [gdlog](https://github.com/harp-lab/gdlog), as a
P3 (performance / portability / productivity) study. Three variants share the
CSPA program definition (cspa.ts) and all GPU primitives; they differ ONLY in
the host-device protocol (the `Engine` classes):

| variant | protocol | linux analysis, 2+5 median (RTX 3060 6GB) | waits | peak mem |
|---|---|---|---|---|
| **V0** `src/{ra,lie}.ts` | faithful: host ceil-div dispatch, submit+wait+readback at every stage (gdlog's cudaMalloc/Sync discipline) | 14.68 s | 3440 | 2.0 GB |
| **V1** `src/v1/` | indirect dispatch: intra-op chains recorded into single submits, GPU-resident intermediate sizes, waits only at true decision points | 6.38 s (2.30×); **5.63 s with all four kernel knobs (2.61×)** | 555 | 4.0 GB (3.0 with join=bs) |
| **V2** `src/v2/` | batched readback + double buffering: result pools, persistent ping-pong buffers, GPU-resident newt counts, ONE counters readback per iteration (+3 tmp-count reads); calibrated capacity policy + GPU overflow guards | 53.8 s* plain (min–max 34–90 s); **3.00 s with join=bs+fused+sortbits (fastest overall, 2.19× over native CUDA gdlog's formal median)** | 128 | 5.9 GB plain / 4.8 GB with knobs |

*Plain V2's ACTIVE working set (~6.3 GB) exceeds this GPU's 6 GB VRAM —
WDDM residency churn dominates with 2.6× run-to-run variance (the
signature of the working-set-over-VRAM regime). The kernel knobs' memory
diet (join=bs kills all index maps, fused=1 makes the dedup pool
unnecessary; −1.43 GB) brings the working set to 4.8 GB — in memory, the
128-wait protocol finally shows, and the ladder UN-INVERTS: the two
optimisation axes are mutually enabling, neither suffices alone on 6 GB
(see results/2026-07-15-linux-v2-knobs-uninversion.md, -bench-matrix.md).
All variants match Souffle AND CUDA gdlog ground truth exactly on linux
(3-way table: results/2026-07-15-cuda-baseline-formal.md); every bench run
passes the counts gate. All numbers 2+5 protocol medians, including the
CUDA baseline (median 6.57 s chrono, WSL2 caveat): V1 reaches CUDA parity
(1.03×), V1+knobs 1.17×, V2+knobs 2.19×.

## Run

```
npm install
npm run serve          # webpack dev server on :8080
# open http://localhost:8080/?data=toy|httpd|postgresql|linux&variant=v0|v1|v2
#   optional: &pool=<rows> (V2 join pool), &ballast=<bytes> (memory control exp.)
# kernel-axis knobs (v1 engine; see results/2026-07-15-linux-v1-kernel-variants.md):
#   &sortbits=auto|16|24|32   radix key width (auto scans dataset max id)
#   &join=hash|bs             hash-index probe vs binary-search join (no index maps)
#   &fused=0|1                fused dedup+set-difference for merge-phase newt−full
#   &soa=0|1                  split-tuple (SoA) join merge chain (requires join=bs)
node tools/smoke_test.js toy 120 v1     # headless (requires Chrome + dev server)
HEADED=1 node tools/smoke_test.js linux 300 v2   # windowed → discrete GPU
LIE_DEBUG=1 ...                          # per-iteration Δ/F/N size log
```

## Measurement protocol

All reported numbers follow: **2 discarded warmup runs + 5 measured runs**,
report **median** with min-max range (`tools/bench.js`).

```
HEADED=1 node tools/bench.js <dataset> <variant> [warmup=2] [runs=5] [cooldownSec=60] [timeoutSec=300]
```

- One browser instance per session (post-warmup runs measure steady state
  with warm Dawn shader caches); each run = fresh page navigation = fresh
  WebGPU device. Warmup run 1 is additionally recorded as the cold-start
  data point (pipeline compilation / driver JIT — a WebGPU-specific cost
  with no CUDA analogue).
- 60 s cooldown between runs (laptop thermal throttling control); AC power,
  high-performance power plan, no other GPU workloads.
- Correctness gate: relation counts must be identical across all 7 runs.
- The headline metric is the **analysis-SCC wall time** — the identical
  operator sequence in every implementation. End-to-end times additionally
  include input handling that differs by harness (text parsing for CUDA,
  binary fetch for the browser) and are context only.
- CUDA baseline measured symmetrically (2+5, same cooldown, WSL2 caveat
  noted).
- Results auto-archived under `results/bench/`.

Rationale: the CRK-HACC methodology (validated internal timers, fixed
workload, per-stage accumulation over many calls) does not state warmup or
repetition counts — acceptable on dedicated HPC nodes, insufficient for a
browser on a consumer laptop, so this protocol adds explicit repetition
statistics on top.

Datasets: `tools/fetch_data.sh` downloads the CSPA facts (httpd / postgresql /
linux, originally from Graspan) and converts them to flat u32 `.bin` under
`public/data/cspa/`. The canonical gdlog repo serves these via git-lfs which
is disabled; we fetch the byte-identical zip from `harp-lab/gdlog-HIP`
(sha256 verified against gdlog's LFS pointers).

## What "faithful" means

Identical to gdlog:
- Rule decomposition and RA-op registration order (cspa.cu:174-358): init SCC
  with 7 copies, analysis SCC with 11 joins + 2 ACopies.
- Semi-naive evaluation with FULL/DELTA/NEWT containers; delta seeded as a
  copy of full; FULL-source copies execute once.
- Two-phase hash join (count → scan → materialise) probing an open-addressing
  index keyed on the first column, walking sorted key-runs (relation.cu).
- Separate sort → unique → set_difference → disjoint-merge steps per
  iteration (thrust call sequence), including index rebuilds gdlog performs
  even where unused.
- Host-driven control flow: every size readback gdlog does, we do
  (per-iteration delta sizes, join totals, dedup counts); host ceil-div
  dispatch; per-op scratch allocation.
- `join_detail` timing breakdown (8 segments) via GPU timestamp queries.

Documented deviations forced by WebGPU/WGSL (each is §4 paper material):

| # | gdlog (CUDA) | WebGPU constraint | Faithful workaround |
|---|---|---|---|
| 1 | `__device__` function-pointer hooks via `cudaMemcpyFromSymbol` | WGSL has no function pointers | 6 projection-specialised pipelines generated by string substitution (`projections.ts`) |
| 2 | Sorted array of tuple pointers over flat raw_data | No pointers in storage buffers | Sort the packed `vec2<u32>` tuples themselves |
| 3 | Thrust (`sort/unique/merge/set_difference/scan/reduce`) | No GPU algorithm library | Own primitives: radix lex-sort, decoupled-lookback dedup, merge-path set ops, Blelloch scan |
| 4 | One `MEntity{u64 key, u64 value}` map array; FNV-1a hash key + tuple re-compare | No u64, no 64-bit atomics; no cross-workgroup spin guarantees | Two u32 arrays; slot key stores the raw column value (injective, so no collision re-compare); probe start still FNV-1a; run-start-only insertion replaces the CAS-min-swap loop (identical resulting map) |
| 5 | Grid `<<<32*SM, 512>>>`, grid dim up to 2^31 | 65535 workgroups per dispatch dimension | 2D-linearized dispatch in all kernels |
| 6 | `cudaMalloc` the full non-deduplicated join result (6 GB observed on httpd) | `maxBufferSize` ≈ 2 GB | Chunked materialisation over outer-tuple ranges (binary search on GPU offsets); chunk ≤ 65535×256 rows |
| 7 | `atomicCAS` on u64 | u32 atomics only | See #4 |
| 8 | Empty-inner join zeroes `outer->tuple_counts` (join.cu:38-45) | — | Not replicated (would clobber a live delta); skip instead |
| 9 | One kernel launch per join phase, arbitrary duration | Windows TDR watchdog kills GPU packets > ~2 s on display GPUs (observed `DXGI_ERROR_DEVICE_HUNG` on linux dataset) | Join count/materialise submitted in ≤2^20-outer-row slices, one submit each |

Known limits (to address in optimised variants / future work):
- Single set-op ≤ ~201M+201M tuples (65535×3072 lookback workgroups, 1D) —
  httpd's ValueAlias (2.34e8) exceeds this; linux fits.
- 32-bit offsets cap any single RA op's non-dedup output at 2^32 rows
  (cf. CRK-HACC's `-fsycl-id-queries-fit-in-int`).
- Column value `0xffffffff` reserved as the EMPTY sentinel.

## Layout

```
src/kernels/     faithful WGSL ports of gdlog kernels (+ scan)
src/projections.ts  the 6 CSPA hooks as WGSL expressions
src/relation.ts  GHashRelContainer/Relation + load_relation_container
src/ra.ts        RelationalJoin / RelationalCopy / RelationalACopy
src/lie.ts       LIE fixpoint loop
src/cspa.ts      analysis_bench — 1:1 mapping of cspa.cu
src/app.ts       browser entry + environment archive + correctness check
src/cpu_reference.ts  naive CPU CSPA for validation
src/radix_sort/, set_ops/, update/, hashtable/   primitives reused from the
                 semi-naive-compute-shaders engine (unmodified where possible)
```

## Status

- toy dataset: CORRECTNESS PASS (matches naive CPU reference exactly:
  VF 57 / VA 114 / MA 42; init 3 iters, analysis 5 iters).
- Real datasets: expected converged sizes from the gdlog paper (Table 4) —
  linux VF 5.50e6 / VA 2.23e7 / MA 8.84e7 is the smallest and fits all
  current limits; httpd & postgresql ValueAlias (~2.3e8) need the set-op
  2D extension first. Exact-count validation vs Souffle (`tools/cspa.dl`).
