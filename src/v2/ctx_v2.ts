/**
 * CtxV2 — context for the V2 (batched readback + pooling) variant.
 *
 * V2 removes the per-op synchronisation V1 kept:
 *  - the join result total never comes back to the host: materialisation
 *    goes into a PREALLOCATED pool (total_from_scan clamps + flags overflow;
 *    join_result_cap guards writes), and the newt merge chain runs with a
 *    fully GPU-resident size (indirect lex sort on shared SortBuffers,
 *    dedup into a second pool, guarded set-union);
 *  - every relation's newt count lives in a persistent GPU size buffer;
 *  - the host syncs 4× per iteration: once per NEWT-source (tmp-consumer)
 *    join for its outer count / TDR slicing (3 in CSPA), and ONE counters
 *    readback at the iteration end (delta/full/newt counts + overflow
 *    flags) that drives termination, host mirrors, and capacity policy.
 *
 * The trade documented for the paper: exact allocation is replaced by
 * host-policy capacities with GPU guards; overflow aborts the run with a
 * clear message instead of growing transparently (gdlog cudaMallocs exact
 * sizes after the synchronisation V2 eliminates).
 */

import { PerfTimer } from '../perf';
import { CtxV1 } from '../v1/ctx_v1';
import { patchWorkgroupSize } from '../ctx';
import { SortBuffers, RadixBits } from '../radix_sort/sort';
import { Relation } from '../relation';
import { JOIN_PROJECTIONS, JoinProjName } from '../projections';

import totalFromScanShader from '../kernels/total_from_scan.wgsl';
import setopGuardShader from '../kernels/setop_guard.wgsl';
import appendPairsShader from '../kernels/append_pairs.wgsl';
import bumpCountShader from '../kernels/bump_count.wgsl';
import joinResultCapShader from '../kernels/join_result_cap.wgsl';
import joinResultCapBsShader from '../kernels/join_result_cap_bs.wgsl';

/** Per-relation V2 state: the GPU-resident newt count plus the persistent
 *  double buffers the host capacity policy sizes at iteration boundaries.
 *  Everything here survives across iterations AND across the two LIEs (the
 *  analysis SCC reuses relations built by the init SCC). */
export interface RelStateV2 {
    /** Persistent 4-byte newt tuple count (STORAGE|COPY_SRC|COPY_DST). */
    newtCountBuf: GPUBuffer;
    /** Capacity policy (tuples) for newt / delta buffers. */
    newtCap: number;
    /** Newt ping-pong pair (single buffer for tmp relations). */
    newtBufs: GPUBuffer[] | null;
    newtBufCap: number;
    newtCur: number;
    /** Persistent delta buffer (diff pack target), cap = newtBufCap era. */
    deltaBuf: GPUBuffer | null;
    deltaBufCap: number;
    /** Full ping-pong pair with independent capacities (grow with data). */
    fullBufs: GPUBuffer[] | null;
    fullBufCaps: [number, number];
    fullCur: number;
    /** Last observed delta count (sizes the next merge target tightly). */
    lastDelta?: number;
}

/** Shared split-form scratch for all recorded set-ops (sized by the host
 *  capacity policy at iteration boundaries; sequential pass ordering makes
 *  sharing safe). */
export interface SetopScratch {
    aKeys: GPUBuffer; aVals: GPUBuffer; aCap: number;
    bKeys: GPUBuffer; bVals: GPUBuffer; bCap: number;
    outKeys: GPUBuffer; outVals: GPUBuffer; outCap: number;
}

export class CtxV2 extends CtxV1 {
    /** Join-result pool rows (single materialisation target). */
    readonly poolRows: number;
    joinPool: GPUBuffer;
    /** Lazily allocated: the fused (?fused=1) newt-merge path never touches
     *  it, saving a pool-sized allocation. */
    private _dedupPool: GPUBuffer | null = null;
    get dedupPool(): GPUBuffer {
        if (!this._dedupPool) {
            this._dedupPool = this.createPairsBuffer(this.poolRows, 'v2 dedup pool');
        }
        return this._dedupPool;
    }
    /** Shared raw-concat arena for ALL tmp relations: their lifetimes are
     *  disjoint within an iteration (producer→consumer pairs in op order),
     *  and queue ordering serialises reuse. One arena instead of one
     *  pool-scale buffer per tmp. */
    tmpArena: GPUBuffer;
    tmpArenaCap: number;
    /** Per-relation initial newt capacity policy (rows), keyed by relation
     *  name — the "calibrated policy" knob (see app.ts). */
    newtCapInit: Record<string, number> = {};

    /** Shared sort buffers for the indirect lex sort of the join pool. */
    sortBuffers: SortBuffers;
    sortSplitArgs: GPUBuffer;
    sortHistoArgs: GPUBuffer;
    sortScatterArgs: GPUBuffer;

    /** Persistent 4-byte size buffers. */
    totalBuf: GPUBuffer;
    dedupCountBuf: GPUBuffer;
    aClampBuf: GPUBuffer;
    bClampBuf: GPUBuffer;
    /** Overflow flag bits (1=pool, 2=set-op clamp, 4=tmp append), cleared
     *  each iteration, read with the counters. */
    flagsBuf: GPUBuffer;
    /** Dummy bindable pairs buffer for empty containers. */
    emptyPairs: GPUBuffer;
    /** UNIFORM-usable staging for the indirect copy_project count (the V0
     *  kernel reads its count from a uniform; we copy the GPU-resident newt
     *  count into this buffer inside the encoder). */
    stagedCopyCount: GPUBuffer;

    totalFromScanPipeline: GPUComputePipeline;
    setopGuardPipeline: GPUComputePipeline;
    appendPairsPipeline: GPUComputePipeline;
    bumpCountPipeline: GPUComputePipeline;
    joinResultCapPipelines: Map<JoinProjName, GPUComputePipeline> = new Map();
    joinResultCapBsPipelines: Map<JoinProjName, GPUComputePipeline> = new Map();

    relState: Map<Relation, RelStateV2> = new Map();
    setopScratch: SetopScratch;

    constructor(
        device: GPUDevice, subgroupSize: number, capacity: number,
        timer?: PerfTimer, poolRows: number = 1 << 24, sortBits: RadixBits = 32, joinWg: number = 256,
    ) {
        super(device, subgroupSize, capacity, timer, sortBits, joinWg);
        this.poolRows = poolRows;
        this.joinPool = this.createPairsBuffer(poolRows, 'v2 join pool');
        this.tmpArena = this.createPairsBuffer(1, 'v2 tmp arena');
        this.tmpArenaCap = 1;
        this.sortBuffers = this.sorter.createSortBuffers(poolRows);
        this.sortSplitArgs = this.createArgsBuffer('v2 sort split args');
        this.sortHistoArgs = this.createArgsBuffer('v2 sort histo args');
        this.sortScatterArgs = this.createArgsBuffer('v2 sort scatter args');

        this.totalBuf = this.createSizeBuffer('v2 join total', 0);
        this.dedupCountBuf = this.createSizeBuffer('v2 dedup count', 0);
        this.aClampBuf = this.createSizeBuffer('v2 a clamped', 0);
        this.bClampBuf = this.createSizeBuffer('v2 b clamped', 0);
        this.flagsBuf = this.createSizeBuffer('v2 overflow flags', 0);
        this.emptyPairs = this.createPairsBuffer(1, 'v2 empty pairs');
        this.stagedCopyCount = device.createBuffer({
            label: 'v2 staged copy count',
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        const mk = (code: string, label: string) => device.createComputePipeline({
            label,
            layout: 'auto',
            compute: { module: device.createShaderModule({ code, label }), entryPoint: 'main' },
        });
        this.totalFromScanPipeline = mk(totalFromScanShader, 'total_from_scan');
        this.setopGuardPipeline = mk(setopGuardShader, 'setop_guard');
        this.appendPairsPipeline = mk(appendPairsShader, 'append_pairs');
        this.bumpCountPipeline = mk(bumpCountShader, 'bump_count');
        for (const [name, expr] of Object.entries(JOIN_PROJECTIONS)) {
            this.joinResultCapPipelines.set(
                name as JoinProjName,
                mk(patchWorkgroupSize(joinResultCapShader, joinWg).split('__PROJECT__').join(expr), `join_result_cap:${name}`),
            );
            this.joinResultCapBsPipelines.set(
                name as JoinProjName,
                mk(patchWorkgroupSize(joinResultCapBsShader, joinWg).split('__PROJECT__').join(expr), `join_result_cap_bs:${name}`),
            );
        }

        this.setopScratch = {
            aKeys: this.createU32Buffer(1, 'setop scratch aKeys'),
            aVals: this.createU32Buffer(1, 'setop scratch aVals'),
            aCap: 1,
            bKeys: this.createU32Buffer(1, 'setop scratch bKeys'),
            bVals: this.createU32Buffer(1, 'setop scratch bVals'),
            bCap: 1,
            outKeys: this.createU32Buffer(1, 'setop scratch outKeys'),
            outVals: this.createU32Buffer(1, 'setop scratch outVals'),
            outCap: 1,
        };
    }

    /** Grow (never shrink) the shared tmp arena; boundary-only. */
    ensureTmpArena(cap: number): void {
        if (cap > this.tmpArenaCap) {
            this.tmpArena.destroy();
            this.tmpArena = this.createPairsBuffer(cap, 'v2 tmp arena');
            this.tmpArenaCap = cap;
        }
    }

    state(rel: Relation): RelStateV2 {
        let st = this.relState.get(rel);
        if (!st) {
            st = {
                newtCountBuf: this.createSizeBuffer(`${rel.name} newt count`, 0),
                // Initial capacity policy; the boundary policy doubles it
                // when a newt exceeds half its cap. Growth reacts one
                // iteration late — a burst beyond cap aborts via flags, so
                // the per-dataset calibration table (newtCapInit) must cover
                // first-iteration bursts.
                newtCap: this.newtCapInit[rel.name] ?? (1 << 23),
                newtBufs: null,
                newtBufCap: 0,
                newtCur: 0,
                deltaBuf: null,
                deltaBufCap: 0,
                fullBufs: null,
                fullBufCaps: [0, 0],
                fullCur: 0,
            };
            this.relState.set(rel, st);
        }
        return st;
    }

    /** Grow (never shrink) the shared set-op scratch. Only call at
     *  quiescent points (iteration boundaries). */
    ensureSetopScratch(aCap: number, bCap: number, outCap: number): void {
        const sc = this.setopScratch;
        const grow = (cur: number, need: number) => need > cur ? Math.ceil(need * 1.05) : cur;
        const na = grow(sc.aCap, aCap);
        const nb = grow(sc.bCap, bCap);
        const no = grow(sc.outCap, outCap);
        if (na !== sc.aCap) {
            sc.aKeys.destroy(); sc.aVals.destroy();
            sc.aKeys = this.createU32Buffer(na, 'setop scratch aKeys');
            sc.aVals = this.createU32Buffer(na, 'setop scratch aVals');
            sc.aCap = na;
        }
        if (nb !== sc.bCap) {
            sc.bKeys.destroy(); sc.bVals.destroy();
            sc.bKeys = this.createU32Buffer(nb, 'setop scratch bKeys');
            sc.bVals = this.createU32Buffer(nb, 'setop scratch bVals');
            sc.bCap = nb;
        }
        if (no !== sc.outCap) {
            sc.outKeys.destroy(); sc.outVals.destroy();
            sc.outKeys = this.createU32Buffer(no, 'setop scratch outKeys');
            sc.outVals = this.createU32Buffer(no, 'setop scratch outVals');
            sc.outCap = no;
        }
    }
}
