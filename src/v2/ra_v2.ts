/**
 * V2 (batched readback) relational-algebra operators.
 *
 * Host-device protocol per operation:
 *   Join (DELTA/FULL outer): ZERO round trips. Phase-1 counts + scan +
 *     total_from_scan (GPU total, pool-clamped) → materialise into the
 *     shared pool (join_result_cap guards) → indirect sort → dedup →
 *     guarded union into the output newt, count staying in the relation's
 *     persistent GPU size buffer.
 *   Join (NEWT outer, i.e. tmp consumer): ONE readback first — the tmp
 *     newt count (needed for host-side dispatch sizing / TDR slicing).
 *   Copy / ACopy: ZERO round trips (ACopy's projection dispatches
 *     indirectly off the source newt count).
 *
 * V0's exact-size allocations become host capacity policies enforced by
 * GPU guards; overflow aborts at the iteration sync point (see ctx_v2.ts).
 */

import { CtxV2 } from './ctx_v2';
import { Relation, GRelContainer } from '../relation';
import { recordGPULexSortIndirect } from '../radix_sort/gpu_lex_sort';
import { recordBuildIndexMeta } from '../v1/relation_v1';
import { recordSetOpPackedV2 } from './setops_v2';
import { CopyProjName, JoinProjName } from '../projections';

export type Version = 'FULL' | 'DELTA' | 'NEWT';

function resolve(rel: Relation, ver: Version): GRelContainer {
    switch (ver) {
        case 'FULL': return rel.full;
        case 'DELTA': return rel.delta;
        case 'NEWT': return rel.newt;
    }
}

const TDR_SLICE = 1 << 20;

/**
 * Records sort → dedup → merge of `joinPool[0..totalSrc)` into `rel`'s newt.
 * Non-tmp: guarded set-union into a fresh capacity-sized buffer, count into
 * the relation's persistent GPU size buffer. Tmp: raw append (gdlog concat).
 */
export function recordMergePoolIntoNewt(
    ctx: CtxV2,
    encoder: GPUCommandEncoder,
    rel: Relation,
    totalSrc: GPUBuffer,
): void {
    const st = ctx.state(rel);
    if (rel.tmpFlag) {
        const args = ctx.createArgsBuffer('append args');
        ctx.argsWriter.recordSimpleArgs(encoder, totalSrc, args);
        const capU = ctx.uniformU32s([st.newtBufCap], 'append cap');
        ctx.dispatchIndirect(encoder, ctx.appendPairsPipeline, [
            { binding: 0, buffer: ctx.joinPool },
            { binding: 1, buffer: totalSrc },
            { binding: 2, buffer: st.newtBufs![0] },
            { binding: 3, buffer: st.newtCountBuf },
            { binding: 4, buffer: capU },
        ], args, 'join:merge');
        rel.newt.tuples = st.newtBufs![0];
        ctx.dispatch(encoder, ctx.bumpCountPipeline, [
            { binding: 0, buffer: totalSrc },
            { binding: 1, buffer: st.newtCountBuf },
            { binding: 2, buffer: capU },
            { binding: 3, buffer: ctx.flagsBuf },
        ], 1, 'join:merge');
        ctx.deferDestroy(args);
        ctx.deferDestroy(capU);
        return;
    }

    // Indirect lex sort of the pool slice, then dedup into the second pool.
    ctx.argsWriter.recordSortArgs(encoder, totalSrc,
        ctx.sortSplitArgs, ctx.sortHistoArgs, ctx.sortScatterArgs,
        ctx.sortBuffers.uniformBuffer);
    recordGPULexSortIndirect(encoder, ctx.sorter, ctx.split, ctx.pack,
        ctx.sortBuffers, ctx.joinPool, totalSrc,
        ctx.sortSplitArgs, ctx.sortHistoArgs, ctx.sortScatterArgs,
        ctx.timer, 'join:sort');
    // newt = newt ∪ dedup(sorted pool), decomposed as fresh = dedup − newt
    // (bounded by the pool, no guard needed) followed by a guarded DISJOINT
    // merge — so the capacity guard tests the true new newt size, not the
    // a+b upper bound (which set-union would need but overlaps almost
    // always keep far below).
    const cur = st.newtBufs![st.newtCur];
    const other = st.newtBufs![1 - st.newtCur];
    let fresh: { outSize: GPUBuffer };
    if (ctx.fusedMode) {
        // ?fused=1: dedup + (− newt) in ONE fused pass over the sorted pool
        // (split via the shared scratch); the dedup pool is never touched.
        // fresh (packed) lands back in joinPool — its raw rows are dead
        // once the split copy is in the scratch.
        const sc = ctx.setopScratch;
        const args = ctx.createArgsBuffer('v2 fused split args');
        ctx.argsWriter.recordSimpleArgs(encoder, totalSrc, args);
        ctx.split.recordSplitIndirectKey0(encoder, ctx.joinPool, sc.aKeys, sc.aVals, totalSrc, args, ctx.timer, 'join:unique');
        const argsB = ctx.createArgsBuffer('v2 fused newt split args');
        ctx.argsWriter.recordSimpleArgs(encoder, st.newtCountBuf, argsB);
        ctx.split.recordSplitIndirectKey0(encoder, cur, sc.bKeys, sc.bVals, st.newtCountBuf, argsB, ctx.timer, 'join:unique');
        const freshSize = ctx.createSizeBuffer('v2 fresh size', 0);
        ctx.fusedDedupSetDiff.record(encoder, sc.aKeys, sc.aVals, totalSrc,
            sc.bKeys, sc.bVals, st.newtCountBuf, sc.outKeys, sc.outVals, freshSize,
            ctx.timer, 'join:unique');
        const packArgs = ctx.createArgsBuffer('v2 fused pack args');
        ctx.argsWriter.recordSimpleArgs(encoder, freshSize, packArgs);
        ctx.pack.recordPackIndirect(encoder, sc.outKeys, sc.outVals, ctx.joinPool, freshSize, packArgs, ctx.timer, 'join:unique');
        for (const b of [args, argsB, packArgs]) ctx.deferDestroy(b);
        fresh = { outSize: freshSize };
    } else {
        // fresh lands back in joinPool: the raw rows there are dead once
        // the sorted+deduped copy exists in dedupPool.
        encoder.clearBuffer(ctx.dedupCountBuf, 0, 4);
        ctx.dedup.record(encoder, ctx.joinPool, totalSrc, ctx.dedupPool,
            ctx.dedupCountBuf, ctx.timer, 'join:unique');
        fresh = recordSetOpPackedV2(
            ctx, encoder, ctx.setDiff,
            ctx.dedupPool, { sizeBuf: ctx.dedupCountBuf, capacity: ctx.poolRows },
            cur, { sizeBuf: st.newtCountBuf, capacity: st.newtBufCap },
            ctx.joinPool, ctx.poolRows, 'join:merge',
        );
    }
    recordSetOpPackedV2(
        ctx, encoder, ctx.mergeDisjoint,
        cur, { sizeBuf: st.newtCountBuf, capacity: st.newtBufCap },
        ctx.joinPool, { sizeBuf: fresh.outSize, capacity: ctx.poolRows },
        other, st.newtBufCap, 'join:merge',
        { guardCap: st.newtCap, outSizeBuf: st.newtCountBuf },
    );
    ctx.deferDestroy(fresh.outSize);
    st.newtCur = 1 - st.newtCur;
    rel.newt.tuples = other;
    rel.newt.count = -1; // GPU-resident until the iteration sync point
}

export class RelationalJoinV2 {
    constructor(
        public innerRel: Relation,
        public innerVer: Version,
        public outerRel: Relation,
        public outerVer: Version,
        public outputRel: Relation,
        public proj: JoinProjName,
    ) {}

    async execute(ctx: CtxV2): Promise<void> {
        const inner = resolve(this.innerRel, this.innerVer);
        const outer = resolve(this.outerRel, this.outerVer);

        if (this.outerVer === 'NEWT') {
            // The one V2 mid-iteration sync: tmp newt count for host-side
            // dispatch sizing / TDR slicing (and capacity policy feedback).
            const tRead = performance.now();
            const st = ctx.state(this.outerRel);
            const [c] = await ctx.readAtSyncPoint(st.newtCountBuf, 1);
            ctx.timer?.addCpuMs('join:tmpread-wall', performance.now() - tRead);
            outer.count = c;
            if (c > st.newtCap / 2) st.newtCap *= 2;
        }
        if (!outer.tuples || outer.count === 0) return;
        if (!inner.tuples || inner.count === 0) return;
        const bs = ctx.joinMode === 'bs';
        if (!bs && !inner.mapKey) {
            throw new Error(`join inner ${this.innerRel.name}/${this.innerVer} has no index`);
        }
        const device = ctx.device;
        const tWall = performance.now();

        // Phase 1: counts + scan + GPU total (pool-clamped, overflow flagged).
        const counts = ctx.createU32Buffer(outer.count, 'join counts');
        const params = bs
            ? ctx.uniformU32s([outer.count, inner.count], 'join params')
            : ctx.uniformU32s([outer.count, inner.count, inner.mapSize], 'join params');
        for (let s = 0; s < outer.count; s += TDR_SLICE) {
            const sliceUniform = ctx.uniformU32s([s], 'join slice');
            const encoder = device.createCommandEncoder();
            ctx.dispatch(encoder,
                bs ? ctx.joinCountBsPipeline : ctx.joinCountPipeline,
                bs ? [
                    { binding: 0, buffer: outer.tuples },
                    { binding: 1, buffer: inner.tuples! },
                    { binding: 2, buffer: counts },
                    { binding: 3, buffer: params },
                    { binding: 4, buffer: sliceUniform },
                ] : [
                    { binding: 0, buffer: outer.tuples },
                    { binding: 1, buffer: inner.tuples! },
                    { binding: 2, buffer: inner.mapKey! },
                    { binding: 3, buffer: inner.mapVal! },
                    { binding: 4, buffer: counts },
                    { binding: 5, buffer: params },
                    { binding: 6, buffer: sliceUniform },
                ], Math.min(TDR_SLICE, outer.count - s), 'join:compute-size', ctx.joinWg);
            ctx.submitNoWait(encoder);
            ctx.deferDestroy(sliceUniform);
        }

        const offsets = ctx.createU32Buffer(outer.count, 'join offsets');
        {
            const encoder = device.createCommandEncoder();
            encoder.copyBufferToBuffer(counts, 0, offsets, 0, outer.count * 4);
            const scratch = ctx.scan.record(encoder, offsets, outer.count, ctx.timer, 'join:reduce-scan');
            const totalParams = ctx.uniformU32s([outer.count, ctx.poolRows], 'total params');
            ctx.dispatch(encoder, ctx.totalFromScanPipeline, [
                { binding: 0, buffer: offsets },
                { binding: 1, buffer: counts },
                { binding: 2, buffer: totalParams },
                { binding: 3, buffer: ctx.totalBuf },
                { binding: 4, buffer: ctx.flagsBuf },
            ], 1, 'join:reduce-scan');
            ctx.submitNoWait(encoder);
            scratch.forEach(b => ctx.deferDestroy(b));
            ctx.deferDestroy(totalParams);
        }

        // Phase 2: materialise into the pool (write-guarded), no readback.
        for (let s = 0; s < outer.count; s += TDR_SLICE) {
            const chunkUniform = ctx.uniformU32s([s, ctx.poolRows, outer.count], 'join chunk');
            const encoder = device.createCommandEncoder();
            ctx.dispatch(encoder,
                bs ? ctx.joinResultCapBsPipelines.get(this.proj)! : ctx.joinResultCapPipelines.get(this.proj)!,
                bs ? [
                    { binding: 0, buffer: outer.tuples },
                    { binding: 1, buffer: inner.tuples! },
                    { binding: 2, buffer: counts },
                    { binding: 3, buffer: offsets },
                    { binding: 4, buffer: ctx.joinPool },
                    { binding: 5, buffer: params },
                    { binding: 6, buffer: chunkUniform },
                ] : [
                    { binding: 0, buffer: outer.tuples },
                    { binding: 1, buffer: inner.tuples! },
                    { binding: 2, buffer: inner.mapKey! },
                    { binding: 3, buffer: inner.mapVal! },
                    { binding: 4, buffer: counts },
                    { binding: 5, buffer: offsets },
                    { binding: 6, buffer: ctx.joinPool },
                    { binding: 7, buffer: params },
                    { binding: 8, buffer: chunkUniform },
                ], Math.min(TDR_SLICE, outer.count - s), 'join:fetch-result', ctx.joinWg);
            ctx.submitNoWait(encoder);
            ctx.deferDestroy(chunkUniform);
        }

        // Merge chain (sort/dedup/union or tmp append), still no readback.
        {
            const encoder = device.createCommandEncoder();
            recordMergePoolIntoNewt(ctx, encoder, this.outputRel, ctx.totalBuf);
            ctx.submitNoWait(encoder);
        }

        ctx.deferDestroy(counts);
        ctx.deferDestroy(offsets);
        ctx.deferDestroy(params);
        // All uses submitted — release eagerly (see lie_v2 merge phase note).
        ctx.flushDeferred();
        ctx.timer?.addCpuMs('join:op-wall', performance.now() - tWall);
    }
}

export class RelationalCopyV2 {
    /** FULL-source copies run exactly once (lie.cu:70-74). */
    copied = false;

    constructor(
        public srcRel: Relation,
        public srcVer: Version,
        public destRel: Relation,
        public proj: CopyProjName,
    ) {}

    async execute(ctx: CtxV2): Promise<void> {
        const src = resolve(this.srcRel, this.srcVer);
        if (!src.tuples || src.count === 0) return;
        if (src.count > ctx.poolRows) {
            throw new Error(`copy source ${this.srcRel.name} (${src.count}) exceeds pool capacity`);
        }
        const tWall = performance.now();
        const count = ctx.uniformU32s([src.count], 'copy count');
        const srcCountBuf = ctx.createSizeBuffer('copy src count', src.count);
        const encoder = ctx.device.createCommandEncoder();
        ctx.dispatch(encoder, ctx.copyProjectPipelines.get(this.proj)!, [
            { binding: 0, buffer: src.tuples },
            { binding: 1, buffer: ctx.joinPool },
            { binding: 2, buffer: count },
        ], src.count, 'copy:project');
        recordMergePoolIntoNewt(ctx, encoder, this.destRel, srcCountBuf);
        ctx.submitNoWait(encoder);
        ctx.deferDestroy(count);
        ctx.deferDestroy(srcCountBuf);
        ctx.flushDeferred();
        ctx.timer?.addCpuMs('copy:op-wall', performance.now() - tWall);
    }
}

export class RelationalACopyV2 {
    constructor(
        public srcRel: Relation,
        public destRel: Relation,
        public proj: CopyProjName,
    ) {}

    async execute(ctx: CtxV2): Promise<void> {
        const src = this.srcRel.newt;
        const srcSt = ctx.state(this.srcRel);
        const dstSt = ctx.state(this.destRel);
        if (!src.tuples) {
            // Source newt never materialised this iteration (host-known):
            // acopy.cu:19-23 frees the destination newt. The buffers are
            // persistent state — only the container pointer is cleared.
            this.destRel.newt.tuples = null;
            this.destRel.newt.count = 0;
            return;
        }
        const tWall = performance.now();
        const encoder = ctx.device.createCommandEncoder();

        // Projection dispatched indirectly off the source newt count.
        encoder.copyBufferToBuffer(srcSt.newtCountBuf, 0, ctx.stagedCopyCount, 0, 4);
        const args = ctx.createArgsBuffer('acopy args');
        ctx.argsWriter.recordSimpleArgs(encoder, srcSt.newtCountBuf, args);
        ctx.dispatchIndirect(encoder, ctx.copyProjectPipelines.get(this.proj)!, [
            { binding: 0, buffer: src.tuples },
            { binding: 1, buffer: ctx.joinPool },
            { binding: 2, buffer: ctx.stagedCopyCount },
        ], args, 'copy:project');
        ctx.deferDestroy(args);

        // REPLACE dest newt: sort + dedup + index into the dest ping-pong
        // buffer, dest count on GPU. (dest cap >= src cap by the boundary
        // capacity propagation, and dedup output <= src count.)
        ctx.argsWriter.recordSortArgs(encoder, srcSt.newtCountBuf,
            ctx.sortSplitArgs, ctx.sortHistoArgs, ctx.sortScatterArgs,
            ctx.sortBuffers.uniformBuffer);
        recordGPULexSortIndirect(encoder, ctx.sorter, ctx.split, ctx.pack,
            ctx.sortBuffers, ctx.joinPool, srcSt.newtCountBuf,
            ctx.sortSplitArgs, ctx.sortHistoArgs, ctx.sortScatterArgs,
            ctx.timer, 'join:sort');
        const dest = dstSt.newtBufs![1 - dstSt.newtCur];
        encoder.clearBuffer(dstSt.newtCountBuf, 0, 4);
        ctx.dedup.record(encoder, ctx.joinPool, srcSt.newtCountBuf, dest,
            dstSt.newtCountBuf, ctx.timer, 'join:unique');
        dstSt.newtCur = 1 - dstSt.newtCur;
        this.destRel.newt.tuples = dest;
        this.destRel.newt.count = -1;
        if (ctx.joinMode !== 'bs') {
            recordBuildIndexMeta(ctx, encoder, this.destRel.newt, dstSt.newtCountBuf, 0, dstSt.newtBufCap, 'join:build-index');
        }

        ctx.submitNoWait(encoder);
        ctx.flushDeferred();
        ctx.timer?.addCpuMs('copy:op-wall', performance.now() - tWall);
    }
}

export type RaOpV2 = RelationalJoinV2 | RelationalCopyV2 | RelationalACopyV2;
