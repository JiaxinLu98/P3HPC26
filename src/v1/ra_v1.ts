/**
 * V1 (indirect-dispatch) relational-algebra operators.
 *
 * Algorithm identical to ra.ts (faithful gdlog port); what changes is the
 * host-device protocol per operation:
 *
 *   V0 join: submit+wait per TDR slice, wait+readback for scan total,
 *            log2(n) readbacks per output chunk, submit+wait per sort /
 *            dedup / union stage, readback per dedup/union count.
 *   V1 join: all slices + scan submitted without waits → ONE readback
 *            (result total); chunk boundaries via one GPU kernel + ONE
 *            readback (only when chunking); materialise slices submitted
 *            without waits; sort→dedup(→union) recorded into one encoder →
 *            ONE readback (final newt count).
 *
 * Copies: one recorded chain + one readback (newt count).
 */

import { CtxV1 } from './ctx_v1';
import { Relation, GRelContainer, freeContainer, emptyContainer } from '../relation';
import { recordLoadContainer, recordBuildIndexMeta, mapSizeV1 } from './relation_v1';
import { recordSetOpPacked } from './setops_v1';
import { recordGPULexSortIndirectInPlace } from '../radix_sort/gpu_lex_sort';
import { SortBuffers } from '../radix_sort/sort';
import { CopyProjName, JoinProjName } from '../projections';

export type Version = 'FULL' | 'DELTA' | 'NEWT';

function resolve(rel: Relation, ver: Version): GRelContainer {
    switch (ver) {
        case 'FULL': return rel.full;
        case 'DELTA': return rel.delta;
        case 'NEWT': return rel.newt;
    }
}

const NEWT_STAGES = {
    sort: 'join:sort',
    dedup: 'join:unique',
    index: 'join:build-index',
};

const TDR_SLICE = 1 << 20;
const CHUNK_ROWS = 65535 * 256 - 256;

/**
 * Sort+dedup(+union with existing newt) for freshly materialised result
 * tuples — recorded into fresh encoders, submitted without intermediate
 * waits, ONE readback for the final newt count. Takes ownership of
 * `resultPairs`.
 */
async function mergeIntoNewtV1(
    ctx: CtxV1,
    rel: Relation,
    resultPairs: GPUBuffer,
    resultCount: number,
): Promise<void> {
    const newt = rel.newt;
    if (rel.tmpFlag) {
        // gdlog tmp branch: concatenate raw data, no sort/dedup/index.
        if (!newt.tuples || newt.count === 0) {
            freeContainer(newt);
            newt.tuples = resultPairs;
            newt.count = resultCount;
            return;
        }
        const merged = ctx.createPairsBuffer(newt.count + resultCount, `${rel.name} newt concat`);
        const encoder = ctx.device.createCommandEncoder();
        encoder.copyBufferToBuffer(newt.tuples, 0, merged, 0, newt.count * 8);
        encoder.copyBufferToBuffer(resultPairs, 0, merged, newt.count * 8, resultCount * 8);
        ctx.submitNoWait(encoder);
        ctx.deferDestroy(resultPairs);
        ctx.deferDestroy(newt.tuples);
        const total = newt.count + resultCount;
        newt.tuples = merged;
        newt.count = total;
        return;
    }

    const encoder = ctx.device.createCommandEncoder();
    if (!newt.tuples || newt.count === 0) {
        // Empty newt: sort + dedup only.
        const outSize = recordLoadContainer(ctx, encoder, newt, resultPairs, resultCount, false, NEWT_STAGES);
        ctx.submitNoWait(encoder);
        const [count] = await ctx.readAtSyncPoint(outSize, 1);
        if ((globalThis as any).LIE_DEBUG) {
            console.log(`  mergeIntoNewt ${rel.name}: fresh raw=${resultCount} → dedup=${count}`);
        }
        outSize.destroy();
        newt.count = count;
        return;
    }

    // Non-empty newt: sort+dedup the new results into a tmp container, then
    // union with the existing newt — tmp's count stays on GPU throughout.
    const tmp = emptyContainer();
    const tmpSize = recordLoadContainer(ctx, encoder, tmp, resultPairs, resultCount, false, NEWT_STAGES);
    const union = recordSetOpPacked(
        ctx, encoder, ctx.setUnion,
        newt.tuples, newt.count,
        tmp.tuples!, { sizeBuf: tmpSize, capacity: resultCount },
        newt.count + resultCount, 'join:merge',
    );
    ctx.submitNoWait(encoder);
    ctx.deferDestroy(tmp.tuples);
    ctx.deferDestroy(newt.tuples);
    const [count] = await ctx.readAtSyncPoint(union.outSize, 1);
    if ((globalThis as any).LIE_DEBUG) {
        console.log(`  mergeIntoNewt ${rel.name}: old=${newt.count} add=${resultCount} → union=${count}`);
    }
    tmpSize.destroy();
    union.outSize.destroy();
    newt.tuples = union.pairs;
    newt.count = count;
}

/**
 * SoA (?soa=1) variant of the newt merge: the join output already sits in
 * SPLIT form inside `sb` (materialised there by join_result_bs_soa), so the
 * chain is sort-in-place (no split/pack) → fused dedup+subtract-newt →
 * disjoint merge → ONE pack at the newt boundary. Takes ownership of `sb`.
 */
async function mergeIntoNewtSoaV1(
    ctx: CtxV1,
    rel: Relation,
    sb: SortBuffers,
    rows: number,
): Promise<void> {
    const newt = rel.newt;
    if ((globalThis as any).SOA_DEBUG) {
        const n = Math.min(rows, 16);
        const srcs = await ctx.readU32s(sb.values, n);
        const dsts = await ctx.readU32s(sb.keys, n);
        console.log(`SOA raw[0..${n}) of ${rows}: ` +
            Array.from({ length: n }, (_, k) => `(${srcs[k]},${dsts[k]})`).join(' '));
    }
    let encoder = ctx.device.createCommandEncoder();

    // In-place lex sort: primary (src) in sb.values, secondary (dst) in sb.keys.
    const countBuf = ctx.createSizeBuffer('soa sort count', rows);
    const splitArgs = ctx.createArgsBuffer('soa split args');
    const histoArgs = ctx.createArgsBuffer('soa histo args');
    const scatterArgs = ctx.createArgsBuffer('soa scatter args');
    ctx.argsWriter.recordSortArgs(encoder, countBuf, splitArgs, histoArgs, scatterArgs, sb.uniformBuffer);
    if ((globalThis as any).SOA_DEBUG) {
        const n = Math.min(rows, 16);
        const dump = async (label: string) => {
            const srcs = await ctx.readU32s(sb.values, n);
            const dsts = await ctx.readU32s(sb.keys, n);
            const srcsB = await ctx.readU32s(sb.payloadB, n);
            const dstsB = await ctx.readU32s(sb.keysB, n);
            console.log(`SOA ${label} A: ` + Array.from({ length: n }, (_, k) => `(${srcs[k]},${dsts[k]})`).join(' '));
            console.log(`SOA ${label} B: ` + Array.from({ length: n }, (_, k) => `(${srcsB[k]},${dstsB[k]})`).join(' '));
        };
        ctx.sorter.sortIndirect(encoder, sb.bindGroup, histoArgs, scatterArgs, ctx.timer, 'join:sort');
        ctx.submitNoWait(encoder);
        await dump(`postsort1 of ${rows}`);
        encoder = ctx.device.createCommandEncoder();
        ctx.sorter.sortIndirect(encoder, sb.swappedBindGroupFor(ctx.sorter.numPasses), histoArgs, scatterArgs, ctx.timer, 'join:sort');
        ctx.submitNoWait(encoder);
        await dump(`postsort2 of ${rows}`);
        encoder = ctx.device.createCommandEncoder();
    } else {
        recordGPULexSortIndirectInPlace(encoder, ctx.sorter, sb, histoArgs, scatterArgs, ctx.timer, 'join:sort');
    }

    // Existing newt in split form (B side of the fused subtract, A side of
    // the disjoint merge).
    const hasNewt = !!newt.tuples && newt.count > 0;
    const nCap = hasNewt ? newt.count : 1;
    const nKeys = ctx.createU32Buffer(nCap, 'soa newt keys');
    const nVals = ctx.createU32Buffer(nCap, 'soa newt vals');
    const nSize = ctx.createSizeBuffer('soa newt size', hasNewt ? newt.count : 0);
    if (hasNewt) {
        ctx.deferDestroy(ctx.split.recordSplit(encoder, newt.tuples!, nKeys, nVals, newt.count, 0, ctx.timer, 'join:merge'));
    }

    // fresh = dedup(sorted result) − newt, in one fused pass.
    const freshKeys = ctx.createU32Buffer(rows, 'soa fresh keys');
    const freshVals = ctx.createU32Buffer(rows, 'soa fresh vals');
    const freshSize = ctx.createSizeBuffer('soa fresh size', 0);
    ctx.fusedDedupSetDiff.record(encoder, sb.values, sb.keys, countBuf,
        nKeys, nVals, nSize, freshKeys, freshVals, freshSize, ctx.timer, 'join:unique');

    let outSize: GPUBuffer;
    let pairs: GPUBuffer;
    if (!hasNewt) {
        // newt' = fresh.
        const packArgs = ctx.createArgsBuffer('soa pack args');
        ctx.argsWriter.recordSimpleArgs(encoder, freshSize, packArgs);
        pairs = ctx.createPairsBuffer(rows, `${rel.name} newt`);
        ctx.pack.recordPackIndirect(encoder, freshKeys, freshVals, pairs, freshSize, packArgs, ctx.timer, 'join:merge');
        ctx.deferDestroy(packArgs);
        outSize = freshSize;
    } else {
        // newt' = newt ⊎ fresh (disjoint by construction).
        const outCap = newt.count + rows;
        const outKeys = ctx.createU32Buffer(outCap, 'soa out keys');
        const outVals = ctx.createU32Buffer(outCap, 'soa out vals');
        outSize = ctx.createSizeBuffer('soa out size', 0);
        ctx.mergeDisjoint.record(encoder, nKeys, nVals, nSize, freshKeys, freshVals, freshSize,
            outKeys, outVals, outSize, ctx.timer, 'join:merge');
        const packArgs = ctx.createArgsBuffer('soa pack args');
        ctx.argsWriter.recordSimpleArgs(encoder, outSize, packArgs);
        pairs = ctx.createPairsBuffer(outCap, `${rel.name} newt`);
        ctx.pack.recordPackIndirect(encoder, outKeys, outVals, pairs, outSize, packArgs, ctx.timer, 'join:merge');
        for (const b of [outKeys, outVals, packArgs]) ctx.deferDestroy(b);
        ctx.deferDestroy(freshSize);
    }
    ctx.submitNoWait(encoder);

    for (const b of [countBuf, splitArgs, histoArgs, scatterArgs, nKeys, nVals, nSize, freshKeys, freshVals]) {
        ctx.deferDestroy(b);
    }
    ctx.deferDestroy(newt.tuples);
    ctx.deferCleanup(() => sb.destroy());

    const [count] = await ctx.readAtSyncPoint(outSize, 1);
    outSize.destroy();
    newt.tuples = pairs;
    newt.count = count;
}

export class RelationalJoinV1 {
    constructor(
        public innerRel: Relation,
        public innerVer: Version,
        public outerRel: Relation,
        public outerVer: Version,
        public outputRel: Relation,
        public proj: JoinProjName,
    ) {}

    async execute(ctx: CtxV1): Promise<void> {
        const inner = resolve(this.innerRel, this.innerVer);
        const outer = resolve(this.outerRel, this.outerVer);
        if (!outer.tuples || outer.count === 0) return;
        if (!inner.tuples || inner.count === 0) return;
        const bs = ctx.joinMode === 'bs';
        if (!bs && !inner.mapKey) {
            throw new Error(`join inner ${this.innerRel.name}/${this.innerVer} has no index`);
        }
        const device = ctx.device;
        const tWall = performance.now();

        // Phase 1: per-outer-tuple match counts + exclusive scan. All TDR
        // slices and the scan go out without a single host wait.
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
        const totalRb = ctx.createU32Buffer(2, 'join total');
        {
            const encoder = device.createCommandEncoder();
            encoder.copyBufferToBuffer(counts, 0, offsets, 0, outer.count * 4);
            const scratch = ctx.scan.record(encoder, offsets, outer.count, ctx.timer, 'join:reduce-scan');
            // Pull (offsets[n-1], counts[n-1]) into one 8-byte readback target.
            encoder.copyBufferToBuffer(offsets, (outer.count - 1) * 4, totalRb, 0, 4);
            encoder.copyBufferToBuffer(counts, (outer.count - 1) * 4, totalRb, 4, 4);
            ctx.submitNoWait(encoder);
            scratch.forEach(b => ctx.deferDestroy(b));
        }

        // Readback #1: result total (needed for the host-side output alloc —
        // the one synchronisation gdlog also has, for its cudaMalloc).
        const [lastOffset, lastCount] = await ctx.readAtSyncPoint(totalRb, 2);
        totalRb.destroy();
        const total = lastOffset + lastCount;
        if ((globalThis as any).LIE_DEBUG) {
            console.log(`join ${this.innerRel.name}/${this.innerVer} ⋈ ${this.outerRel.name}/${this.outerVer} → ${this.outputRel.name}: outer=${outer.count} total=${total}`);
        }
        if (total === 0) {
            counts.destroy(); offsets.destroy(); params.destroy();
            ctx.timer?.addCpuMs('join:op-wall', performance.now() - tWall);
            return;
        }

        // Chunk plan: single chunk fast path; otherwise one GPU kernel
        // computes ALL boundaries and one readback fetches them (V0 does
        // log2(n) readbacks per chunk here).
        let chunks: Array<{ lo: number; base: number; hi: number; end: number }>;
        if (total <= CHUNK_ROWS) {
            chunks = [{ lo: 0, base: 0, hi: outer.count, end: total }];
        } else {
            const maxChunks = 2 * Math.ceil(total / CHUNK_ROWS) + 1;
            const boundsParams = ctx.uniformU32s(
                [outer.count, CHUNK_ROWS, total, maxChunks], 'chunk bounds params');
            const bounds = ctx.createU32Buffer(2 * maxChunks, 'chunk bounds');
            const encoder = device.createCommandEncoder();
            ctx.dispatch(encoder, ctx.chunkBoundsPipeline, [
                { binding: 0, buffer: offsets },
                { binding: 1, buffer: boundsParams },
                { binding: 2, buffer: bounds },
            ], 1, 'join:reduce-scan');
            ctx.submitNoWait(encoder);
            const pairs = await ctx.readAtSyncPoint(bounds, 2 * maxChunks);
            bounds.destroy();
            boundsParams.destroy();
            chunks = [];
            let lo = 0, base = 0;
            for (let k = 0; k < maxChunks && lo < outer.count; k++) {
                const hi = pairs[k * 2];
                const end = pairs[k * 2 + 1];
                chunks.push({ lo, base, hi, end });
                lo = hi;
                base = end;
            }
        }

        // Phase 2: materialise + merge per chunk. Slices go out without
        // waits; the only wait per chunk is the merge's readback.
        const soa = ctx.soaMode && !this.outputRel.tmpFlag;
        for (const { lo, base, hi, end } of chunks) {
            const rows = end - base;
            if (rows === 0) continue;
            if (soa) {
                // SoA chain: materialise SPLIT, straight into the sorter's
                // buffers — no packed intermediate, no split/pack passes.
                const sb = ctx.sorter.createSortBuffers(rows);
                for (let s = lo; s < hi; s += TDR_SLICE) {
                    const chunkUniform = ctx.uniformU32s([s, base, hi], 'join chunk');
                    const encoder = device.createCommandEncoder();
                    ctx.dispatch(encoder, ctx.joinResultBsSoaPipelines.get(this.proj)!, [
                        { binding: 0, buffer: outer.tuples },
                        { binding: 1, buffer: inner.tuples! },
                        { binding: 2, buffer: counts },
                        { binding: 3, buffer: offsets },
                        { binding: 4, buffer: sb.values }, // src = primary
                        { binding: 5, buffer: sb.keys },   // dst = secondary
                        { binding: 6, buffer: params },
                        { binding: 7, buffer: chunkUniform },
                    ], Math.min(TDR_SLICE, hi - s), 'join:fetch-result', ctx.joinWg);
                    ctx.submitNoWait(encoder);
                    ctx.deferDestroy(chunkUniform);
                }
                await mergeIntoNewtSoaV1(ctx, this.outputRel, sb, rows);
                continue;
            }
            const result = ctx.createPairsBuffer(rows, 'join result chunk');
            for (let s = lo; s < hi; s += TDR_SLICE) {
                const chunkUniform = ctx.uniformU32s([s, base, hi], 'join chunk');
                const encoder = device.createCommandEncoder();
                ctx.dispatch(encoder,
                    bs ? ctx.joinResultBsPipelines.get(this.proj)! : ctx.joinResultPipelines.get(this.proj)!,
                    bs ? [
                        { binding: 0, buffer: outer.tuples },
                        { binding: 1, buffer: inner.tuples! },
                        { binding: 2, buffer: counts },
                        { binding: 3, buffer: offsets },
                        { binding: 4, buffer: result },
                        { binding: 5, buffer: params },
                        { binding: 6, buffer: chunkUniform },
                    ] : [
                        { binding: 0, buffer: outer.tuples },
                        { binding: 1, buffer: inner.tuples! },
                        { binding: 2, buffer: inner.mapKey! },
                        { binding: 3, buffer: inner.mapVal! },
                        { binding: 4, buffer: counts },
                        { binding: 5, buffer: offsets },
                        { binding: 6, buffer: result },
                        { binding: 7, buffer: params },
                        { binding: 8, buffer: chunkUniform },
                    ], Math.min(TDR_SLICE, hi - s), 'join:fetch-result', ctx.joinWg);
                ctx.submitNoWait(encoder);
                ctx.deferDestroy(chunkUniform);
            }
            await mergeIntoNewtV1(ctx, this.outputRel, result, rows);
        }

        counts.destroy(); offsets.destroy(); params.destroy();
        ctx.timer?.addCpuMs('join:op-wall', performance.now() - tWall);
    }
}

export class RelationalCopyV1 {
    /** FULL-source copies run exactly once (lie.cu:70-74). */
    copied = false;

    constructor(
        public srcRel: Relation,
        public srcVer: Version,
        public destRel: Relation,
        public proj: CopyProjName,
    ) {}

    async execute(ctx: CtxV1): Promise<void> {
        const src = resolve(this.srcRel, this.srcVer);
        if (!src.tuples || src.count === 0) return;

        const tWall = performance.now();
        const out = ctx.createPairsBuffer(src.count, 'copy result');
        const count = ctx.uniformU32s([src.count], 'copy count');
        const encoder = ctx.device.createCommandEncoder();
        ctx.dispatch(encoder, ctx.copyProjectPipelines.get(this.proj)!, [
            { binding: 0, buffer: src.tuples },
            { binding: 1, buffer: out },
            { binding: 2, buffer: count },
        ], src.count, 'copy:project');
        ctx.submitNoWait(encoder);
        ctx.deferDestroy(count);

        await mergeIntoNewtV1(ctx, this.destRel, out, src.count);
        ctx.timer?.addCpuMs('copy:op-wall', performance.now() - tWall);
    }
}

export class RelationalACopyV1 {
    constructor(
        public srcRel: Relation,
        public destRel: Relation,
        public proj: CopyProjName,
    ) {}

    async execute(ctx: CtxV1): Promise<void> {
        const src = this.srcRel.newt;
        if (!src.tuples || src.count === 0) {
            freeContainer(this.destRel.newt);
            return;
        }

        const tWall = performance.now();
        const out = ctx.createPairsBuffer(src.count, 'acopy result');
        const count = ctx.uniformU32s([src.count], 'acopy count');
        const encoder = ctx.device.createCommandEncoder();
        ctx.dispatch(encoder, ctx.copyProjectPipelines.get(this.proj)!, [
            { binding: 0, buffer: src.tuples },
            { binding: 1, buffer: out },
            { binding: 2, buffer: count },
        ], src.count, 'copy:project');
        ctx.deferDestroy(count);

        // REPLACE dest newt: sort + dedup + index, all in the same encoder
        // (index sized/dispatched from the GPU-resident dedup count).
        // No index in bs join mode — nothing ever probes it.
        const outSize = recordLoadContainer(ctx, encoder, this.destRel.newt, out, src.count, ctx.joinMode !== 'bs', {
            sort: 'join:sort', dedup: 'join:unique', index: 'join:build-index',
        });
        ctx.submitNoWait(encoder);
        const [n] = await ctx.readAtSyncPoint(outSize, 1);
        outSize.destroy();
        this.destRel.newt.count = n;
        this.destRel.newt.mapSize = mapSizeV1(n);
        ctx.timer?.addCpuMs('copy:op-wall', performance.now() - tWall);
    }
}

export type RaOpV1 = RelationalJoinV1 | RelationalCopyV1 | RelationalACopyV1;
