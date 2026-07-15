/**
 * Relational-algebra operations: faithful ports of gdlog's RelationalJoin
 * (join.cu), RelationalCopy (copy.cu) and RelationalACopy (acopy.cu).
 *
 * Control flow mirrors the CUDA operators step by step, including every
 * host-visible size readback (gdlog's cudaMalloc-before-materialise forces
 * the same readbacks). Timing stages reproduce cspa.cu's join_detail
 * breakdown:
 *   join:compute-size   detail_time[0]  (get_join_result_size)
 *   join:reduce-scan    detail_time[1]  (thrust::reduce + exclusive_scan)
 *   join:fetch-result   detail_time[2]  (get_join_result)
 *   join:sort           detail_time[3]  (newt load sort)
 *   join:unique         detail_time[4,7](newt load dedup / post-merge unique)
 *   join:build-index    detail_time[5]  (newt load index — unused for newt)
 *   join:merge          detail_time[6]  (merge into non-empty newt)
 */

import { Ctx } from './ctx';
import { Relation, GRelContainer, freeContainer, loadContainer, emptyContainer } from './relation';
import { setUnionPacked } from './setops_packed';
import { CopyProjName, JoinProjName } from './projections';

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

/**
 * Merges freshly materialised (unsorted, possibly duplicated) result tuples
 * into `rel.newt` — the shared tail of join.cu (lines 130-261) and copy.cu.
 * Takes ownership of `resultPairs`.
 */
async function mergeIntoNewt(
    ctx: Ctx,
    rel: Relation,
    resultPairs: GPUBuffer,
    resultCount: number,
): Promise<void> {
    const newt = rel.newt;
    if (rel.tmpFlag) {
        // gdlog tmp branch (join.cu:226-254): concatenate raw data,
        // no sort, no dedup, no index.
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
        await ctx.submitAndWait(encoder);
        resultPairs.destroy();
        const total = newt.count + resultCount;
        freeContainer(newt);
        newt.tuples = merged;
        newt.count = total;
        return;
    }

    if (!newt.tuples || newt.count === 0) {
        // load_relation_container(newt, ..., sorted=false, index=false):
        // sort + dedup only (join.cu:136-140).
        await loadContainer(ctx, newt, resultPairs, resultCount, false, false, NEWT_STAGES);
        return;
    }

    // Non-empty newt: sort+dedup the new results, then merge+unique with the
    // existing newt (join.cu:160-225). Union of two sorted deduped sets.
    const tmp = emptyContainer();
    await loadContainer(ctx, tmp, resultPairs, resultCount, false, false, NEWT_STAGES);
    if (tmp.count === 0) {
        freeContainer(tmp);
        return;
    }
    const union = await setUnionPacked(
        ctx, newt.tuples, newt.count, tmp.tuples!, tmp.count, 'join:merge',
    );
    freeContainer(tmp);
    freeContainer(newt);
    newt.tuples = union.pairs;
    newt.count = union.count;
}

export class RelationalJoin {
    constructor(
        public innerRel: Relation,
        public innerVer: Version,
        public outerRel: Relation,
        public outerVer: Version,
        public outputRel: Relation,
        public proj: JoinProjName,
    ) {}

    async execute(ctx: Ctx): Promise<void> {
        const inner = resolve(this.innerRel, this.innerVer);
        const outer = resolve(this.outerRel, this.outerVer);
        // gdlog early-outs (join.cu:38-45). gdlog also zeroes
        // outer->tuple_counts here; we deliberately do not replicate that
        // side effect (documented deviation — it would clobber a live delta).
        if (!outer.tuples || outer.count === 0) return;
        if (!inner.tuples || inner.count === 0) return;
        if (!inner.mapKey) {
            throw new Error(`join inner ${this.innerRel.name}/${this.innerVer} has no index`);
        }

        const device = ctx.device;

        // Work is submitted in bounded outer-range slices so one GPU packet
        // stays under the Windows TDR watchdog (~2s on display GPUs; observed
        // DXGI_ERROR_DEVICE_HUNG on linux dataset without slicing). CUDA
        // compute GPUs have no such per-packet ceiling. Documented deviation.
        const TDR_SLICE = 1 << 20;

        // Phase 1: per-outer-tuple match counts (get_join_result_size).
        // CPU brackets (incl. submit/wait/readback) mirror gdlog's cudaEvent
        // bracket semantics so the CPU column is wall-per-stage.
        let tCpu = performance.now();
        const counts = ctx.createU32Buffer(outer.count, 'join counts');
        const params = ctx.uniformU32s([outer.count, inner.count, inner.mapSize], 'join params');
        {
            for (let s = 0; s < outer.count; s += TDR_SLICE) {
                const sliceUniform = ctx.uniformU32s([s], 'join slice');
                const encoder = device.createCommandEncoder();
                ctx.dispatch(encoder, ctx.joinCountPipeline, [
                    { binding: 0, buffer: outer.tuples },
                    { binding: 1, buffer: inner.tuples! },
                    { binding: 2, buffer: inner.mapKey! },
                    { binding: 3, buffer: inner.mapVal! },
                    { binding: 4, buffer: counts },
                    { binding: 5, buffer: params },
                    { binding: 6, buffer: sliceUniform },
                ], Math.min(TDR_SLICE, outer.count - s), 'join:compute-size', ctx.joinWg);
                await ctx.submitAndWait(encoder);
                sliceUniform.destroy();
            }
            ctx.timer?.addCpuMs('join:compute-size', performance.now() - tCpu);

            // reduce + exclusive scan (join.cu:76-106): offsets = scan(counts).
            tCpu = performance.now();
            const offsets = ctx.createU32Buffer(outer.count, 'join offsets');
            const encoder = device.createCommandEncoder();
            encoder.copyBufferToBuffer(counts, 0, offsets, 0, outer.count * 4);
            const scratch = ctx.scan.record(encoder, offsets, outer.count, ctx.timer, 'join:reduce-scan');
            await ctx.submitAndWait(encoder);
            scratch.forEach(b => b.destroy());

            // Total result rows readback (gdlog thrust::reduce → host, needed
            // for the output cudaMalloc; join.cu:77-88).
            const [lastOffset] = await ctx.readU32s(offsets, 1, (outer.count - 1) * 4);
            const [lastCount] = await ctx.readU32s(counts, 1, (outer.count - 1) * 4);
            const total = lastOffset + lastCount;
            ctx.timer?.addCpuMs('join:reduce-scan', performance.now() - tCpu);

            if (total === 0) {
                counts.destroy(); offsets.destroy(); params.destroy();
                return;
            }

            // Phase 2: materialise (get_join_result) — CHUNKED.
            // gdlog cudaMallocs the entire non-deduplicated result (observed
            // 6 GB on httpd); WebGPU's maxBufferSize (2 GB) forbids that, so
            // we materialise per outer-tuple range. CHUNK_ROWS is just under
            // 65535*256 so every per-chunk downstream dispatch (split/pack/
            // sort) stays within the 1D workgroup-count limit. Documented
            // migration deviation.
            const CHUNK_ROWS = 65535 * 256 - 256;
            const offsetAt = async (i: number): Promise<number> =>
                i >= outer.count ? total : (await ctx.readU32s(offsets, 1, i * 4))[0];

            let lo = 0;
            let baseOffset = 0;
            let fetchCpuMs = 0;
            while (lo < outer.count) {
                const tChunk = performance.now();
                let hi = outer.count;
                if (total - baseOffset > CHUNK_ROWS) {
                    // Largest hi with offsets[hi] - baseOffset <= CHUNK_ROWS
                    // (binary search over the GPU-resident offsets array).
                    let a = lo + 1, b = outer.count;
                    while (a < b) {
                        const mid = (a + b + 1) >> 1;
                        const v = await offsetAt(mid);
                        if (v - baseOffset <= CHUNK_ROWS) { a = mid; } else { b = mid - 1; }
                    }
                    hi = Math.max(a, lo + 1); // a single outer tuple may overflow the chunk target
                }
                const chunkEnd = await offsetAt(hi);
                const rows = chunkEnd - baseOffset;
                if (rows > 0) {
                    const result = ctx.createPairsBuffer(rows, 'join result chunk');
                    // TDR-sliced materialisation: chunk.y (base offset) stays
                    // constant, chunk.x advances per slice.
                    for (let s = lo; s < hi; s += TDR_SLICE) {
                        const chunkUniform = ctx.uniformU32s([s, baseOffset, hi], 'join chunk');
                        const encoder2 = device.createCommandEncoder();
                        ctx.dispatch(encoder2, ctx.joinResultPipelines.get(this.proj)!, [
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
                        await ctx.submitAndWait(encoder2);
                        chunkUniform.destroy();
                    }
                    // mergeIntoNewt self-reports (join:sort/unique/merge).
                    fetchCpuMs += performance.now() - tChunk;
                    await mergeIntoNewt(ctx, this.outputRel, result, rows);
                } else {
                    fetchCpuMs += performance.now() - tChunk;
                }
                lo = hi;
                baseOffset = chunkEnd;
            }
            ctx.timer?.addCpuMs('join:fetch-result', fetchCpuMs);
            counts.destroy(); offsets.destroy(); params.destroy();
        }
    }
}

export class RelationalCopy {
    /** FULL-source copies run exactly once (lie.cu:70-74). */
    copied = false;

    constructor(
        public srcRel: Relation,
        public srcVer: Version,
        public destRel: Relation,
        public proj: CopyProjName,
    ) {}

    async execute(ctx: Ctx): Promise<void> {
        const src = resolve(this.srcRel, this.srcVer);
        // copy.cu:24-27 zeroes dest newt count on empty src; in cspa each dest
        // newt is fed only by this op in the same phase, so skipping is
        // equivalent (documented deviation).
        if (!src.tuples || src.count === 0) return;

        const tCpu = performance.now();
        const out = ctx.createPairsBuffer(src.count, 'copy result');
        const count = ctx.uniformU32s([src.count], 'copy count');
        const encoder = ctx.device.createCommandEncoder();
        ctx.dispatch(encoder, ctx.copyProjectPipelines.get(this.proj)!, [
            { binding: 0, buffer: src.tuples },
            { binding: 1, buffer: out },
            { binding: 2, buffer: count },
        ], src.count, 'copy:project');
        await ctx.submitAndWait(encoder);
        ctx.timer?.addCpuMs('copy:project', performance.now() - tCpu);
        count.destroy();

        await mergeIntoNewt(ctx, this.destRel, out, src.count);
    }
}

export class RelationalACopy {
    constructor(
        public srcRel: Relation,
        public destRel: Relation,
        public proj: CopyProjName,
    ) {}

    async execute(ctx: Ctx): Promise<void> {
        const src = this.srcRel.newt;
        if (!src.tuples || src.count === 0) {
            // acopy.cu:19-23 frees the destination newt.
            freeContainer(this.destRel.newt);
            return;
        }

        const tCpu = performance.now();
        const out = ctx.createPairsBuffer(src.count, 'acopy result');
        const count = ctx.uniformU32s([src.count], 'acopy count');
        const encoder = ctx.device.createCommandEncoder();
        ctx.dispatch(encoder, ctx.copyProjectPipelines.get(this.proj)!, [
            { binding: 0, buffer: src.tuples },
            { binding: 1, buffer: out },
            { binding: 2, buffer: count },
        ], src.count, 'copy:project');
        await ctx.submitAndWait(encoder);
        ctx.timer?.addCpuMs('copy:project', performance.now() - tCpu);
        count.destroy();

        // acopy.cu:40-43: REPLACE dest newt; sort + dedup + build index.
        await loadContainer(ctx, this.destRel.newt, out, src.count, false, true, {
            sort: 'join:sort', dedup: 'join:unique', index: 'join:build-index',
        });
    }
}

export type RaOp = RelationalJoin | RelationalCopy | RelationalACopy;
