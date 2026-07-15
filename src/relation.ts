/**
 * WebGPU counterparts of gdlog's GHashRelContainer and Relation
 * (relation.cuh / relation.cu), faithful-version semantics.
 *
 * Representation deviation (documented): gdlog stores a flat raw_data array
 * plus a sorted array of tuple POINTERS; storage buffers have no pointers, so
 * the container holds the packed vec2<u32> tuples themselves in lex order.
 * The sorted-run + hash-index-to-run-start structure is preserved exactly.
 */

import { Ctx, LOAD_FACTOR } from './ctx';
import { GPULexSort } from './radix_sort/gpu_lex_sort';

export interface GRelContainer {
    tuples: GPUBuffer | null;
    count: number;
    mapKey: GPUBuffer | null;
    mapVal: GPUBuffer | null;
    mapSize: number;
}

export function emptyContainer(): GRelContainer {
    return { tuples: null, count: 0, mapKey: null, mapVal: null, mapSize: 0 };
}

export function freeContainer(cont: GRelContainer): void {
    cont.tuples?.destroy();
    cont.mapKey?.destroy();
    cont.mapVal?.destroy();
    cont.tuples = null;
    cont.mapKey = null;
    cont.mapVal = null;
    cont.count = 0;
    cont.mapSize = 0;
}

/** gdlog Relation (relation.cuh): FULL / DELTA / NEWT + flags. */
export class Relation {
    name: string;
    full: GRelContainer = emptyContainer();
    delta: GRelContainer = emptyContainer();
    newt: GRelContainer = emptyContainer();
    /** cspa.cu sets index_flag=false for value_alias and tmp relations. */
    indexFlag = true;
    tmpFlag = false;

    constructor(name: string) {
        this.name = name;
    }
}

/** Records init_index + build_index for `cont` into `encoder`. */
export function recordBuildIndex(
    ctx: Ctx,
    encoder: GPUCommandEncoder,
    cont: GRelContainer,
    stage: string,
): void {
    cont.mapKey?.destroy();
    cont.mapVal?.destroy();
    cont.mapSize = Math.ceil(cont.count / LOAD_FACTOR);
    cont.mapKey = ctx.createU32Buffer(cont.mapSize, 'index map keys');
    cont.mapVal = ctx.createU32Buffer(cont.mapSize, 'index map vals');
    const mapSizeUniform = ctx.uniformU32s([cont.mapSize], 'init_index map_size');
    ctx.dispatch(encoder, ctx.initIndexPipeline, [
        { binding: 0, buffer: cont.mapKey },
        { binding: 1, buffer: cont.mapVal },
        { binding: 2, buffer: mapSizeUniform },
    ], cont.mapSize, stage);
    const buildParams = ctx.uniformU32s([cont.count, cont.mapSize], 'build_index params');
    ctx.dispatch(encoder, ctx.buildIndexPipeline, [
        { binding: 0, buffer: cont.tuples! },
        { binding: 1, buffer: cont.mapKey },
        { binding: 2, buffer: cont.mapVal },
        { binding: 3, buffer: buildParams },
    ], cont.count, stage);
}

/**
 * Faithful port of gdlog load_relation_container (relation.cu:523).
 * Takes ownership of `pairs` (GPU-resident packed tuples).
 *  - sortedFlag=false → lex sort + dedup (thrust::sort + thrust::unique path)
 *  - buildIndexFlag   → open-addressing index build
 * Stage names feed the join_detail-compatible timing breakdown.
 */
export async function loadContainer(
    ctx: Ctx,
    cont: GRelContainer,
    pairs: GPUBuffer,
    count: number,
    sortedFlag: boolean,
    buildIndexFlag: boolean,
    stages: { sort: string; dedup: string; index: string },
): Promise<void> {
    const old = { ...cont };
    cont.tuples = pairs;
    cont.count = count;
    cont.mapKey = null;
    cont.mapVal = null;
    cont.mapSize = 0;
    if (old.tuples && old.tuples !== pairs) old.tuples.destroy();
    old.mapKey?.destroy();
    old.mapVal?.destroy();

    if (count === 0) {
        return;
    }

    if (!sortedFlag) {
        // Sort (per-op sort-buffer allocation mirrors gdlog's per-op thrust temp allocs).
        // CPU brackets (submit + wait + readback) mirror gdlog's cudaEvent
        // brackets, so the CPU column is wall-per-stage, comparable to CUDA.
        let t0 = performance.now();
        await GPULexSort(ctx.device, ctx.sorter, ctx.split, ctx.pack, pairs, count, ctx.timer, stages.sort);
        ctx.timer?.addCpuMs(stages.sort, performance.now() - t0);

        // Dedup (thrust::unique equivalent, order-preserving).
        t0 = performance.now();
        const deduped = ctx.createPairsBuffer(count, 'dedup out');
        const inSize = ctx.createSizeBuffer('dedup in size', count);
        const outSize = ctx.createSizeBuffer('dedup out size', 0);
        const encoder = ctx.device.createCommandEncoder();
        ctx.dedup.record(encoder, pairs, inSize, deduped, outSize, ctx.timer, stages.dedup);
        await ctx.submitAndWait(encoder);
        const [dedupCount] = await ctx.readU32s(outSize, 1);
        ctx.timer?.addCpuMs(stages.dedup, performance.now() - t0);
        inSize.destroy();
        outSize.destroy();
        pairs.destroy();
        cont.tuples = deduped;
        cont.count = dedupCount;
    }

    if (buildIndexFlag && cont.count > 0) {
        const t0 = performance.now();
        const encoder = ctx.device.createCommandEncoder();
        recordBuildIndex(ctx, encoder, cont, stages.index);
        await ctx.submitAndWait(encoder);
        ctx.timer?.addCpuMs(stages.index, performance.now() - t0);
    }
}

/** Deep-copies `src` into `dst` (gdlog copy_relation_container, used to seed
 *  delta = full at the start of fixpoint_loop, lie.cu:56). */
export async function copyContainer(
    ctx: Ctx,
    dst: GRelContainer,
    src: GRelContainer,
    stage: string,
): Promise<void> {
    freeContainer(dst);
    if (!src.tuples || src.count === 0) {
        return;
    }
    const pairs = ctx.createPairsBuffer(src.count, 'container copy');
    const encoder = ctx.device.createCommandEncoder();
    encoder.copyBufferToBuffer(src.tuples, 0, pairs, 0, src.count * 8);
    ctx.device.queue.submit([encoder.finish()]);
    await loadContainer(ctx, dst, pairs, src.count, true, true, {
        sort: stage, dedup: stage, index: stage,
    });
}
