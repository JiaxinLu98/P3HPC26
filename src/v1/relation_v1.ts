/**
 * V1 (indirect-dispatch) container operations.
 *
 * Same container semantics as relation.ts, but the sort → dedup → index
 * chain is RECORDED into a caller-owned encoder with GPU-resident sizes:
 * the post-dedup count never comes back to the host mid-chain; the index
 * map size is derived on GPU (index_meta.wgsl) and the init/build passes
 * dispatch indirectly. The caller submits once and reads the final count
 * at its own sync point.
 *
 * Memory deviation vs V0 (documented): output and map buffers are allocated
 * at a host-known CAPACITY bound (dedup output <= input count; map size <=
 * mapSizeV1(capacity)) instead of the exact GPU-computed size, because
 * buffer allocation is host-side only in WebGPU. gdlog cudaMallocs exact
 * sizes after a device synchronise — that synchronise is precisely what V1
 * removes.
 */

import { CtxV1 } from './ctx_v1';
import { GRelContainer } from '../relation';
import { recordGPULexSort } from '../radix_sort/gpu_lex_sort';

/** Integer form of gdlog's 0.8 load factor: ceil(count / 0.8) computed as
 *  (count*5 + 3) >> 2 — must stay bit-identical to index_meta.wgsl. */
export function mapSizeV1(count: number): number {
    return count === 0 ? 0 : Math.floor((count * 5 + 3) / 4);
}

/**
 * Records init_index + build_index over `cont.tuples` where the tuple count
 * lives in `countSrc[0]` (+ addend) on the GPU. Map buffers are allocated at
 * mapSizeV1(capacityCount). After the caller's sync point, it must set
 * cont.count and cont.mapSize = mapSizeV1(count) from the read-back count so
 * the host mirror matches the GPU-built map.
 */
export function recordBuildIndexMeta(
    ctx: CtxV1,
    encoder: GPUCommandEncoder,
    cont: GRelContainer,
    countSrc: GPUBuffer,
    addend: number,
    capacityCount: number,
    stage: string,
): void {
    ctx.deferDestroy(cont.mapKey);
    ctx.deferDestroy(cont.mapVal);
    const capMap = Math.max(1, mapSizeV1(Math.max(capacityCount, 1)));
    cont.mapKey = ctx.createU32Buffer(capMap, 'index map keys');
    cont.mapVal = ctx.createU32Buffer(capMap, 'index map vals');

    const meta = ctx.createU32Buffer(2, 'index meta');
    const addendU = ctx.uniformU32s([addend], 'index meta addend');
    const initArgs = ctx.createArgsBuffer('init_index args');
    const buildArgs = ctx.createArgsBuffer('build_index args');

    ctx.dispatch(encoder, ctx.indexMetaPipeline, [
        { binding: 0, buffer: countSrc },
        { binding: 1, buffer: addendU },
        { binding: 2, buffer: meta },
        { binding: 3, buffer: initArgs },
        { binding: 4, buffer: buildArgs },
    ], 1, stage);
    ctx.dispatchIndirect(encoder, ctx.initIndexMetaPipeline, [
        { binding: 0, buffer: cont.mapKey },
        { binding: 1, buffer: cont.mapVal },
        { binding: 2, buffer: meta },
    ], initArgs, stage);
    ctx.dispatchIndirect(encoder, ctx.buildIndexMetaPipeline, [
        { binding: 0, buffer: cont.tuples! },
        { binding: 1, buffer: cont.mapKey },
        { binding: 2, buffer: cont.mapVal },
        { binding: 3, buffer: meta },
    ], buildArgs, stage);

    for (const b of [meta, addendU, initArgs, buildArgs]) ctx.deferDestroy(b);
}

/**
 * V1 load_relation_container for UNSORTED input: records lex-sort + dedup
 * (+ optional meta-driven index build) into `encoder`, takes ownership of
 * `pairs`, and returns the GPU buffer holding the post-dedup count.
 *
 * The caller must, after submitting and reading the count back:
 *   cont.count = count; if (buildIndex) cont.mapSize = mapSizeV1(count).
 */
export function recordLoadContainer(
    ctx: CtxV1,
    encoder: GPUCommandEncoder,
    cont: GRelContainer,
    pairs: GPUBuffer,
    count: number,
    buildIndexFlag: boolean,
    stages: { sort: string; dedup: string; index: string },
): GPUBuffer {
    const old = { ...cont };
    if (old.tuples && old.tuples !== pairs) ctx.deferDestroy(old.tuples);
    ctx.deferDestroy(old.mapKey);
    ctx.deferDestroy(old.mapVal);
    cont.mapKey = null;
    cont.mapVal = null;
    cont.mapSize = 0;

    // In-place lex sort (recorded, not submitted; per-call sort buffers are
    // destroyed at the caller's sync point).
    const { cleanup } = recordGPULexSort(
        encoder, ctx.device, ctx.sorter, ctx.split, ctx.pack, pairs, count, ctx.timer, stages.sort,
    );
    ctx.deferCleanup(cleanup);

    // Dedup into a capacity-sized output; count stays on GPU.
    const deduped = ctx.createPairsBuffer(count, 'dedup out');
    const inSize = ctx.createSizeBuffer('dedup in size', count);
    const outSize = ctx.createSizeBuffer('dedup out size', 0);
    ctx.dedup.record(encoder, pairs, inSize, deduped, outSize, ctx.timer, stages.dedup);
    ctx.deferDestroy(pairs);
    ctx.deferDestroy(inSize);

    cont.tuples = deduped;
    cont.count = -1; // unknown until the caller's readback

    if (buildIndexFlag) {
        recordBuildIndexMeta(ctx, encoder, cont, outSize, 0, count, stages.index);
    }
    return outSize;
}
