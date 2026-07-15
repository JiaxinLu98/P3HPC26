/**
 * Packed-pair adapters over the split-form (key,value) set operations.
 *
 * The faithful port keeps containers in gdlog's packed layout; the by-key
 * set-op kernels (thrust::merge / thrust::unique / thrust::set_difference
 * equivalents) operate on split u32 arrays, so each call splits its operands
 * and packs the result. Both inputs must be lex-sorted (and, for
 * merge-disjoint, disjoint) — the same preconditions thrust requires.
 */

import { Ctx } from './ctx';

export interface PackedResult {
    pairs: GPUBuffer;
    count: number;
}

type ByKeyOp = {
    record(
        encoder: GPUCommandEncoder,
        aKeys: GPUBuffer, aValues: GPUBuffer, aSize: GPUBuffer,
        bKeys: GPUBuffer, bValues: GPUBuffer, bSize: GPUBuffer,
        outKeys: GPUBuffer, outValues: GPUBuffer, outSize: GPUBuffer,
        timer?: any, stageName?: string,
    ): void;
};

async function runByKeyOp(
    ctx: Ctx,
    op: ByKeyOp,
    aPairs: GPUBuffer, aCount: number,
    bPairs: GPUBuffer, bCount: number,
    outCapacity: number,
    stage: string,
): Promise<PackedResult> {
    const device = ctx.device;
    const tCpu0 = performance.now();
    const aKeys = ctx.createU32Buffer(aCount, 'setop aKeys');
    const aVals = ctx.createU32Buffer(aCount, 'setop aVals');
    const bKeys = ctx.createU32Buffer(bCount, 'setop bKeys');
    const bVals = ctx.createU32Buffer(bCount, 'setop bVals');
    const outKeys = ctx.createU32Buffer(outCapacity, 'setop outKeys');
    const outVals = ctx.createU32Buffer(outCapacity, 'setop outVals');
    const aSize = ctx.createSizeBuffer('setop aSize', aCount);
    const bSize = ctx.createSizeBuffer('setop bSize', bCount);
    const outSize = ctx.createSizeBuffer('setop outSize', 0);

    const encoder = device.createCommandEncoder();
    const scratch: GPUBuffer[] = [];
    // keyIndex=0: keys[i] = pairs[i].x, vals[i] = pairs[i].y
    scratch.push(ctx.split.recordSplit(encoder, aPairs, aKeys, aVals, aCount, 0, ctx.timer, stage));
    scratch.push(ctx.split.recordSplit(encoder, bPairs, bKeys, bVals, bCount, 0, ctx.timer, stage));
    op.record(encoder, aKeys, aVals, aSize, bKeys, bVals, bSize, outKeys, outVals, outSize, ctx.timer, stage);
    await ctx.submitAndWait(encoder);

    const [count] = await ctx.readU32s(outSize, 1);
    const pairs = ctx.createPairsBuffer(count, 'setop result');
    if (count > 0) {
        const packEncoder = device.createCommandEncoder();
        scratch.push(ctx.pack.recordPack(packEncoder, outKeys, outVals, pairs, count, ctx.timer, stage));
        await ctx.submitAndWait(packEncoder);
    }

    for (const b of [aKeys, aVals, bKeys, bVals, outKeys, outVals, aSize, bSize, outSize, ...scratch]) {
        b.destroy();
    }
    ctx.timer?.addCpuMs(stage, performance.now() - tCpu0);
    return { pairs, count };
}

/** thrust::set_difference equivalent: A \ B (lie.cu:131, newt − full). */
export function setDifferencePacked(
    ctx: Ctx,
    aPairs: GPUBuffer, aCount: number,
    bPairs: GPUBuffer, bCount: number,
    stage: string,
): Promise<PackedResult> {
    return runByKeyOp(ctx, ctx.setDiff, aPairs, aCount, bPairs, bCount, Math.max(1, aCount), stage);
}

/** thrust::merge + thrust::unique equivalent: A ∪ B of two sorted deduped sets
 *  (join.cu:181-195 / copy.cu:63-72, merging results into newt). */
export function setUnionPacked(
    ctx: Ctx,
    aPairs: GPUBuffer, aCount: number,
    bPairs: GPUBuffer, bCount: number,
    stage: string,
): Promise<PackedResult> {
    return runByKeyOp(ctx, ctx.setUnion, aPairs, aCount, bPairs, bCount, Math.max(1, aCount + bCount), stage);
}

/** thrust::merge equivalent for DISJOINT sorted sets (flush_delta,
 *  relation.cu:484, full ⊎ delta). */
export function mergeDisjointPacked(
    ctx: Ctx,
    aPairs: GPUBuffer, aCount: number,
    bPairs: GPUBuffer, bCount: number,
    stage: string,
): Promise<PackedResult> {
    return runByKeyOp(ctx, ctx.mergeDisjoint, aPairs, aCount, bPairs, bCount, Math.max(1, aCount + bCount), stage);
}
