/**
 * V1 (indirect-dispatch) packed-pair set-operation recording.
 *
 * Unlike V0's runByKeyOp (submit → wait → read outSize → submit pack), the
 * whole split → set-op → pack chain is recorded into the caller's encoder:
 * the pack pass reads the output count from the GPU (indirect dispatch), so
 * no host round trip happens inside the operation. Either operand's size may
 * itself still live on the GPU (a size buffer from an earlier recorded pass)
 * — the split for that operand then also dispatches indirectly.
 *
 * The result buffer is allocated at CAPACITY (documented memory deviation,
 * see relation_v1.ts).
 */

import { CtxV1 } from './ctx_v1';

type ByKeyOp = {
    record(
        encoder: GPUCommandEncoder,
        aKeys: GPUBuffer, aValues: GPUBuffer, aSize: GPUBuffer,
        bKeys: GPUBuffer, bValues: GPUBuffer, bSize: GPUBuffer,
        outKeys: GPUBuffer, outValues: GPUBuffer, outSize: GPUBuffer,
        timer?: any, stageName?: string,
    ): void;
};

export interface RecordedSetOp {
    /** Capacity-sized packed result buffer (count in outSize[0] on GPU). */
    pairs: GPUBuffer;
    /** GPU-resident result count; readable at the caller's sync point.
     *  Destroyed by the caller. */
    outSize: GPUBuffer;
}

/** One operand: host-known count, or a GPU size buffer + host capacity bound. */
export type OperandSize = number | { sizeBuf: GPUBuffer; capacity: number };

function capOf(s: OperandSize): number {
    return typeof s === 'number' ? s : s.capacity;
}

export function recordSetOpPacked(
    ctx: CtxV1,
    encoder: GPUCommandEncoder,
    op: ByKeyOp,
    aPairs: GPUBuffer, aSize: OperandSize,
    bPairs: GPUBuffer, bSize: OperandSize,
    outCapacity: number,
    stage: string,
): RecordedSetOp {
    const aCap = Math.max(1, capOf(aSize));
    const bCap = Math.max(1, capOf(bSize));
    const aKeys = ctx.createU32Buffer(aCap, 'setop aKeys');
    const aVals = ctx.createU32Buffer(aCap, 'setop aVals');
    const bKeys = ctx.createU32Buffer(bCap, 'setop bKeys');
    const bVals = ctx.createU32Buffer(bCap, 'setop bVals');
    const outKeys = ctx.createU32Buffer(Math.max(1, outCapacity), 'setop outKeys');
    const outVals = ctx.createU32Buffer(Math.max(1, outCapacity), 'setop outVals');
    const outSize = ctx.createSizeBuffer('setop outSize', 0);

    const recordSplit = (pairs: GPUBuffer, keys: GPUBuffer, vals: GPUBuffer, size: OperandSize) => {
        if (typeof size === 'number') {
            const params = ctx.split.recordSplit(encoder, pairs, keys, vals, size, 0, ctx.timer, stage);
            ctx.deferDestroy(params);
            const sizeBuf = ctx.createSizeBuffer('setop size', size);
            return sizeBuf;
        }
        const args = ctx.createArgsBuffer('setop split args');
        ctx.argsWriter.recordSimpleArgs(encoder, size.sizeBuf, args);
        ctx.split.recordSplitIndirectKey0(encoder, pairs, keys, vals, size.sizeBuf, args, ctx.timer, stage);
        ctx.deferDestroy(args);
        return size.sizeBuf;
    };

    const aSizeBuf = recordSplit(aPairs, aKeys, aVals, aSize);
    const bSizeBuf = recordSplit(bPairs, bKeys, bVals, bSize);

    op.record(encoder, aKeys, aVals, aSizeBuf, bKeys, bVals, bSizeBuf,
        outKeys, outVals, outSize, ctx.timer, stage);

    // Pack the split-form result back to packed pairs, size known only on GPU.
    const packArgs = ctx.createArgsBuffer('setop pack args');
    ctx.argsWriter.recordSimpleArgs(encoder, outSize, packArgs);
    const pairs = ctx.createPairsBuffer(Math.max(1, outCapacity), 'setop result');
    ctx.pack.recordPackIndirect(encoder, outKeys, outVals, pairs, outSize, packArgs, ctx.timer, stage);

    for (const b of [aKeys, aVals, bKeys, bVals, outKeys, outVals, packArgs]) ctx.deferDestroy(b);
    if (typeof aSize === 'number') ctx.deferDestroy(aSizeBuf);
    if (typeof bSize === 'number') ctx.deferDestroy(bSizeBuf);

    return { pairs, outSize };
}

/**
 * Kernel-variant (?fused=1) of the merge-phase set difference newt − full:
 * split both operands, run the FUSED dedup+set-difference kernel (single
 * walk over newt, lex binary search of full per tuple — O(n·log m) instead
 * of the merge path's O(n+m) diagonal walk, a large win when newt ≪ full),
 * pack the survivors. Same contract as recordSetOpPacked with ctx.setDiff.
 */
export function recordFusedDiffPacked(
    ctx: CtxV1,
    encoder: GPUCommandEncoder,
    aPairs: GPUBuffer, aCount: number,
    bPairs: GPUBuffer, bCount: number,
    stage: string,
): RecordedSetOp {
    const aCap = Math.max(1, aCount);
    const bCap = Math.max(1, bCount);
    const aKeys = ctx.createU32Buffer(aCap, 'fused aKeys');
    const aVals = ctx.createU32Buffer(aCap, 'fused aVals');
    const bKeys = ctx.createU32Buffer(bCap, 'fused bKeys');
    const bVals = ctx.createU32Buffer(bCap, 'fused bVals');
    const outKeys = ctx.createU32Buffer(aCap, 'fused outKeys');
    const outVals = ctx.createU32Buffer(aCap, 'fused outVals');
    const aSize = ctx.createSizeBuffer('fused aSize', aCount);
    const bSize = ctx.createSizeBuffer('fused bSize', bCount);
    const outSize = ctx.createSizeBuffer('fused outSize', 0);

    ctx.deferDestroy(ctx.split.recordSplit(encoder, aPairs, aKeys, aVals, aCount, 0, ctx.timer, stage));
    if (bCount > 0) {
        ctx.deferDestroy(ctx.split.recordSplit(encoder, bPairs, bKeys, bVals, bCount, 0, ctx.timer, stage));
    }
    ctx.fusedDedupSetDiff.record(encoder, aKeys, aVals, aSize, bKeys, bVals, bSize,
        outKeys, outVals, outSize, ctx.timer, stage);

    const packArgs = ctx.createArgsBuffer('fused pack args');
    ctx.argsWriter.recordSimpleArgs(encoder, outSize, packArgs);
    const pairs = ctx.createPairsBuffer(aCap, 'fused diff result');
    ctx.pack.recordPackIndirect(encoder, outKeys, outVals, pairs, outSize, packArgs, ctx.timer, stage);

    for (const b of [aKeys, aVals, bKeys, bVals, outKeys, outVals, aSize, bSize, packArgs]) ctx.deferDestroy(b);
    return { pairs, outSize };
}
