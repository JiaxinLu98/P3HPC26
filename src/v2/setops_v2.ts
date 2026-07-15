/**
 * V2 set-op recording: fully GPU-sized and ALLOCATION-FREE.
 *
 * Differences vs setops_v1:
 *  - splits go through the ctx-level SHARED scratch (sized by the host
 *    capacity policy at the iteration boundary) and the pack writes into a
 *    CALLER-OWNED buffer (a persistent double buffer) — recording a set-op
 *    allocates nothing but 4-16 byte uniforms. This keeps the CPU-ahead
 *    recording window from piling up transient pool-sized buffers that the
 *    GPU has not released yet.
 *  - `outSizeBuf` lets the result count land in a persistent relation
 *    count buffer (may alias the A size: ops stage operand sizes before
 *    clearing outSize).
 *  - `guardCap` clamps the operand sizes the op consumes (setop_guard),
 *    raising the overflow flag instead of writing out of bounds.
 */

import { CtxV2 } from './ctx_v2';
import { OperandSize } from '../v1/setops_v1';

type ByKeyOp = {
    record(
        encoder: GPUCommandEncoder,
        aKeys: GPUBuffer, aValues: GPUBuffer, aSize: GPUBuffer,
        bKeys: GPUBuffer, bValues: GPUBuffer, bSize: GPUBuffer,
        outKeys: GPUBuffer, outValues: GPUBuffer, outSize: GPUBuffer,
        timer?: any, stageName?: string,
    ): void;
};

export interface RecordedSetOpV2 {
    /** GPU-resident result count (caller-owned iff outSizeBuf was given). */
    outSize: GPUBuffer;
    /** True when outSize is a fresh buffer the caller must destroy. */
    ownsOutSize: boolean;
}

function capOf(s: OperandSize): number {
    return typeof s === 'number' ? s : s.capacity;
}

export function recordSetOpPackedV2(
    ctx: CtxV2,
    encoder: GPUCommandEncoder,
    op: ByKeyOp,
    aPairs: GPUBuffer, aSize: OperandSize,
    bPairs: GPUBuffer, bSize: OperandSize,
    outPairs: GPUBuffer, outCapacity: number,
    stage: string,
    opts: { guardCap?: number; outSizeBuf?: GPUBuffer } = {},
): RecordedSetOpV2 {
    const sc = ctx.setopScratch;
    if (capOf(aSize) > sc.aCap || capOf(bSize) > sc.bCap || outCapacity > sc.outCap) {
        throw new Error(
            `set-op scratch too small: need a=${capOf(aSize)}/${sc.aCap} ` +
            `b=${capOf(bSize)}/${sc.bCap} out=${outCapacity}/${sc.outCap} (capacity-policy bug)`);
    }
    const outSize = opts.outSizeBuf ?? ctx.createSizeBuffer('setop outSize', 0);

    // Splits into the shared scratch (raw sizes; scratch is capacity-sized).
    const recordSplit = (pairs: GPUBuffer, keys: GPUBuffer, vals: GPUBuffer, size: OperandSize): GPUBuffer => {
        if (typeof size === 'number') {
            if (size > 0) {
                // (recordSplit's 2D dispatch math NaNs on count 0 — and a
                // 0-element split is a no-op anyway.)
                const params = ctx.split.recordSplit(encoder, pairs, keys, vals, size, 0, ctx.timer, stage);
                ctx.deferDestroy(params);
            }
            const sizeBuf = ctx.createSizeBuffer('setop size', size);
            ctx.deferDestroy(sizeBuf);
            return sizeBuf;
        }
        const args = ctx.createArgsBuffer('setop split args');
        ctx.argsWriter.recordSimpleArgs(encoder, size.sizeBuf, args);
        ctx.split.recordSplitIndirectKey0(encoder, pairs, keys, vals, size.sizeBuf, args, ctx.timer, stage);
        ctx.deferDestroy(args);
        return size.sizeBuf;
    };
    const aSizeBuf = recordSplit(aPairs, sc.aKeys, sc.aVals, aSize);
    const bSizeBuf = recordSplit(bPairs, sc.bKeys, sc.bVals, bSize);

    let opASize = aSizeBuf;
    let opBSize = bSizeBuf;
    if (opts.guardCap !== undefined) {
        const capU = ctx.uniformU32s([opts.guardCap], 'setop guard cap');
        ctx.dispatch(encoder, ctx.setopGuardPipeline, [
            { binding: 0, buffer: aSizeBuf },
            { binding: 1, buffer: bSizeBuf },
            { binding: 2, buffer: capU },
            { binding: 3, buffer: ctx.aClampBuf },
            { binding: 4, buffer: ctx.bClampBuf },
            { binding: 5, buffer: ctx.flagsBuf },
        ], 1, stage);
        ctx.deferDestroy(capU);
        opASize = ctx.aClampBuf;
        opBSize = ctx.bClampBuf;
    }

    op.record(encoder, sc.aKeys, sc.aVals, opASize, sc.bKeys, sc.bVals, opBSize,
        sc.outKeys, sc.outVals, outSize, ctx.timer, stage);

    // Pack the result into the caller's persistent buffer.
    const packArgs = ctx.createArgsBuffer('setop pack args');
    ctx.argsWriter.recordSimpleArgs(encoder, outSize, packArgs);
    ctx.pack.recordPackIndirect(encoder, sc.outKeys, sc.outVals, outPairs, outSize, packArgs, ctx.timer, stage);
    ctx.deferDestroy(packArgs);

    return { outSize, ownsOutSize: !opts.outSizeBuf };
}
