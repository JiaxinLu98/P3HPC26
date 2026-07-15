import { GPUSorter, SortBuffers } from './sort';
import { GPUSplit } from './split';
import { GPUPack } from './pack_pairs';
import { PerfTimer } from '../perf';

/**
 * Records the full GPU lex-sort pipeline into `encoder` **without** submitting.
 * Caller is responsible for submitting and, after the submit completes, calling
 * the returned `cleanup()` to destroy the per-call sort buffers.
 *
 * Pipeline (all on GPU, same encoder):
 *   split_pairs(keyIndex=1)  : bufferPairs → sb1.keys (y), sb1.values (x)
 *   radix sort sb1            : sort stable by y
 *   copy                      : sb1.values → sb2.keys (x),  sb1.keys → sb2.values (y)
 *   radix sort sb2            : sort stable by x (y ordering preserved within equal x → lex)
 *   pack_pairs                : (sb2.keys, sb2.values) → bufferPairs
 */
export function recordGPULexSort(
    encoder: GPUCommandEncoder,
    device: GPUDevice,
    sorter: GPUSorter,
    split: GPUSplit,
    pack: GPUPack,
    bufferPairs: GPUBuffer,
    count: number,
    timer?: PerfTimer,
    stageName: string = 'gpuLexSort',
): { cleanup: () => void } {
    if (count === 0) return { cleanup: () => { /* nothing allocated */ } };

    const sb1 = sorter.createSortBuffers(count);
    const sb2 = sorter.createSortBuffers(count);

    const splitParams = split.recordSplit(
        encoder, bufferPairs, sb1.keys, sb1.values, count, 1, timer, stageName,
    );

    // First sort: by y (sb1.keys). After numPasses passes, data lives in
    // either A-buffers (even) or B-buffers (odd) — read via finalKeysAfterSort.
    sorter.sort(encoder, device.queue, sb1, count, timer, stageName);

    // Swap keys/values into sb2 so the second sort sees (keys=x, values=y).
    const keyByteSize = count * Uint32Array.BYTES_PER_ELEMENT;
    const sb1FinalKeys = sb1.finalKeysAfterSort(sorter.numPasses);
    const sb1FinalValues = sb1.finalValuesAfterSort(sorter.numPasses);
    encoder.copyBufferToBuffer(sb1FinalValues, 0, sb2.keys, 0, keyByteSize);
    encoder.copyBufferToBuffer(sb1FinalKeys, 0, sb2.values, 0, keyByteSize);

    // Second sort: by x (sb2.keys). Stable → lex (x, y) order.
    sorter.sort(encoder, device.queue, sb2, count, timer, stageName);

    // After 2nd sort, sorted x lives in finalKeysAfterSort and y in finalValuesAfterSort.
    const sb2FinalKeys = sb2.finalKeysAfterSort(sorter.numPasses);
    const sb2FinalValues = sb2.finalValuesAfterSort(sorter.numPasses);
    const packParams = pack.recordPack(
        encoder, sb2FinalKeys, sb2FinalValues, bufferPairs, count, timer, stageName,
    );

    return {
        cleanup() {
            splitParams.destroy();
            packParams.destroy();
            sb1.destroy();
            sb2.destroy();
        },
    };
}

/**
 * GPU-resident lexicographic sort of a `vec2<u32>`-packed buffer in place.
 * Self-contained wrapper — creates its own encoder, submits, awaits, cleans up.
 */
export async function GPULexSort(
    device: GPUDevice,
    sorter: GPUSorter,
    split: GPUSplit,
    pack: GPUPack,
    bufferPairs: GPUBuffer,
    count: number,
    timer?: PerfTimer,
    stageName: string = 'gpuLexSort',
): Promise<void> {
    if (count === 0) return;
    const encoder = device.createCommandEncoder({ label: `GPULexSort(${stageName})` });
    const { cleanup } = recordGPULexSort(
        encoder, device, sorter, split, pack, bufferPairs, count, timer, stageName,
    );
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    cleanup();
}

/**
 * Tier-4 indirect-dispatch variant of the lex-sort pipeline.
 *
 * Uses a caller-provided `SortBuffers` (pre-allocated at MAX_SORT_SIZE) for the
 * single sort-buffer set; the 2nd radix pass is done via the **swapped
 * bindGroup** on the same physical buffers (no key↔value copy).
 *
 * Caller must have already run `argsWriter.recordSortArgs(encoder, countBuffer,
 * splitArgs, histoArgs, scatterArgs, sortBuffers.uniformBuffer)` EARLIER in the
 * same encoder, so the uniform buffer is stamped and all indirect args are ready.
 *
 * Pipeline inside encoder:
 *   split_pairs   (indirect: splitArgs)   : bufferPairs → sb.keys (y), sb.values (x)
 *   radix sort #1 (indirect)               : sort by y, result in sb.keys (y-sorted), sb.values (x in y-order)
 *   radix sort #2 (indirect, swapped BG)  : sort by x (on sb.values), result in sb.values (sorted x), sb.keys (y in x-order)
 *   pack_pairs    (indirect: splitArgs)   : (xs=sb.values, ys=sb.keys) → bufferPairs
 */
export function recordGPULexSortIndirect(
    encoder: GPUCommandEncoder,
    sorter: GPUSorter,
    split: GPUSplit,
    pack: GPUPack,
    sortBuffers: SortBuffers,
    bufferPairs: GPUBuffer,
    countBuffer: GPUBuffer,
    splitArgs: GPUBuffer,
    histoArgs: GPUBuffer,
    scatterArgs: GPUBuffer,
    timer?: PerfTimer,
    stageName: string = 'gpuLexSort',
): void {
    // Split pairs → sb.keys (y), sb.values (x)
    split.recordSplitIndirect(
        encoder, bufferPairs, sortBuffers.keys, sortBuffers.values,
        countBuffer, splitArgs, timer, stageName,
    );

    // First sort (by y) using normal bindGroup.
    sorter.sortIndirect(encoder, sortBuffers.bindGroup, histoArgs, scatterArgs, timer, stageName);

    // Second sort (by x). Pick the swapped bindgroup matching numPasses parity:
    //   even (32-bit, 4 passes) → bindGroupSwapped (reads payloadA, payload_a=keysA)
    //   odd  (24-bit, 3 passes) → bindGroupSwappedOdd (reads payloadB, payload_a=keysB)
    // In both cases the final data after the swapped sort lands in payloadA + keysA,
    // so pack reads sortBuffers.values + sortBuffers.keys uniformly below.
    sorter.sortIndirect(encoder, sortBuffers.swappedBindGroupFor(sorter.numPasses), histoArgs, scatterArgs, timer, stageName);

    // Pack: after the swapped sort, sb.values (= payloadA) holds sorted x and
    // sb.keys (= keysA) holds y in x-order. So (xs=sb.values, ys=sb.keys)
    // recombines to lex-sorted pairs.
    pack.recordPackIndirect(
        encoder, sortBuffers.values, sortBuffers.keys, bufferPairs,
        countBuffer, splitArgs, timer, stageName,
    );
}

/**
 * Phase C: in-place lex-sort variant that **skips the leading split and the
 * trailing pack**. Caller must have already deposited the unsorted data into
 * the sort buffers in split form:
 *   - sortBuffers.keys     (i.e. sb.keysA)    holds the SECONDARY key (e.g. dst)
 *   - sortBuffers.values   (i.e. sb.payloadA) holds the PRIMARY   key (e.g. src)
 *
 * After this function returns, the lex-sorted result is in:
 *   - sortBuffers.values  (= payloadA) = sorted PRIMARY key (src)
 *   - sortBuffers.keys    (= keysA)    = SECONDARY key (dst) in primary-order
 *
 * Final data ALWAYS lands in (payloadA, keysA) regardless of numPasses parity:
 * the swappedBindGroupOdd is designed so that numPasses=3's even/odd/even
 * pattern still ends in payloadA/keysA (see the bindGroupSwappedOdd comment in
 * sort.ts). Do NOT use finalValuesAfterSort/Keys to read the output of this
 * function — those are for SINGLE (non-lex) sort and return (payloadB, keysB)
 * for numPasses=3, which is Pass-1 intermediate state.
 *
 * Saves 4 dispatches per call (split args + split kernel + pack args + pack kernel)
 * vs `recordGPULexSortIndirect`. Used when the surrounding pipeline keeps
 * keys/values split throughout (Phase C).
 */
export function recordGPULexSortIndirectInPlace(
    encoder: GPUCommandEncoder,
    sorter: GPUSorter,
    sortBuffers: SortBuffers,
    histoArgs: GPUBuffer,
    scatterArgs: GPUBuffer,
    timer?: PerfTimer,
    stageName: string = 'gpuLexSort',
): void {
    // Inputs are already in sb.keys (secondary) + sb.values (primary). No split.

    // First sort: by sb.keys (secondary key, e.g. dst)
    sorter.sortIndirect(encoder, sortBuffers.bindGroup, histoArgs, scatterArgs, timer, stageName);

    // Second sort: by sb.values (primary key) using parity-aware swapped bindgroup.
    sorter.sortIndirect(encoder, sortBuffers.swappedBindGroupFor(sorter.numPasses), histoArgs, scatterArgs, timer, stageName);

    // No pack — caller reads sorted output via sortBuffers.values (= payloadA, sorted
    // primary) and sortBuffers.keys (= keysA, secondary in primary-order). Always
    // A-side regardless of numPasses parity (see header comment for why).
}
