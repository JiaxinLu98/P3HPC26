/**
 * GPUDedupOrdered — order-preserving dedup of a sorted bufferNewT into
 * bufferDelta, designed for the set-ops path.
 *
 * Replaces the two-pass `mark_valid + write_valid` (atomicAdd-based, output
 * order is non-deterministic) with a single-pass decoupled-lookback scan
 * that scatters valid tuples in input order. The set-ops path's merge-path
 * `setDifference` requires strict lex-sorted unique inputs, so without an
 * order-preserving dedup we'd have to follow up with a full lex sort
 * (the `setOps.sortDelta` workaround that this class eliminates).
 *
 * Inputs / outputs:
 *   bufferNewT (sorted, packed (src, dst))                    → input
 *   bufferNewTSize (u32, UNIFORM-bindable)                    → input count
 *   bufferDelta (packed, will receive unique tuples in order) → output
 *   bufferDeltaSize (u32, atomic-writable)                    → output count
 *
 * One internal buffer:
 *   bufferState — `maxNumWg × 4 bytes` for decoupled-lookback flags. Cleared
 *                 before each call.
 *
 * Required pre-state: bufferDeltaSize must be cleared to 0 before record()
 * (the existing `recordOneIter` already does this in stage 4).
 */

import update_delta_ordered from './update_delta_ordered.wgsl';
import dedup_ordered_args from './dedup_ordered_args.wgsl';
import { PerfTimer } from '../perf';

const NV = 256 * 12; // = 3072, must match the shader's NT * VT

export class GPUDedupOrdered {
    private device: GPUDevice;
    private maxNumWg: number;

    public dedupPipeline: GPUComputePipeline;
    public dedupLayout: GPUBindGroupLayout;

    private argsPipeline: GPUComputePipeline;
    private argsLayout: GPUBindGroupLayout;

    /** Cleared each call; sized for ceil(maxCount / NV) workgroups. */
    private bufferState: GPUBuffer;
    /** Internal indirect-dispatch args (wgX, wgY, 1). */
    private bufferArgs: GPUBuffer;
    /** Internal staging that holds bufferNewTSize as a UNIFORM-bindable u32. */
    private bufferCountUniform: GPUBuffer;

    /**
     * @param device GPUDevice.
     * @param maxCount upper bound on bufferNewTSize across any record() call.
     *                 Used to size bufferState (so dispatch never exceeds it).
     */
    constructor(device: GPUDevice, maxCount: number) {
        this.device = device;
        this.maxNumWg = Math.max(1, Math.ceil(maxCount / NV));

        // ---- Dedup pipeline ----
        this.dedupLayout = device.createBindGroupLayout({
            label: 'GPUDedupOrdered dedup layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // newT
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },            // newT_size (u32)
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // delta
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // delta_size
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // state
            ],
        });
        this.dedupPipeline = device.createComputePipeline({
            label: 'GPUDedupOrdered dedup pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.dedupLayout] }),
            compute: {
                module: device.createShaderModule({ code: update_delta_ordered }),
                entryPoint: 'dedup_ordered',
            },
        });

        // ---- Args writer pipeline ----
        this.argsLayout = device.createBindGroupLayout({
            label: 'GPUDedupOrdered args layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // count_src
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // args
            ],
        });
        this.argsPipeline = device.createComputePipeline({
            label: 'GPUDedupOrdered args pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.argsLayout] }),
            compute: {
                module: device.createShaderModule({ code: dedup_ordered_args }),
                entryPoint: 'write_dedup_ordered_args',
            },
        });

        // ---- Internal scratch ----
        const u = GPUBufferUsage;
        this.bufferState = device.createBuffer({
            label: 'GPUDedupOrdered state',
            size: this.maxNumWg * 4,
            usage: u.STORAGE | u.COPY_DST,
        });
        this.bufferArgs = device.createBuffer({
            label: 'GPUDedupOrdered indirect args',
            size: 12,
            usage: u.STORAGE | u.INDIRECT,
        });
        this.bufferCountUniform = device.createBuffer({
            label: 'GPUDedupOrdered count uniform staging',
            size: 4,
            usage: u.UNIFORM | u.COPY_DST | u.COPY_SRC,
        });
    }

    /**
     * Records the dedup into `encoder`. Input bufferNewT is consumed in
     * lex order; output bufferDelta receives unique tuples in lex order;
     * bufferDeltaSize is atomic-written with the unique count by the last WG.
     *
     * Caller-buffer usage flags:
     *   bufferNewT:      STORAGE
     *   bufferNewTSize:  COPY_SRC (we copy it into an internal uniform)
     *   bufferDelta:     STORAGE
     *   bufferDeltaSize: STORAGE | COPY_DST (caller pre-clears in the encoder)
     */
    record(
        encoder: GPUCommandEncoder,
        bufferNewT: GPUBuffer,
        bufferNewTSize: GPUBuffer,
        bufferDelta: GPUBuffer,
        bufferDeltaSize: GPUBuffer,
        timer?: PerfTimer,
        stageName?: string,
    ): void {
        const device = this.device;
        const stage = stageName ?? 'dedup';

        // 1. Stage bufferNewTSize into our internal uniform buffer (we can't
        //    rely on caller's size having UNIFORM usage flag).
        encoder.copyBufferToBuffer(bufferNewTSize, 0, this.bufferCountUniform, 0, 4);

        // 2. Clear state (atomic flags) — required for decoupled-lookback correctness.
        encoder.clearBuffer(this.bufferState, 0, this.maxNumWg * 4);

        // 3. Args kernel: count → (wgX, wgY, 1).
        const argsBindGroup = device.createBindGroup({
            layout: this.argsLayout,
            entries: [
                { binding: 0, resource: { buffer: bufferNewTSize } },
                { binding: 1, resource: { buffer: this.bufferArgs } },
            ],
        });
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.argsPipeline);
            pass.setBindGroup(0, argsBindGroup);
            pass.dispatchWorkgroups(1);
            pass.end();
        }

        // 4. Dedup kernel (indirect dispatch).
        const dedupBindGroup = device.createBindGroup({
            layout: this.dedupLayout,
            entries: [
                { binding: 0, resource: { buffer: bufferNewT } },
                { binding: 1, resource: { buffer: this.bufferCountUniform } },
                { binding: 2, resource: { buffer: bufferDelta } },
                { binding: 3, resource: { buffer: bufferDeltaSize } },
                { binding: 4, resource: { buffer: this.bufferState } },
            ],
        });
        {
            const pass = encoder.beginComputePass(timer?.beginPass(stage));
            pass.setPipeline(this.dedupPipeline);
            pass.setBindGroup(0, dedupBindGroup);
            pass.dispatchWorkgroupsIndirect(this.bufferArgs, 0);
            pass.end();
        }
    }

    destroy(): void {
        this.bufferState.destroy();
        this.bufferArgs.destroy();
        this.bufferCountUniform.destroy();
    }
}
