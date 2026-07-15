import split_pairs from './split_pairs.wgsl';
import { PerfTimer } from '../perf';

const MAXWORKGROUP = 65535;

/**
 * GPUSplit — dispatches split_pairs.wgsl to pull apart a `vec2<u32>`-packed
 * buffer into two separate `u32` arrays.
 *
 *   keyIndex = 0 → keys[i] = pairs[i].x, vals[i] = pairs[i].y
 *   keyIndex = 1 → keys[i] = pairs[i].y, vals[i] = pairs[i].x
 */
export class GPUSplit {
    private pipeline: GPUComputePipeline;
    private bindGroupLayout: GPUBindGroupLayout;
    private device: GPUDevice;
    /** Persistent params buffer for indirect-dispatch variant. keyIndex pre-stamped to 1
     *  (original TC pipeline usage); count is filled via copyBufferToBuffer. */
    private paramsIndirect: GPUBuffer;
    /** Second persistent params buffer for indirect variant with keyIndex=0 (used by
     *  the set-ops path to split packed (src,dst) pairs into keys=src, vals=dst
     *  matching the (src,dst) lex sort order). */
    private paramsIndirectKey0: GPUBuffer;

    constructor(device: GPUDevice) {
        this.device = device;
        this.bindGroupLayout = device.createBindGroupLayout({
            label: 'split_pairs bind group layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            ],
        });
        const pipelineLayout = device.createPipelineLayout({
            label: 'split_pairs pipeline layout',
            bindGroupLayouts: [this.bindGroupLayout],
        });
        const shaderModule = device.createShaderModule({
            label: 'split_pairs shader',
            code: split_pairs,
        });
        this.pipeline = device.createComputePipeline({
            label: 'split_pairs pipeline',
            layout: pipelineLayout,
            compute: { module: shaderModule, entryPoint: 'split_pairs' },
        });

        this.paramsIndirect = device.createBuffer({
            label: 'split_pairs params (indirect, persistent, keyIndex=1)',
            size: 8,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        // Stamp keyIndex=1 once. count is refreshed per call via copyBufferToBuffer.
        device.queue.writeBuffer(this.paramsIndirect, 4, new Uint32Array([1]));

        this.paramsIndirectKey0 = device.createBuffer({
            label: 'split_pairs params (indirect, persistent, keyIndex=0)',
            size: 8,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        // keyIndex=0 stays stamped; count is refreshed per call.
        device.queue.writeBuffer(this.paramsIndirectKey0, 4, new Uint32Array([0]));
    }

    /**
     * Records a split dispatch into `encoder`. Caller is responsible for submitting.
     * Returns the ephemeral uniform buffer so the caller can `.destroy()` it after
     * the submit completes.
     */
    recordSplit(
        encoder: GPUCommandEncoder,
        bufferPairs: GPUBuffer,
        bufferKeys: GPUBuffer,
        bufferVals: GPUBuffer,
        count: number,
        keyIndex: 0 | 1,
        timer?: PerfTimer,
        stageName?: string,
    ): GPUBuffer {
        const params = this.device.createBuffer({
            label: 'split_pairs params',
            size: 8,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(params, 0, new Uint32Array([count, keyIndex]));

        const bindGroup = this.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: bufferPairs } },
                { binding: 1, resource: { buffer: bufferKeys } },
                { binding: 2, resource: { buffer: bufferVals } },
                { binding: 3, resource: { buffer: params } },
            ],
        });

        const wgCount = Math.ceil(count / 256);
        const x = Math.min(wgCount, MAXWORKGROUP);
        const y = Math.ceil(wgCount / x);

        const pass = encoder.beginComputePass(timer?.beginPass(stageName ?? 'split') ?? {});
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(x, y);
        pass.end();

        return params;
    }

    /**
     * Tier-4 indirect-dispatch variant. Reads count from `countBuffer[0]` on GPU,
     * copies it into the persistent params buffer, and dispatches via `argsBuffer`.
     * keyIndex is fixed to 1 (the only value needed by the internal lex-sort pipeline).
     */
    recordSplitIndirect(
        encoder: GPUCommandEncoder,
        bufferPairs: GPUBuffer,
        bufferKeys: GPUBuffer,
        bufferVals: GPUBuffer,
        countBuffer: GPUBuffer,
        argsBuffer: GPUBuffer,
        timer?: PerfTimer,
        stageName?: string,
    ): void {
        // Refresh params.count (offset 0) from GPU-resident count; keyIndex stays 1.
        encoder.copyBufferToBuffer(countBuffer, 0, this.paramsIndirect, 0, 4);

        const bindGroup = this.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: bufferPairs } },
                { binding: 1, resource: { buffer: bufferKeys } },
                { binding: 2, resource: { buffer: bufferVals } },
                { binding: 3, resource: { buffer: this.paramsIndirect } },
            ],
        });

        const pass = encoder.beginComputePass(timer?.beginPass(stageName ?? 'split') ?? {});
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroupsIndirect(argsBuffer, 0);
        pass.end();
    }

    /**
     * Indirect-dispatch split with keyIndex=0 (keys = pairs[i].x, vals = pairs[i].y).
     * Used by the set-ops path to pull (src, dst) packed pairs apart while keeping
     * the (src, dst) lex sort order: caller gets keys = srcs, vals = dsts.
     */
    recordSplitIndirectKey0(
        encoder: GPUCommandEncoder,
        bufferPairs: GPUBuffer,
        bufferKeys: GPUBuffer,
        bufferVals: GPUBuffer,
        countBuffer: GPUBuffer,
        argsBuffer: GPUBuffer,
        timer?: PerfTimer,
        stageName?: string,
    ): void {
        encoder.copyBufferToBuffer(countBuffer, 0, this.paramsIndirectKey0, 0, 4);

        const bindGroup = this.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: bufferPairs } },
                { binding: 1, resource: { buffer: bufferKeys } },
                { binding: 2, resource: { buffer: bufferVals } },
                { binding: 3, resource: { buffer: this.paramsIndirectKey0 } },
            ],
        });

        const pass = encoder.beginComputePass(timer?.beginPass(stageName ?? 'split') ?? {});
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroupsIndirect(argsBuffer, 0);
        pass.end();
    }
}
