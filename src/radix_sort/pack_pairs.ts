import pack_pairs from './pack_pairs.wgsl';
import { PerfTimer } from '../perf';

const MAXWORKGROUP = 65535;

/**
 * GPUPack — dispatches pack_pairs.wgsl to pack two separate `u32` arrays back
 * into a `vec2<u32>`-packed buffer:  pairs[i] = (xs[i], ys[i]).
 */
export class GPUPack {
    private pipeline: GPUComputePipeline;
    private bindGroupLayout: GPUBindGroupLayout;
    private device: GPUDevice;
    private paramsIndirect: GPUBuffer;

    constructor(device: GPUDevice) {
        this.device = device;
        this.bindGroupLayout = device.createBindGroupLayout({
            label: 'pack_pairs bind group layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            ],
        });
        const pipelineLayout = device.createPipelineLayout({
            label: 'pack_pairs pipeline layout',
            bindGroupLayouts: [this.bindGroupLayout],
        });
        const shaderModule = device.createShaderModule({
            label: 'pack_pairs shader',
            code: pack_pairs,
        });
        this.pipeline = device.createComputePipeline({
            label: 'pack_pairs pipeline',
            layout: pipelineLayout,
            compute: { module: shaderModule, entryPoint: 'pack_pairs' },
        });

        this.paramsIndirect = device.createBuffer({
            label: 'pack_pairs params (indirect, persistent)',
            size: 4,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
    }

    /**
     * Records a pack dispatch into `encoder`. Caller submits.
     * Returns the ephemeral uniform buffer for the caller to `.destroy()`.
     */
    recordPack(
        encoder: GPUCommandEncoder,
        bufferXs: GPUBuffer,
        bufferYs: GPUBuffer,
        bufferPairs: GPUBuffer,
        count: number,
        timer?: PerfTimer,
        stageName?: string,
    ): GPUBuffer {
        const params = this.device.createBuffer({
            label: 'pack_pairs params',
            size: 4,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(params, 0, new Uint32Array([count]));

        const bindGroup = this.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: bufferXs } },
                { binding: 1, resource: { buffer: bufferYs } },
                { binding: 2, resource: { buffer: bufferPairs } },
                { binding: 3, resource: { buffer: params } },
            ],
        });

        const wgCount = Math.ceil(count / 256);
        const x = Math.min(wgCount, MAXWORKGROUP);
        const y = Math.ceil(wgCount / x);

        const pass = encoder.beginComputePass(timer?.beginPass(stageName ?? 'pack') ?? {});
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(x, y);
        pass.end();

        return params;
    }

    /**
     * Tier-4 indirect-dispatch variant: count comes from `countBuffer[0]` on GPU.
     */
    recordPackIndirect(
        encoder: GPUCommandEncoder,
        bufferXs: GPUBuffer,
        bufferYs: GPUBuffer,
        bufferPairs: GPUBuffer,
        countBuffer: GPUBuffer,
        argsBuffer: GPUBuffer,
        timer?: PerfTimer,
        stageName?: string,
    ): void {
        encoder.copyBufferToBuffer(countBuffer, 0, this.paramsIndirect, 0, 4);

        const bindGroup = this.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: bufferXs } },
                { binding: 1, resource: { buffer: bufferYs } },
                { binding: 2, resource: { buffer: bufferPairs } },
                { binding: 3, resource: { buffer: this.paramsIndirect } },
            ],
        });

        const pass = encoder.beginComputePass(timer?.beginPass(stageName ?? 'pack') ?? {});
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroupsIndirect(argsBuffer, 0);
        pass.end();
    }
}
