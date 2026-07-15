import writeSortArgsShader from './write_sort_args.wgsl';
import writeArgsSimpleShader from './write_args_simple.wgsl';

/**
 * Tier-4: helper that records GPU-resident indirect-args computations into an encoder.
 *   - `recordSortArgs`: reads a count buffer, writes split/histo/scatter args + stamps sort uniform
 *   - `recordSimpleArgs`: reads a count buffer, writes (ceil(count/256), 1, 1) into one args buffer
 *
 * Both are single-workgroup, single-thread kernels — ~1 µs each.
 */
export class GPUArgsWriter {
    private device: GPUDevice;
    public sortArgsPipeline: GPUComputePipeline;
    public sortArgsLayout: GPUBindGroupLayout;
    public simpleArgsPipeline: GPUComputePipeline;
    public simpleArgsLayout: GPUBindGroupLayout;

    constructor(device: GPUDevice) {
        this.device = device;

        this.sortArgsLayout = device.createBindGroupLayout({
            label: 'write_sort_args bind group layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        this.sortArgsPipeline = device.createComputePipeline({
            label: 'write_sort_args pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.sortArgsLayout] }),
            compute: {
                module: device.createShaderModule({ code: writeSortArgsShader }),
                entryPoint: 'write_sort_args',
            },
        });

        this.simpleArgsLayout = device.createBindGroupLayout({
            label: 'write_args_simple bind group layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        this.simpleArgsPipeline = device.createComputePipeline({
            label: 'write_args_simple pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.simpleArgsLayout] }),
            compute: {
                module: device.createShaderModule({ code: writeArgsSimpleShader }),
                entryPoint: 'write_args_simple',
            },
        });
    }

    recordSortArgs(
        encoder: GPUCommandEncoder,
        countSrc: GPUBuffer,
        splitArgs: GPUBuffer,
        histoArgs: GPUBuffer,
        scatterArgs: GPUBuffer,
        sortUniform: GPUBuffer,
    ): void {
        const bindGroup = this.device.createBindGroup({
            layout: this.sortArgsLayout,
            entries: [
                { binding: 0, resource: { buffer: countSrc } },
                { binding: 1, resource: { buffer: splitArgs } },
                { binding: 2, resource: { buffer: histoArgs } },
                { binding: 3, resource: { buffer: scatterArgs } },
                { binding: 4, resource: { buffer: sortUniform } },
            ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.sortArgsPipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(1);
        pass.end();
    }

    recordSimpleArgs(
        encoder: GPUCommandEncoder,
        countSrc: GPUBuffer,
        argsDst: GPUBuffer,
    ): void {
        const bindGroup = this.device.createBindGroup({
            layout: this.simpleArgsLayout,
            entries: [
                { binding: 0, resource: { buffer: countSrc } },
                { binding: 1, resource: { buffer: argsDst } },
            ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.simpleArgsPipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(1);
        pass.end();
    }
}
