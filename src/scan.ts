/**
 * Multi-level exclusive prefix sum (Blelloch) over a u32 buffer, in place.
 * Faithful stand-in for gdlog's thrust::exclusive_scan (join.cu:100).
 *
 * Wraps prefix_sum.wgsl (reduce_downsweep + add_block_sums). Each
 * reduce_downsweep workgroup scans 512 elements and emits its block total;
 * totals are scanned recursively, then added back down. Host-known sizes,
 * host ceil-div dispatch — the faithful-version control-flow discipline.
 */

import prefixSumShader from './kernels/prefix_sum.wgsl';
import { PerfTimer } from './perf';

const ITEMS_PER_WG = 512;

export class GPUScan {
    private device: GPUDevice;
    private reducePipeline: GPUComputePipeline;
    private addPipeline: GPUComputePipeline;

    constructor(device: GPUDevice) {
        this.device = device;
        const module = device.createShaderModule({ code: prefixSumShader });
        this.reducePipeline = device.createComputePipeline({
            label: 'scan reduce_downsweep',
            layout: 'auto',
            compute: { module, entryPoint: 'reduce_downsweep' },
        });
        this.addPipeline = device.createComputePipeline({
            label: 'scan add_block_sums',
            layout: 'auto',
            compute: { module, entryPoint: 'add_block_sums' },
        });
    }

    /**
     * Records an in-place exclusive scan of `data[0..count)` into `encoder`.
     * Returns scratch buffers that the caller must destroy after submission.
     */
    record(
        encoder: GPUCommandEncoder,
        data: GPUBuffer,
        count: number,
        timer?: PerfTimer,
        stage: string = 'scan',
    ): GPUBuffer[] {
        const scratch: GPUBuffer[] = [];
        this.recordLevel(encoder, data, count, scratch, timer, stage);
        return scratch;
    }

    private recordLevel(
        encoder: GPUCommandEncoder,
        data: GPUBuffer,
        count: number,
        scratch: GPUBuffer[],
        timer?: PerfTimer,
        stage: string = 'scan',
    ): void {
        const device = this.device;
        const blocks = Math.max(1, Math.ceil(count / ITEMS_PER_WG));

        const countBuf = device.createBuffer({
            label: 'scan count',
            size: 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(countBuf, 0, new Uint32Array([count]));
        scratch.push(countBuf);

        const sums = device.createBuffer({
            label: 'scan block sums',
            size: Math.max(4, blocks * 4),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        scratch.push(sums);

        const bindGroup = (pipeline: GPUComputePipeline) => device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 9, resource: { buffer: countBuf } },
                { binding: 12, resource: { buffer: data } },
                { binding: 17, resource: { buffer: sums } },
            ],
        });

        {
            const pass = encoder.beginComputePass(timer?.beginPass(stage) ?? {});
            pass.setPipeline(this.reducePipeline);
            pass.setBindGroup(0, bindGroup(this.reducePipeline));
            pass.dispatchWorkgroups(Math.min(blocks, 65535), Math.ceil(blocks / 65535));
            pass.end();
        }

        if (blocks > 1) {
            // Scan the block totals, then add them back down.
            this.recordLevel(encoder, sums, blocks, scratch, timer, stage);
            const pass = encoder.beginComputePass(timer?.beginPass(stage) ?? {});
            pass.setPipeline(this.addPipeline);
            pass.setBindGroup(0, bindGroup(this.addPipeline));
            pass.dispatchWorkgroups(Math.min(blocks, 65535), Math.ceil(blocks / 65535));
            pass.end();
        }
    }
}
