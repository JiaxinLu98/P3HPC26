import update_delta from './update_delta_new.wgsl';
import { PerfTimer } from '../perf';

const MAXWORKGROUP = 65535;

export class GPUDedup {
  markValidPipeline: GPUComputePipeline;
  writeValidPipeline: GPUComputePipeline;
  device: GPUDevice;
  bindGroupLayout: GPUBindGroupLayout;
  private readbackSize: GPUBuffer;

  constructor(device: GPUDevice) {
    this.device = device;
    this.bindGroupLayout = device.createBindGroupLayout({
      label: 'update delta bind group layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // delta
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // delta_size
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // newT
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // newT_size
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // valid_flags
      ]
    });

    const pipelineLayout = device.createPipelineLayout({
      label: 'update delta pipeline layout',
      bindGroupLayouts: [this.bindGroupLayout]
    });

    const shader = this.device.createShaderModule({
      label: 'update delta shader',
      code: update_delta,
    });

    this.markValidPipeline = device.createComputePipeline({
      label: 'mark valid elements pipeline',
      layout: pipelineLayout,
      compute: { module: shader, entryPoint: 'mark_valid_elements' },
    });

    this.writeValidPipeline = device.createComputePipeline({
      label: 'write valid elements pipeline',
      layout: pipelineLayout,
      compute: { module: shader, entryPoint: 'write_valid_elements' },
    });

    // Reusable 4-byte MAP_READ buffer to pull back the post-dedup delta size.
    this.readbackSize = device.createBuffer({
      label: 'dedup size readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  /**
   * Dedup newT in-place and compact valid elements into bufferDelta.
   *
   * Tier-1 optimization: caller supplies `newTSize` (already known from
   * `join.getJoinResultSize`), so we no longer do an internal readback for
   * the input size. The output size (new delta_size) is read back in the
   * same encoder as the compute passes — one submit/await total.
   */

  /**
   * Tier-4 indirect-dispatch variant. Caller pre-resets bufferDeltaSize to 0,
   * supplies an argsBuffer with (ceil(count/256), 1, 1). Records into `encoder`,
   * does NOT submit.
   */
  public recordDedupIndirect(
    encoder: GPUCommandEncoder,
    bufferDelta: GPUBuffer,
    bufferDeltaSize: GPUBuffer,
    bufferNewT: GPUBuffer,
    bufferNewTSize: GPUBuffer,
    bufferValid: GPUBuffer,
    argsBuffer: GPUBuffer,
    timer?: PerfTimer,
    stageName?: string,
  ): void {
    const bindGroup = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: bufferDelta } },
        { binding: 1, resource: { buffer: bufferDeltaSize } },
        { binding: 2, resource: { buffer: bufferNewT } },
        { binding: 3, resource: { buffer: bufferNewTSize } },
        { binding: 4, resource: { buffer: bufferValid } },
      ],
    });
    this.recordDedupIndirectWithBG(encoder, bindGroup, argsBuffer, timer, stageName);
  }

  /**
   * Tier-8 overload: caller provides a pre-built bindGroup (keyed on swap
   * state). Eliminates the per-iter createBindGroup cost for the hot path.
   * Caller is responsible for binding the correct layout
   * (`this.bindGroupLayout`) and the correct physical delta/newDelta buffers.
   */
  public recordDedupIndirectWithBG(
    encoder: GPUCommandEncoder,
    bindGroup: GPUBindGroup,
    argsBuffer: GPUBuffer,
    timer?: PerfTimer,
    stageName?: string,
  ): void {
    const stage = stageName ?? 'dedup';

    const pass1 = encoder.beginComputePass(timer?.beginPass(stage) ?? {});
    pass1.setPipeline(this.markValidPipeline);
    pass1.setBindGroup(0, bindGroup);
    pass1.dispatchWorkgroupsIndirect(argsBuffer, 0);
    pass1.end();

    const pass2 = encoder.beginComputePass(timer?.beginPass(stage) ?? {});
    pass2.setPipeline(this.writeValidPipeline);
    pass2.setBindGroup(0, bindGroup);
    pass2.dispatchWorkgroupsIndirect(argsBuffer, 0);
    pass2.end();
  }

  public async dedup(
    bufferDelta: GPUBuffer,
    bufferDeltaSize: GPUBuffer,
    bufferNewT: GPUBuffer,
    bufferNewTSize: GPUBuffer,
    bufferValid: GPUBuffer,
    newTSize: number,
    timer?: PerfTimer,
    stageName?: string,
  ): Promise<number> {
    const device = this.device;
    const stage = stageName ?? 'dedup';

    const bindGroup = device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: bufferDelta } },
        { binding: 1, resource: { buffer: bufferDeltaSize } },
        { binding: 2, resource: { buffer: bufferNewT } },
        { binding: 3, resource: { buffer: bufferNewTSize } },
        { binding: 4, resource: { buffer: bufferValid } },
      ]
    });

    const workGroupUpdate = Math.max(1, Math.ceil((newTSize + 1) / 256));
    const updateGroupX = Math.min(workGroupUpdate, MAXWORKGROUP);
    const updateGroupY = Math.ceil(workGroupUpdate / updateGroupX);

    // Reset delta size. No need to clear bufferDelta contents: write_valid_elements
    // writes via atomicAdd starting from 0, and downstream consumers only read
    // bufferDelta[0..delta_size), so stale tail bytes are never observed.
    device.queue.writeBuffer(bufferDeltaSize, 0, new Uint32Array([0]));

    const commandEncoder = device.createCommandEncoder();
    const pass1 = commandEncoder.beginComputePass(timer?.beginPass(stage) ?? {});
    pass1.setPipeline(this.markValidPipeline);
    pass1.setBindGroup(0, bindGroup);
    pass1.dispatchWorkgroups(updateGroupX, updateGroupY);
    pass1.end();

    const pass2 = commandEncoder.beginComputePass(timer?.beginPass(stage) ?? {});
    pass2.setPipeline(this.writeValidPipeline);
    pass2.setBindGroup(0, bindGroup);
    pass2.dispatchWorkgroups(updateGroupX, updateGroupY);
    pass2.end();

    // Same-encoder readback of the final delta_size.
    commandEncoder.copyBufferToBuffer(bufferDeltaSize, 0, this.readbackSize, 0, 4);

    device.queue.submit([commandEncoder.finish()]);
    await device.queue.onSubmittedWorkDone();

    await this.readbackSize.mapAsync(GPUMapMode.READ);
    const newDeltaSize = new Uint32Array(this.readbackSize.getMappedRange().slice(0))[0];
    this.readbackSize.unmap();
    return newDeltaSize;
  }
}
