import append_to_full from './append_to_full.wgsl';
import { PerfTimer } from '../perf';

/**
 * GPU-side append kernel: appends `bufferNewDelta[0..bufferNewDeltaSize]` to
 * `bufferFull` starting at offset `bufferFullSize`, then atomically updates
 * `bufferFullSize += bufferNewDeltaSize`.
 *
 * Replaces the previous CPU-driven `encoder.copyBufferToBuffer(bufferDelta → bufferFull[tail])`
 * pattern, which required the CPU to know the copy size. With this kernel, the size
 * lives entirely on GPU, enabling batched submits across multiple fixpoint iterations
 * without a CPU-side readback between them.
 *
 * Caller must `encoder.copyBufferToBuffer(bufferFullSize → dst_base, 0, 0, 4)` BEFORE
 * dispatching this kernel, so threads see the pre-append offset consistently.
 */
export class GPUAppendToFull {
  pipeline: GPUComputePipeline;
  bindGroupLayout: GPUBindGroupLayout;
  device: GPUDevice;

  constructor(device: GPUDevice) {
    this.device = device;
    this.bindGroupLayout = device.createBindGroupLayout({
      label: 'append_to_full bind group layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // src
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // src_size
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },           // dst
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },           // dst_size
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // dst_base
      ],
    });

    const pipelineLayout = device.createPipelineLayout({
      label: 'append_to_full pipeline layout',
      bindGroupLayouts: [this.bindGroupLayout],
    });

    const shader = device.createShaderModule({
      label: 'append_to_full shader',
      code: append_to_full,
    });

    this.pipeline = device.createComputePipeline({
      label: 'append_to_full pipeline',
      layout: pipelineLayout,
      compute: { module: shader, entryPoint: 'append' },
    });
  }

  /**
   * Record an indirect-dispatch append into `encoder`. Caller must have already
   * recorded `encoder.copyBufferToBuffer(bufferFullSize → bufferDstBase, ...)` to
   * capture the pre-append offset.
   */
  public recordAppendIndirect(
    encoder: GPUCommandEncoder,
    bufferSrc: GPUBuffer,
    bufferSrcSize: GPUBuffer,
    bufferDst: GPUBuffer,
    bufferDstSize: GPUBuffer,
    bufferDstBase: GPUBuffer,
    argsBuffer: GPUBuffer,
    timer?: PerfTimer,
    stageName?: string,
  ): void {
    const bindGroup = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: bufferSrc } },
        { binding: 1, resource: { buffer: bufferSrcSize } },
        { binding: 2, resource: { buffer: bufferDst } },
        { binding: 3, resource: { buffer: bufferDstSize } },
        { binding: 4, resource: { buffer: bufferDstBase } },
      ],
    });
    this.recordAppendIndirectWithBG(encoder, bindGroup, argsBuffer, timer, stageName);
  }

  /** Tier-8 overload: caller provides pre-built bindGroup for the append pass. */
  public recordAppendIndirectWithBG(
    encoder: GPUCommandEncoder,
    bindGroup: GPUBindGroup,
    argsBuffer: GPUBuffer,
    timer?: PerfTimer,
    stageName?: string,
  ): void {
    const stage = stageName ?? 'append';
    const pass = encoder.beginComputePass(timer?.beginPass(stage) ?? {});
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroupsIndirect(argsBuffer, 0);
    pass.end();
  }
}
