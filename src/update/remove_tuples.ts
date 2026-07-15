import remove_tuples from './remove_tuples.wgsl';
import insert_hash from './insert_hash.wgsl';
import { PerfTimer } from '../perf';

const MAXWORKGROUP = 65535;

export class GPURemover {
  removePipeline: GPUComputePipeline;
  insertHashPipeline: GPUComputePipeline;
  device: GPUDevice;
  removeBindGroupLayout: GPUBindGroupLayout;
  insertHashBindGroupLayout: GPUBindGroupLayout;
  private readbackSize: GPUBuffer;

  constructor(device: GPUDevice) {
    this.device = device;

    /* ---------------------- remove_tuples (probe) pipeline ---------------------- */
    // Same 8-binding layout as before for the probe kernel. The build pipeline
    // is no longer instantiated: Phase 5 maintains bufferHashFull incrementally
    // via the insert_hash kernel below.
    this.removeBindGroupLayout = device.createBindGroupLayout({
      label: 'remove tuples bind group layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // delta
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // delta_size
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // full (unused by probe)
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // full_size (unused by probe)
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // hash_table_full
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // hash_table_full_size
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // new_delta
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, // new_delta_size
      ],
    });

    const removePipelineLayout = device.createPipelineLayout({
      label: 'remove tuples pipeline layout',
      bindGroupLayouts: [this.removeBindGroupLayout],
    });

    const removeShader = device.createShaderModule({
      label: 'remove tuples shader',
      code: remove_tuples,
    });

    this.removePipeline = device.createComputePipeline({
      label: 'remove tuples pipeline',
      layout: removePipelineLayout,
      compute: { module: removeShader, entryPoint: 'remove_tuples' },
    });

    /* ------------------------- insert_hash pipeline -------------------------- */
    // Minimal 4-binding layout: (source, source_size, hash_table, hash_table_size).
    this.insertHashBindGroupLayout = device.createBindGroupLayout({
      label: 'insert_hash bind group layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // source
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // source_size
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },           // hash_table
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // hash_table_size
      ],
    });

    const insertHashPipelineLayout = device.createPipelineLayout({
      label: 'insert_hash pipeline layout',
      bindGroupLayouts: [this.insertHashBindGroupLayout],
    });

    const insertHashShader = device.createShaderModule({
      label: 'insert_hash shader',
      code: insert_hash,
    });

    this.insertHashPipeline = device.createComputePipeline({
      label: 'insert_hash pipeline',
      layout: insertHashPipelineLayout,
      compute: { module: insertHashShader, entryPoint: 'insert_hash' },
    });

    // Reusable 4-byte MAP_READ buffer to pull back newDeltaSize in the same
    // encoder as the probe/insert/copy.
    this.readbackSize = device.createBuffer({
      label: 'remove size readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  /**
   * Tier-4 indirect-dispatch variants — all record into an external encoder.
   */
  public recordRemoveProbeIndirect(
    encoder: GPUCommandEncoder,
    bufferDelta: GPUBuffer,
    bufferDeltaSize: GPUBuffer,
    bufferFull: GPUBuffer,
    bufferFullSize: GPUBuffer,
    bufferHashFull: GPUBuffer,
    bufferHashFullSize: GPUBuffer,
    bufferNewDelta: GPUBuffer,
    bufferNewDeltaSize: GPUBuffer,
    argsBuffer: GPUBuffer,
    timer?: PerfTimer,
    stageName?: string,
  ): void {
    const bindGroup = this.device.createBindGroup({
      layout: this.removeBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: bufferDelta } },
        { binding: 1, resource: { buffer: bufferDeltaSize } },
        { binding: 2, resource: { buffer: bufferFull } },
        { binding: 3, resource: { buffer: bufferFullSize } },
        { binding: 4, resource: { buffer: bufferHashFull } },
        { binding: 5, resource: { buffer: bufferHashFullSize } },
        { binding: 6, resource: { buffer: bufferNewDelta } },
        { binding: 7, resource: { buffer: bufferNewDeltaSize } },
      ],
    });
    this.recordRemoveProbeIndirectWithBG(encoder, bindGroup, argsBuffer, timer, stageName);
  }

  /** Tier-8 overload: caller provides pre-built bindGroup for the remove-probe pass. */
  public recordRemoveProbeIndirectWithBG(
    encoder: GPUCommandEncoder,
    bindGroup: GPUBindGroup,
    argsBuffer: GPUBuffer,
    timer?: PerfTimer,
    stageName?: string,
  ): void {
    const stage = stageName ?? 'remove.probe';
    const pass = encoder.beginComputePass(timer?.beginPass(stage) ?? {});
    pass.setPipeline(this.removePipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroupsIndirect(argsBuffer, 0);
    pass.end();
  }

  public recordInsertHashIndirect(
    encoder: GPUCommandEncoder,
    bufferSource: GPUBuffer,
    bufferSourceSize: GPUBuffer,
    bufferHashFull: GPUBuffer,
    bufferHashFullSize: GPUBuffer,
    argsBuffer: GPUBuffer,
    timer?: PerfTimer,
    stageName?: string,
  ): void {
    const bindGroup = this.device.createBindGroup({
      layout: this.insertHashBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: bufferSource } },
        { binding: 1, resource: { buffer: bufferSourceSize } },
        { binding: 2, resource: { buffer: bufferHashFull } },
        { binding: 3, resource: { buffer: bufferHashFullSize } },
      ],
    });
    this.recordInsertHashIndirectWithBG(encoder, bindGroup, argsBuffer, timer, stageName);
  }

  /** Tier-8 overload: caller provides pre-built bindGroup for the insertHash pass. */
  public recordInsertHashIndirectWithBG(
    encoder: GPUCommandEncoder,
    bindGroup: GPUBindGroup,
    argsBuffer: GPUBuffer,
    timer?: PerfTimer,
    stageName?: string,
  ): void {
    const stage = stageName ?? 'insertHash';
    const pass = encoder.beginComputePass(timer?.beginPass(stage) ?? {});
    pass.setPipeline(this.insertHashPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroupsIndirect(argsBuffer, 0);
    pass.end();
  }

  /**
   * Inserts `source[0..count)` into `bufferHashFull` via atomic CAS + linear probing.
   * `count` must be known to the caller so we can size the dispatch; it should equal
   * the value stored in `bufferSourceSize` (the shader reads the GPU-side value for
   * its own bounds check, so the dispatch just needs an upper bound).
   */
  public async insertHash(
    bufferSource: GPUBuffer,
    bufferSourceSize: GPUBuffer,
    bufferHashFull: GPUBuffer,
    bufferHashFullSize: GPUBuffer,
    count: number,
    timer?: PerfTimer,
    stageName?: string,
  ): Promise<void> {
    if (count === 0) return;
    const device = this.device;
    const stage = stageName ?? 'insertHash';

    const bindGroup = device.createBindGroup({
      layout: this.insertHashBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: bufferSource } },
        { binding: 1, resource: { buffer: bufferSourceSize } },
        { binding: 2, resource: { buffer: bufferHashFull } },
        { binding: 3, resource: { buffer: bufferHashFullSize } },
      ],
    });

    const wgCount = Math.ceil(count / 256);
    const x = Math.min(wgCount, MAXWORKGROUP);
    const y = Math.ceil(wgCount / x);

    const encoder = device.createCommandEncoder({ label: `insertHash(${stage})` });
    const pass = encoder.beginComputePass(timer?.beginPass(stage) ?? {});
    pass.setPipeline(this.insertHashPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(x, y);
    pass.end();
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  /**
   * Probe `bufferDelta` against a pre-populated `bufferHashFull`, producing
   *   bufferNewDelta = bufferDelta \ hash_table
   * then insert bufferNewDelta into the hash table (Phase 5 invariant) and
   * copy bufferNewDelta back into bufferDelta. All four GPU operations —
   * probe dispatch, insertHash dispatch, copy, size readback — are recorded
   * into a **single command encoder** submitted once (Tier-1 optimization).
   *
   * Requires caller to supply `deltaSize` (the pre-probe count): this avoids
   * an internal readSize encoder. The insertHash dispatch is over-dispatched
   * with deltaSize/256 workgroups (kernel has `if(start >= source_size) return;`
   * so excess threads are no-ops). The copyBufferToBuffer uses `deltaSize * 8`
   * bytes as an upper bound; tail stale bytes are bounded out by the new
   * delta_size downstream readers see.
   *
   * `bufferFull` / `bufferFullSize` parameters are retained for API symmetry
   * but are no longer read by this method.
   */
  public async remove(
    bufferDelta: GPUBuffer,
    bufferDeltaSize: GPUBuffer,
    bufferFull: GPUBuffer,
    bufferFullSize: GPUBuffer,
    bufferHashFull: GPUBuffer,
    bufferHashFullSize: GPUBuffer,
    bufferNewDelta: GPUBuffer,
    bufferNewDeltaSize: GPUBuffer,
    deltaSize: number,
    timer?: PerfTimer,
    stageName?: string,
  ): Promise<number> {
    const device = this.device;
    const stage = stageName ?? 'remove';

    if (deltaSize === 0) {
      device.queue.writeBuffer(bufferNewDeltaSize, 0, new Uint32Array([0]));
      device.queue.writeBuffer(bufferDeltaSize,    0, new Uint32Array([0]));
      return 0;
    }

    // Reset newDeltaSize on the queue — visible to the next submit.
    device.queue.writeBuffer(bufferNewDeltaSize, 0, new Uint32Array([0]));

    const removeBindGroup = device.createBindGroup({
      layout: this.removeBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: bufferDelta } },
        { binding: 1, resource: { buffer: bufferDeltaSize } },
        { binding: 2, resource: { buffer: bufferFull } },
        { binding: 3, resource: { buffer: bufferFullSize } },
        { binding: 4, resource: { buffer: bufferHashFull } },
        { binding: 5, resource: { buffer: bufferHashFullSize } },
        { binding: 6, resource: { buffer: bufferNewDelta } },
        { binding: 7, resource: { buffer: bufferNewDeltaSize } },
      ],
    });

    const insertBindGroup = device.createBindGroup({
      layout: this.insertHashBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: bufferNewDelta } },
        { binding: 1, resource: { buffer: bufferNewDeltaSize } },
        { binding: 2, resource: { buffer: bufferHashFull } },
        { binding: 3, resource: { buffer: bufferHashFullSize } },
      ],
    });

    const wgCount = Math.max(1, Math.ceil(deltaSize / 256));
    const wgX = Math.min(wgCount, MAXWORKGROUP);
    const wgY = Math.ceil(wgCount / wgX);

    const encoder = device.createCommandEncoder({ label: `remove(${stage}) combined` });

    // (1) Probe: writes bufferNewDelta[0..newDeltaSize) and bufferNewDeltaSize.
    const probePass = encoder.beginComputePass(timer?.beginPass(stage) ?? {});
    probePass.setPipeline(this.removePipeline);
    probePass.setBindGroup(0, removeBindGroup);
    probePass.dispatchWorkgroups(wgX, wgY);
    probePass.end();

    // (2) Insert newDelta into the persistent hash table. Over-dispatched to
    // deltaSize/256 workgroups; the kernel's `if (start >= source_size)` guard
    // (source_size is bufferNewDeltaSize, now set by probe) makes extras no-ops.
    const insertPass = encoder.beginComputePass(timer?.beginPass(stage) ?? {});
    insertPass.setPipeline(this.insertHashPipeline);
    insertPass.setBindGroup(0, insertBindGroup);
    insertPass.dispatchWorkgroups(wgX, wgY);
    insertPass.end();

    // (3) Copy bufferNewDelta → bufferDelta. Over-copy up to deltaSize*8 bytes
    // (upper bound on newDeltaSize*8). Downstream reads are bounded by the new
    // delta_size we write below, so stale tail is never observed.
    encoder.copyBufferToBuffer(bufferNewDelta, 0, bufferDelta, 0, deltaSize * 8);

    // (4) Fold the size readback into the same encoder.
    encoder.copyBufferToBuffer(bufferNewDeltaSize, 0, this.readbackSize, 0, 4);

    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();

    await this.readbackSize.mapAsync(GPUMapMode.READ);
    const newDeltaSize = new Uint32Array(this.readbackSize.getMappedRange().slice(0))[0];
    this.readbackSize.unmap();

    // Stamp the GPU-side delta_size so the remove_tuples kernel sees the right
    // bound next iteration. (Kernel-facing value only; our CPU bookkeeping is
    // the authoritative newDeltaSize we just read.)
    device.queue.writeBuffer(bufferDeltaSize, 0, new Uint32Array([newDeltaSize]));

    return newDeltaSize;
  }
}
