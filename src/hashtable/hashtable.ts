import hash_table from './hash_table.wgsl';
import { readSize } from '../utils';

const LOAD_FACTOR = 0.6;

export class GPUHashTableBuilder {
  buildHashTablePipeline: GPUComputePipeline;
  device: GPUDevice;
  bindGroupLayout: GPUBindGroupLayout;

  constructor(device: GPUDevice) {
    this.device = device;
    this.bindGroupLayout = device.createBindGroupLayout({
      label: 'hashtable bind group layout',
      entries: [
        {
          // newGraph
          binding: 0, 
          visibility: GPUShaderStage.COMPUTE, 
          buffer: {type: "storage"}
        },
        {
          // newGraphSize
          binding: 1, 
          visibility: GPUShaderStage.COMPUTE, 
          buffer: {type: "storage"}
        },
        {
          // r
          binding: 2, 
          visibility: GPUShaderStage.COMPUTE, 
          buffer: {type: "storage"}
        },
        {
          // r_size
          binding: 3, 
          visibility: GPUShaderStage.COMPUTE, 
          buffer: {type: "read-only-storage"}
        },
      ]
    });

    const pipelineLayout = device.createPipelineLayout({
      label: 'hashtable pipeline layout',
      bindGroupLayouts: [this.bindGroupLayout]
    });

    const shader_code = `${hash_table}`;
    const shader = device.createShaderModule({
      label: 'hashtable shader',
      code: shader_code
    });

    this.buildHashTablePipeline = device.createComputePipeline({
      label: 'build hash table pipeline',
      layout: pipelineLayout,
      compute: {
        module: shader,
        entryPoint: 'build_hash_table'
      }
    });
  }

  public async buildHashTable(bufferNewGraph: GPUBuffer, bufferNewGraphSize: GPUBuffer): Promise<{
    bufferR: GPUBuffer,
    bufferRSize: GPUBuffer
  }> {
    const device = this.device;
    const newGraphSize = await readSize(device, bufferNewGraphSize);
    let r_size = Math.ceil(newGraphSize / LOAD_FACTOR);
    let exponent = Math.ceil(Math.log2(r_size));
    r_size = 1 << exponent;
    console.log(`R Buffer Size: ${r_size}`);

    // Create GPU buffers.
    const bufferR = device.createBuffer({
      label: 'r buffer',
      size: r_size * 2 * Uint32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    });
    const RInit = new Uint32Array(r_size * 2).fill(0xffffffff);
    device.queue.writeBuffer(bufferR, 0, RInit);

    const bufferRSize = device.createBuffer({
      label: 'r size buffer',
      size: Uint32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    });
    device.queue.writeBuffer(bufferRSize, 0, new Uint32Array([r_size]));

    // Create Bind Group to link resources to the shader.
    const bindGroup = device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        {binding: 0, resource: {buffer: bufferNewGraph}},
        {binding: 1, resource: {buffer: bufferNewGraphSize}},
        {binding: 2, resource: {buffer: bufferR}},
        {binding: 3, resource: {buffer: bufferRSize}},
      ]
    });

    // Encode and dispatch GPU command.
    const commandEncoder = device.createCommandEncoder();
    const pass = commandEncoder.beginComputePass();
    pass.setPipeline(this.buildHashTablePipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(newGraphSize / 256));
    pass.end();
    device.queue.submit([commandEncoder.finish()]);
    await device.queue.onSubmittedWorkDone();

    // Copy the result from the GPU back to a readable buffer on the GPU.
    const commandEncoder1 = device.createCommandEncoder();
    const readbackBufferR = device.createBuffer({
      label: 'read back r',
      size: bufferR.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });
    commandEncoder1.copyBufferToBuffer(bufferR, 0, readbackBufferR, 0, bufferR.size);
    device.queue.submit([commandEncoder1.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readbackBufferR.mapAsync(GPUMapMode.READ);
    const r = new Uint32Array(readbackBufferR.getMappedRange().slice(0));
    readbackBufferR.unmap();

    // Release GPU resources to allow re-entry into the run funtion.
    readbackBufferR.destroy();

    // Return results.
    return {bufferR, bufferRSize};
  }
}