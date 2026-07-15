import dedup_graph from './deduplicateInGraph.wgsl';

export class GPUGraphDeduplicator {
  deduplicateGraphPipeline: GPUComputePipeline;
  device: GPUDevice;
  bindGroupLayout: GPUBindGroupLayout;

  constructor(device: GPUDevice) {
    this.device = device;
    this.bindGroupLayout = this.device.createBindGroupLayout({
      label: 'deduplicate graph bind group layout',
      entries: [
        {
          // Graph
          binding: 0, 
          visibility: GPUShaderStage.COMPUTE, 
          buffer: {type: "read-only-storage"}
        },
        {
          // newGraph
          binding: 1, 
          visibility: GPUShaderStage.COMPUTE, 
          buffer: {type: "storage"}
        },
        {
          // newGraphSize
          binding: 2, 
          visibility: GPUShaderStage.COMPUTE, 
          buffer: {type: "storage"}},
      ]
    });

    const pipelineLayout = this.device.createPipelineLayout({
      label: 'deduplicate graph pipeline layout',
      bindGroupLayouts: [this.bindGroupLayout]
    });

    let shader_code = `${dedup_graph};`
    const shader = this.device.createShaderModule({
      label: 'deduplicate graph shader',
      code: shader_code
    });

    this.deduplicateGraphPipeline = this.device.createComputePipeline({
      label: 'deduplicate graph pipeline',
      layout: pipelineLayout,
      compute: {
        module: shader,
        entryPoint: 'deduplicate'
      }
    });
  }

  public async dedup(graph: Uint32Array): Promise<{
    bufferNewGraph: GPUBuffer;
    bufferNewGraphSize: GPUBuffer;
  }> {
    const device = this.device;
    const graphSize = graph.length / 2;
    console.log(`The size of graph: ${graphSize}`);

    // Create GPU buffers. 
    const bufferGraph = device.createBuffer({
      label: "newGraph",
      size: graphSize * 2 * Uint32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    });
    device.queue.writeBuffer(bufferGraph, 0, graph.buffer);

    const bufferNewGraph = device.createBuffer({
      label: "newGraph",
      size: graphSize * 2 * Uint32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    });
    device.queue.writeBuffer(bufferNewGraph, 0, new Uint32Array(graphSize * 2));

    const bufferNewGraphSize = device.createBuffer({
      label: "newGraphSize",
      size: Uint32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    });
    device.queue.writeBuffer(bufferNewGraphSize, 0, new Uint32Array([0]));

    // Create Bind Group to link resources to the shader.
    const bindGroup = device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        {binding: 0, resource: {buffer: bufferGraph}},
        {binding: 1, resource: {buffer: bufferNewGraph}},
        {binding: 2, resource: {buffer: bufferNewGraphSize}},
      ]
    });

    // Encode and dispatch GPU command.
    const commandEncoder = device.createCommandEncoder();
    const pass = commandEncoder.beginComputePass();
    pass.setPipeline(this.deduplicateGraphPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(graphSize / 256));
    pass.end();
    device.queue.submit([commandEncoder.finish()]);
    await device.queue.onSubmittedWorkDone();

    // Copy the result from the GPU back to a readable buffer on the GPU. (debug)
    const commandEncoder1 = device.createCommandEncoder();
    const readbackBufferNewGraphSize = device.createBuffer({
      label: 'read back new graph size',
      size: bufferNewGraphSize.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    commandEncoder1.copyBufferToBuffer(bufferNewGraphSize, 0, readbackBufferNewGraphSize, 0, bufferNewGraphSize.size);
    device.queue.submit([commandEncoder1.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readbackBufferNewGraphSize.mapAsync(GPUMapMode.READ);
    const resultSize = new Uint32Array(readbackBufferNewGraphSize.getMappedRange().slice(0))[0];
    readbackBufferNewGraphSize.unmap();
    console.log(`The size of deduplicated graph (newGraph): ${resultSize}`);

    const commandEncoder2 = device.createCommandEncoder();
    const readbackBuffer = device.createBuffer({
      label: 'read back new graph',
      size: resultSize * 2 * Uint32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    commandEncoder2.copyBufferToBuffer(bufferNewGraph, 0, readbackBuffer, 0, resultSize * 2 * Uint32Array.BYTES_PER_ELEMENT);
    device.queue.submit([commandEncoder2.finish()]);
    await device.queue.onSubmittedWorkDone();

    await readbackBuffer.mapAsync(GPUMapMode.READ);
    const dedupGraph = new Uint32Array(readbackBuffer.getMappedRange().slice(0));
    readbackBuffer.unmap();
    // console.log(`The deduplicated graph (newGraph): ${dedupGraph}`);

    // Release GPU resources to allow re-entry into the run funtion.
    bufferGraph.destroy();
    readbackBufferNewGraphSize.destroy();
    readbackBuffer.destroy();

    // Return results.
    return {bufferNewGraph, bufferNewGraphSize};
  }
}