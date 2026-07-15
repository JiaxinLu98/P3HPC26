// sortGraph: Sort a graph using a custom comparator
export function sortGraph(graph: Uint32Array<ArrayBuffer>): Uint32Array<ArrayBuffer> {

  // Count the number of pairs in the graph
  const pairCount = graph.length / 2;

  // Create an array of pairs from the graph
  const pairs = [];
  for (let i = 0; i < pairCount; i++) {
    pairs.push([graph[2*i], graph[2*i+1]]);
  }

  // Sort the array of pairs using a custom comparator
  pairs.sort((a, b) => {
    if(a[0] !== b[0]) {
        return a[0] - b[0];  // First compare the first element of each pair
    }
    return a[1] - b[1];      // If the first elements are equal, compare the second elements
  });

  // Convert the sorted pairs back to a flat Uint32Array
  const graphSorted = new Uint32Array(graph.length);
  for (let i = 0; i < pairCount; i++) {
    graphSorted[2*i] = pairs[i][0];
    graphSorted[2*i+1] = pairs[i][1];
  }
  return graphSorted;
}

export async function readSize(device: GPUDevice, bufferSize: GPUBuffer): Promise<number> {
    const gpuReadBufferSize = device.createBuffer({
        label: 'Read size',
        size: Uint32Array.BYTES_PER_ELEMENT, 
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const commandEncoderSize = device.createCommandEncoder();
    commandEncoderSize.copyBufferToBuffer(bufferSize, 0, gpuReadBufferSize, 0, 4);
    device.queue.submit([commandEncoderSize.finish()]);

    // Map the buffer and read its value
    await gpuReadBufferSize.mapAsync(GPUMapMode.READ);
    const arrayBufferSize = gpuReadBufferSize.getMappedRange();
    const sizeValue = new Uint32Array(arrayBufferSize)[0];
    gpuReadBufferSize.unmap();
    return sizeValue;
}
