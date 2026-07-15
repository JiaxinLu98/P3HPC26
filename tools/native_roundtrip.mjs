/**
 * Native-Dawn round-trip microbenchmark (dawn-node, npm `webgpu`).
 * Same four tests as public/roundtrip.html, same GPU, same Dawn/D3D12 —
 * the only variable vs the browser numbers is Chrome's process
 * architecture, so (browser − native) = browser tax and
 * (native − CUDA-sync ~10-20µs) = WebGPU API-model tax.
 *
 * Usage: node tools/native_roundtrip.mjs
 */
import { create, globals } from 'webgpu';
Object.assign(globalThis, globals);

const N = 300, WARM = 50;

function stats(xs) {
    const s = [...xs].sort((a, b) => a - b);
    const q = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
    const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
    return `n=${xs.length} min=${s[0].toFixed(3)} p50=${q(0.5).toFixed(3)} ` +
           `p90=${q(0.9).toFixed(3)} p99=${q(0.99).toFixed(3)} max=${s[s.length - 1].toFixed(3)} ` +
           `mean=${mean.toFixed(3)} (ms)`;
}

const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
const device = await adapter.requestDevice();
const info = adapter.info ?? {};
console.log(`runtime: dawn-node (webgpu@0.4.0), backend D3D12`);
console.log(`adapter: vendor=${info.vendor} architecture=${info.architecture} device=${info.device}`);
console.log(`date: ${new Date().toISOString()}`);
console.log(`iterations: ${N} measured after ${WARM} warmup each`);
console.log('---');

const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: {
        module: device.createShaderModule({
            code: `@group(0) @binding(0) var<storage, read_write> b: array<u32>;
                   @compute @workgroup_size(1) fn main() { b[0] = b[0] + 1u; }`,
        }),
        entryPoint: 'main',
    },
});
const sb = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: sb } }],
});

{
    const xs = [];
    for (let i = 0; i < N + WARM; i++) {
        const t0 = performance.now();
        device.queue.submit([device.createCommandEncoder().finish()]);
        await device.queue.onSubmittedWorkDone();
        if (i >= WARM) xs.push(performance.now() - t0);
    }
    console.log(`A empty submit+wait:      ${stats(xs)}`);
}
{
    const xs = [];
    for (let i = 0; i < N + WARM; i++) {
        const t0 = performance.now();
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(1);
        pass.end();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        if (i >= WARM) xs.push(performance.now() - t0);
    }
    console.log(`B 1-wg dispatch+wait:     ${stats(xs)}`);
}
{
    const staging = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const xs = [];
    for (let i = 0; i < N + WARM; i++) {
        const t0 = performance.now();
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(sb, 0, staging, 0, 4);
        device.queue.submit([enc.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        staging.getMappedRange();
        staging.unmap();
        if (i >= WARM) xs.push(performance.now() - t0);
    }
    console.log(`C 4B copy+mapAsync read:  ${stats(xs)}`);
}
{
    const xs = [];
    for (let r = 0; r < 5; r++) {
        const t0 = performance.now();
        for (let i = 0; i < N; i++) {
            device.queue.submit([device.createCommandEncoder().finish()]);
        }
        await device.queue.onSubmittedWorkDone();
        xs.push((performance.now() - t0) / N);
    }
    console.log(`D submit-only (amortised): ${stats(xs)} per submit`);
}
console.log('---');
console.log('done');
process.exit(0);
