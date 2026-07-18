/**
 * Browser entry point for the faithful WebGPU CSPA port.
 * Usage: set DATASET below, then `npm run serve` and open localhost:8080.
 * (A ?data= URL param still overrides DATASET if present.)
 *
 * The environment archive block below prints everything the P3 methodology
 * requires per run: date, adapter info, requested limits/features, dataset,
 * and the join_detail-compatible timing breakdown.
 */

import { Ctx } from './ctx';
import { analysisBench, Engine } from './cspa';
import { cspaCpuReference } from './cpu_reference';
import { PerfTimer } from './perf';
import { CtxV1 } from './v1/ctx_v1';
import { RelationalJoinV1, RelationalCopyV1, RelationalACopyV1 } from './v1/ra_v1';
import { LIEV1 } from './v1/lie_v1';
import { CtxV2 } from './v2/ctx_v2';
import { RelationalJoinV2, RelationalCopyV2, RelationalACopyV2 } from './v2/ra_v2';
import { LIEV2 } from './v2/lie_v2';

/** Code fingerprint for cross-device measurement comparability — bump when
 *  tagging a measurement freeze (git tag of the same name). Printed in the
 *  environment archive so every run log identifies the exact code version. */
const CODE_VERSION = 'measure-v1 (frozen 2026-07-15)';

/** Which dataset to run: 'toy' | 'httpd' | 'postgresql' | 'linux'. */
const DATASET = 'linux';

/** Which engine variant to run: 'v0' (faithful) | 'v1' (indirect dispatch).
 *  A ?variant= URL param overrides. */
const VARIANT = 'v1';

const CPU_REFERENCE_MAX_ROWS = 20000;

function logger(): (msg: string) => void {
    const pre = document.getElementById('log') as HTMLPreElement;
    return (msg: string) => {
        console.log(msg);
        pre.textContent += msg + '\n';
    };
}

/** Deterministic toy dataset for smoke testing (LCG, no Math.random so runs
 *  are reproducible). */
function makeToyDataset(): { assign: Uint32Array; deref: Uint32Array } {
    let seed = 0x12345678;
    const next = () => {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        return seed;
    };
    const VARS = 24;
    const N_ASSIGN = 40;
    const N_DEREF = 40;
    const assign = new Uint32Array(N_ASSIGN * 2);
    const deref = new Uint32Array(N_DEREF * 2);
    for (let i = 0; i < N_ASSIGN; i++) {
        assign[i * 2] = next() % VARS;
        assign[i * 2 + 1] = next() % VARS;
    }
    for (let i = 0; i < N_DEREF; i++) {
        deref[i * 2] = next() % VARS;
        deref[i * 2 + 1] = next() % VARS;
    }
    return { assign, deref };
}

async function fetchPairs(url: string): Promise<Uint32Array> {
    const resp = await fetch(url);
    if (!resp.ok) {
        throw new Error(`fetch ${url}: ${resp.status}`);
    }
    return new Uint32Array(await resp.arrayBuffer());
}

/** Measures the subgroup width a dispatch actually executes with, via the
 *  subgroup_size builtin (the adapter only reports a supported range). */
async function probeSubgroupSize(device: GPUDevice): Promise<number> {
    const code = `enable subgroups;
@group(0) @binding(0) var<storage, read_write> probe: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(subgroup_size) sg: u32, @builtin(local_invocation_index) li: u32) {
    if (li == 0u) { probe[0] = sg; }
}`;
    const pipeline = device.createComputePipeline({
        label: 'subgroup probe',
        layout: 'auto',
        compute: { module: device.createShaderModule({ code, label: 'subgroup probe' }), entryPoint: 'main' },
    });
    const buf = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const staging = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: buf } }],
    }));
    pass.dispatchWorkgroups(1);
    pass.end();
    enc.copyBufferToBuffer(buf, 0, staging, 0, 4);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const v = new Uint32Array(staging.getMappedRange())[0];
    staging.unmap();
    buf.destroy();
    staging.destroy();
    return v >= 4 && v <= 128 ? v : 0;
}

async function main(): Promise<void> {
    const log = logger();
    const search = new URLSearchParams(location.search);
    const dataset = search.get('data') ?? DATASET;
    const variant = search.get('variant') ?? VARIANT;

    if (!navigator.gpu) {
        log('WebGPU not available in this browser.');
        return;
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
        log('No WebGPU adapter.');
        return;
    }

    const features: GPUFeatureName[] = [];
    for (const f of ['subgroups', 'timestamp-query'] as GPUFeatureName[]) {
        if (adapter.features.has(f)) features.push(f);
    }
    if (!features.includes('subgroups' as GPUFeatureName)) {
        log('FATAL: subgroups feature unavailable (required by set-ops kernels).');
        return;
    }
    const device = await adapter.requestDevice({
        requiredFeatures: features,
        requiredLimits: {
            maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
            maxBufferSize: adapter.limits.maxBufferSize,
            maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
            // The radix-sort scatter and set-ops lookback kernels need >16KB
            // of workgroup storage.
            maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
            maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
        },
    });
    device.addEventListener('uncapturederror', (e: any) => log(`WebGPU error: ${e.error?.message}`));
    // Device-loss debug (used for the httpd OOM investigation) — re-enable
    // when diagnosing device removal:
    // device.lost.then(info => log(`DEVICE LOST (reason=${info.reason}): ${info.message}`));

    // ---- Environment archive (P3 methodology) ----
    const info: any = (adapter as any).info ?? {};
    log(`code: ${CODE_VERSION}`);
    log(`date: ${new Date().toISOString()}`);
    log(`userAgent: ${navigator.userAgent}`);
    log(`adapter: vendor=${info.vendor ?? '?'} architecture=${info.architecture ?? '?'} device=${info.device ?? '?'} description=${info.description ?? '?'}`);
    log(`subgroupSize: min=${info.subgroupMinSize ?? '?'} max=${info.subgroupMaxSize ?? '?'}`);
    log(`features: ${features.join(', ')}`);
    log(`maxStorageBufferBindingSize: ${adapter.limits.maxStorageBufferBindingSize}`);
    log(`maxBufferSize: ${adapter.limits.maxBufferSize}`);
    log(`dataset: ${dataset}`);
    log(`variant: ${variant}`);
    log('---');

    // ---- Load data ----
    let assign: Uint32Array;
    let deref: Uint32Array;
    if (dataset === 'toy') {
        ({ assign, deref } = makeToyDataset());
    } else {
        assign = await fetchPairs(`./data/cspa/${dataset}/assign.bin`);
        deref = await fetchPairs(`./data/cspa/${dataset}/dereference.bin`);
    }

    const timer = features.includes('timestamp-query' as GPUFeatureName)
        ? new PerfTimer(device)
        : undefined;
    // Measure the executed subgroup width with a probe shader (the adapter
    // reports only a supported range; the width a dispatch actually runs at
    // is visible only through the subgroup_size builtin). On every GPU in
    // the study the probe returns 32, matching the adapter report, so the
    // generated shaders are unchanged (measurement-neutral hardening).
    const subgroupSize = await probeSubgroupSize(device) || (info.subgroupMinSize ?? 32);
    log(`subgroupSize (probed): ${subgroupSize}`);

    // ---- Kernel-variant knob: radix-sort key width (?sortbits=auto|16|24|32,
    // default 32 = faithful baseline). CSPA projections never create new
    // column values, so the input max id bounds every derived column.
    let maxId = 0;
    for (const arr of [assign, deref]) {
        for (let i = 0; i < arr.length; i++) {
            if (arr[i] > maxId) maxId = arr[i];
        }
    }
    const sortBitsParam = search.get('sortbits') ?? '32';
    let sortBits = (sortBitsParam === 'auto'
        ? (maxId < (1 << 16) ? 16 : maxId < (1 << 24) ? 24 : 32)
        : Number(sortBitsParam)) as 16 | 24 | 32;
    if (![16, 24, 32].includes(sortBits)) {
        log(`FATAL: sortbits must be auto|16|24|32, got '${sortBitsParam}'.`);
        return;
    }
    if ((sortBits as number) < 32 && maxId >= 2 ** sortBits) {
        log(`WARN: max id ${maxId} exceeds 2^${sortBits} — falling back to 32-bit sort.`);
        sortBits = 32;
    }
    log(`sortBits: ${sortBits} (dataset max id ${maxId})`);

    // ---- Kernel-variant knob: join implementation (?join=hash|bs,
    // default hash = faithful gdlog open-addressing index probe;
    // bs = binary search on the lex-sorted inner, no index at all).
    const joinMode = (search.get('join') ?? 'hash') as 'hash' | 'bs';
    if (joinMode !== 'hash' && joinMode !== 'bs') {
        log(`FATAL: join must be hash|bs, got '${joinMode}'.`);
        return;
    }
    if (joinMode === 'bs' && variant === 'v0') {
        log(`FATAL: join=bs is wired into the v1/v2 engines (v0 stays faithful).`);
        return;
    }
    log(`joinMode: ${joinMode}`);

    // ---- Kernel-variant knob: join-family workgroup size (?wg=64|128|256,
    // default 256 = frozen baseline). The only block-shape knob WGSL
    // exposes (no register/sub-group control — see paper §5/§6).
    const joinWg = Number(search.get('wg') ?? '256');
    if (![64, 128, 256].includes(joinWg)) {
        log(`FATAL: wg must be 64|128|256.`);
        return;
    }
    log(`joinWg: ${joinWg}`);

    // ---- Kernel-variant knob: fused dedup+set-difference for the merge
    // phase's newt − full (?fused=0|1, default 0; v1 engine only).
    const fused = search.get('fused') === '1';
    if (fused && variant === 'v0') {
        log(`FATAL: fused=1 is wired into the v1/v2 engines (v0 stays faithful).`);
        return;
    }
    if (fused && variant === 'v2' && joinMode !== 'bs') {
        // Known intermittent corruption (~40% on Intel iGPU, timing-
        // sensitive): the v2 fused merge chain racing with the hash-index
        // build passes. With join=bs no index code runs and the combination
        // is stable (8/8 toy + 7/7 linux gates). Root cause open — see
        // results/2026-07-15-freeze-notes.md.
        log(`FATAL: fused=1 on v2 requires join=bs (fused × hash-index build has a known race).`);
        return;
    }
    log(`fused: ${fused ? 1 : 0}`);

    // ---- Kernel-variant knob: SoA (split-tuple) join merge chain
    // (?soa=0|1, default 0; v1 engine only, requires join=bs).
    const soa = search.get('soa') === '1';
    if (soa && (variant !== 'v1' || joinMode !== 'bs')) {
        log(`FATAL: soa=1 requires variant=v1 and join=bs.`);
        return;
    }
    log(`soa: ${soa ? 1 : 0}`);
    // Capacity bound for set-op scratch: |A|+|B| of the largest single set op.
    // CSPA httpd converges to 2.34e8 ValueAlias tuples (gdlog paper Table 4),
    // so this must cover ~5e8; the scratch cost is only ~4 B per 3072 elems.
    const capacity = 1 << 29;

    let ctx: Ctx;
    let engine: Engine | undefined;
    if (variant === 'v1') {
        const ctx1 = new CtxV1(device, subgroupSize, capacity, timer, sortBits, joinWg);
        ctx1.joinMode = joinMode;
        ctx1.fusedMode = fused;
        ctx1.soaMode = soa;
        ctx = ctx1;
        engine = {
            Join: RelationalJoinV1,
            Copy: RelationalCopyV1,
            ACopy: RelationalACopyV1,
            LIE: LIEV1,
        };
    } else if (variant === 'v2') {
        const poolRows = Number(search.get('pool') ?? String(1 << 25));
        const ctx2 = new CtxV2(device, subgroupSize, capacity, timer, poolRows, sortBits, joinWg);
        ctx2.joinMode = joinMode;
        ctx2.fusedMode = fused;
        // Calibrated capacity policy (rows). V2 trades gdlog's exact
        // post-sync allocation for host capacities enforced by GPU guards;
        // first-iteration bursts must fit the initial value, so datasets
        // carry a calibration from a prior (possibly aborted) run.
        if (dataset === 'linux') {
            // Calibrated from a prior instrumented run (max per-iteration
            // newt counts ×~1.1): VA 11.56M, MA 6.70M, VF 5.28M; tmp raw
            // concat bounded by 2^24 (append flag silent there).
            ctx2.newtCapInit = {
                value_flow_2__1_2: 5_800_000,
                value_flow_2__2_1: 5_800_000,
                memory_alias_2__1_2: 7_400_000,
                memory_alias_2__2_1: 7_400_000,
                value_alias_2__1_2: 12_800_000,
                tmp_rel_def: 1 << 24,
                tmp_rel_ma1: 1 << 24,
                tmp_rel_ma2: 1 << 24,
            };
        } else if (dataset === 'httpd') {
            // Calibrated on A100 (e4cal 2026-07-16, LIE_DEBUG V1-full):
            // max per-iteration newts ×~1.1 — VA 46.54M, MA 18.73M,
            // VF 0.90M; tmp join totals peak 29.5M (def) → 2^25.
            // Pool from max join total 84.99M ×1.1 → ?pool=94371840.
            ctx2.newtCapInit = {
                value_flow_2__1_2: 1_000_000,
                value_flow_2__2_1: 1_000_000,
                memory_alias_2__1_2: 20_700_000,
                memory_alias_2__2_1: 20_700_000,
                value_alias_2__1_2: 51_200_000,
                tmp_rel_def: 1 << 25,
                tmp_rel_ma1: 1 << 25,
                tmp_rel_ma2: 1 << 25,
            };
        } else if (dataset === 'postgresql') {
            // Calibrated on A100 (e4cal 2026-07-16, LIE_DEBUG V1-full):
            // VA 30.06M, MA 9.14M, VF 2.97M ×~1.1; tmp peak 16.3M (def)
            // → 2^25 (2^24 leaves <3% headroom). Pool from max join
            // total 39.86M ×1.1 → ?pool=44040192.
            ctx2.newtCapInit = {
                value_flow_2__1_2: 3_300_000,
                value_flow_2__2_1: 3_300_000,
                memory_alias_2__1_2: 10_100_000,
                memory_alias_2__2_1: 10_100_000,
                value_alias_2__1_2: 33_100_000,
                tmp_rel_def: 1 << 25,
                tmp_rel_ma1: 1 << 25,
                tmp_rel_ma2: 1 << 25,
            };
        }
        ctx = ctx2;
        engine = {
            Join: RelationalJoinV2,
            Copy: RelationalCopyV2,
            ACopy: RelationalACopyV2,
            LIE: LIEV2,
        };
    } else if (variant === 'v0') {
        ctx = new Ctx(device, subgroupSize, capacity, timer, sortBits, joinWg);
    } else {
        log(`FATAL: unknown variant '${variant}' (expected v0 | v1 | v2).`);
        return;
    }

    // ?ballast=<bytes>: dead VRAM allocation for the memory-pressure
    // control experiment (does variant X's slowdown reproduce under the
    // same footprint?). Touched once so the allocation is resident.
    const ballastBytes = Number(search.get('ballast') ?? '0');
    if (ballastBytes > 0) {
        const ballast = device.createBuffer({
            label: 'ballast',
            size: ballastBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(ballast, 0, new Uint32Array(1024));
        log(`ballast: ${(ballastBytes / 1e9).toFixed(2)} GB`);
    }

    const t0 = performance.now();
    const result = await analysisBench(ctx, assign, deref, log, engine);
    const totalMs = performance.now() - t0;
    log('---');
    log(`end-to-end time: ${totalMs.toFixed(1)} ms`);
    log(`iterations: init=${result.initIterations} analysis=${result.analysisIterations}`);
    log(`host-device protocol: submits=${ctx.stats.submits} waits=${ctx.stats.waits} readbacks=${ctx.stats.readbacks}`);
    log(`peak tracked GPU memory: ${(ctx.peakTrackedBytes / 1e9).toFixed(2)} GB`);

    if (timer) {
        await timer.flushGpu();
        log(timer.report('join_detail-compatible timing breakdown'));
    }

    // ---- Correctness check on small inputs ----
    if (assign.length / 2 <= CPU_REFERENCE_MAX_ROWS) {
        log('---');
        log('running CPU reference (naive fixpoint) ...');
        const cpu = cspaCpuReference(assign, deref);
        const rows: [string, number, number][] = [
            ['value_flow', cpu.value_flow, result.counts['value_flow_2__1_2']],
            ['value_alias', cpu.value_alias, result.counts['value_alias_2__1_2']],
            ['memory_alias', cpu.memory_alias, result.counts['memory_alias_2__1_2']],
        ];
        let ok = true;
        for (const [name, expected, actual] of rows) {
            const match = expected === actual;
            ok = ok && match;
            log(`${name}: cpu=${expected} gpu=${actual} ${match ? 'OK' : 'MISMATCH'}`);
        }
        log(ok ? 'CORRECTNESS: PASS' : 'CORRECTNESS: FAIL');
    }
}

main().catch(e => {
    console.error(e);
    const pre = document.getElementById('log');
    if (pre) pre.textContent += `\nERROR: ${e?.message ?? e}\n${e?.stack ?? ''}`;
});
