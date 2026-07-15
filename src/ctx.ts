/**
 * Shared GPU context for the faithful CSPA port: device, reusable primitive
 * wrappers (the "thrust replacements"), and the specialised CSPA pipelines.
 *
 * Faithful-version discipline (mirrors gdlog's host-driven control flow):
 *  - all sizes live on the HOST; dispatches are host ceil-div;
 *  - every RA operation ends with the readbacks gdlog also performs
 *    (total join size, dedup size, ...) — one readback per decision point.
 */

import { GPUSorter, RadixBits } from './radix_sort/sort';
import { GPUSplit } from './radix_sort/split';
import { GPUPack } from './radix_sort/pack_pairs';
import { GPUDedupOrdered } from './update/dedup_delta_ordered';
import { GPUSetDifferenceByKey } from './set_ops/gpu_set_difference_by_key';
import { GPUSetUnionByKey } from './set_ops/gpu_set_union_by_key';
import { GPUMergeDisjointByKey } from './set_ops/gpu_merge_disjoint_by_key';
import { GPUScan } from './scan';
import { PerfTimer } from './perf';
import { COPY_PROJECTIONS, JOIN_PROJECTIONS, CopyProjName, JoinProjName } from './projections';

import initIndexShader from './kernels/init_index.wgsl';
import buildIndexShader from './kernels/build_index.wgsl';
import joinCountShader from './kernels/join_count.wgsl';
import joinResultShader from './kernels/join_result.wgsl';
import joinCountBsShader from './kernels/join_count_bs.wgsl';
import joinResultBsShader from './kernels/join_result_bs.wgsl';
import copyProjectShader from './kernels/copy_project.wgsl';

export const WG_SIZE = 256;
/** gdlog index_map_load_factor (cspa.cu passes 0.8 via load_relation). */
export const LOAD_FACTOR = 0.8;

export function ceilDiv(n: number, d: number): number {
    return Math.max(1, Math.ceil(n / d));
}

/** Kernel-variant knob (?wg=): rewrites a join-family kernel's workgroup
 *  size (declaration + the 2D-linearization factor). Only kernels that are
 *  HOST-dispatched may be patched — kernels covered by the 256-based
 *  indirect args writers (write_args_simple etc.) must stay at 256. */
export function patchWorkgroupSize(code: string, wg: number): string {
    if (wg === 256) return code;
    return code
        .split('@workgroup_size(256)').join(`@workgroup_size(${wg})`)
        .split('* 256u + local_idx').join(`* ${wg}u + local_idx`);
}

export class Ctx {
    device: GPUDevice;
    timer?: PerfTimer;

    sorter: GPUSorter;
    split: GPUSplit;
    pack: GPUPack;
    dedup: GPUDedupOrdered;
    setDiff: GPUSetDifferenceByKey;
    setUnion: GPUSetUnionByKey;
    mergeDisjoint: GPUMergeDisjointByKey;
    scan: GPUScan;

    initIndexPipeline: GPUComputePipeline;
    buildIndexPipeline: GPUComputePipeline;
    joinCountPipeline: GPUComputePipeline;
    joinResultPipelines: Map<JoinProjName, GPUComputePipeline> = new Map();
    copyProjectPipelines: Map<CopyProjName, GPUComputePipeline> = new Map();
    joinCountBsPipeline: GPUComputePipeline;
    joinResultBsPipelines: Map<JoinProjName, GPUComputePipeline> = new Map();

    /** Kernel-variant knob (?join=hash|bs): 'hash' probes gdlog's
     *  open-addressing index; 'bs' binary-searches the lex-sorted inner
     *  directly (no index maps built or probed). Consumed by the V1 engine. */
    joinMode: 'hash' | 'bs' = 'hash';

    /** Upper bound on |A|+|B| for any single set operation. */
    readonly capacity: number;
    /** Radix-sort key width (16/24/32). Kernel-variant knob: narrower keys
     *  need fewer radix passes (2/3/4 per column) — cf. CRK-HACC's
     *  `-fsycl-id-queries-fit-in-int`. Caller must guarantee every column
     *  value < 2^sortBits (checked against the dataset max id in app.ts). */
    readonly sortBits: RadixBits;
    /** Workgroup size for the JOIN kernel family (?wg=64|128|256; the only
     *  block-shape knob WebGPU exposes — cf. gdlog tuning grid by SM count,
     *  and CRK-HACC's register/sub-group sweep which WGSL cannot express). */
    readonly joinWg: number;

    constructor(device: GPUDevice, subgroupSize: number, capacity: number, timer?: PerfTimer, sortBits: RadixBits = 32, joinWg: number = 256) {
        this.device = device;
        this.timer = timer;
        this.capacity = capacity;
        this.sortBits = sortBits;
        this.joinWg = joinWg;

        this.sorter = new GPUSorter(device, subgroupSize, sortBits);
        this.split = new GPUSplit(device);
        this.pack = new GPUPack(device);
        this.dedup = new GPUDedupOrdered(device, capacity);
        this.setDiff = new GPUSetDifferenceByKey(device, subgroupSize, capacity);
        this.setUnion = new GPUSetUnionByKey(device, subgroupSize, capacity);
        this.mergeDisjoint = new GPUMergeDisjointByKey(device, subgroupSize, capacity);
        this.scan = new GPUScan(device);

        const mk = (code: string, label: string) => device.createComputePipeline({
            label,
            layout: 'auto',
            compute: { module: device.createShaderModule({ code, label }), entryPoint: 'main' },
        });
        this.initIndexPipeline = mk(initIndexShader, 'init_index');
        this.buildIndexPipeline = mk(buildIndexShader, 'build_index');
        const wg = (code: string) => patchWorkgroupSize(code, joinWg);
        this.joinCountPipeline = mk(wg(joinCountShader), 'join_count');
        // split/join = replaceAll: the marker also appears in shader comments.
        for (const [name, expr] of Object.entries(JOIN_PROJECTIONS)) {
            this.joinResultPipelines.set(
                name as JoinProjName,
                mk(wg(joinResultShader).split('__PROJECT__').join(expr), `join_result:${name}`),
            );
        }
        for (const [name, expr] of Object.entries(COPY_PROJECTIONS)) {
            this.copyProjectPipelines.set(
                name as CopyProjName,
                mk(copyProjectShader.split('__PROJECT__').join(expr), `copy_project:${name}`),
            );
        }
        this.joinCountBsPipeline = mk(wg(joinCountBsShader), 'join_count_bs');
        for (const [name, expr] of Object.entries(JOIN_PROJECTIONS)) {
            this.joinResultBsPipelines.set(
                name as JoinProjName,
                mk(wg(joinResultBsShader).split('__PROJECT__').join(expr), `join_result_bs:${name}`),
            );
        }
    }

    /** Bytes currently allocated through the ctx helpers (primitives'
     *  internal buffers are not counted). Diagnoses OOM-induced device loss. */
    trackedBytes = 0;
    /** High-water mark of trackedBytes. */
    peakTrackedBytes = 0;

    /** Host↔device traffic counters — the variant-comparison metric
     *  (V0 host-driven vs V1 indirect vs V2 batched). A "wait" is a host
     *  stall on GPU completion (onSubmittedWorkDone or mapAsync). */
    stats = { submits: 0, waits: 0, readbacks: 0 };

    protected trackBuffer(buf: GPUBuffer, size: number): GPUBuffer {
        this.trackedBytes += size;
        this.peakTrackedBytes = Math.max(this.peakTrackedBytes, this.trackedBytes);
        const origDestroy = buf.destroy.bind(buf);
        (buf as any).destroy = () => {
            this.trackedBytes -= size;
            origDestroy();
        };
        return buf;
    }

    /** Packed vec2<u32> tuple buffer (gdlog raw_data layout). */
    createPairsBuffer(count: number, label: string): GPUBuffer {
        const size = Math.max(8, count * 8);
        return this.trackBuffer(this.device.createBuffer({
            label,
            size,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        }), size);
    }

    createU32Buffer(count: number, label: string): GPUBuffer {
        const size = Math.max(4, count * 4);
        return this.trackBuffer(this.device.createBuffer({
            label,
            size,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        }), size);
    }

    /** Small size buffer usable by the set-ops wrappers (they copy it into
     *  internal uniforms) and readable back on the host. */
    createSizeBuffer(label: string, value: number = 0): GPUBuffer {
        const buf = this.device.createBuffer({
            label,
            size: 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(buf, 0, new Uint32Array([value]));
        return buf;
    }

    uniformU32s(values: number[], label: string): GPUBuffer {
        // vec3<u32> uniforms need 16-byte size; round up.
        const size = Math.max(16, Math.ceil((values.length * 4) / 16) * 16);
        const buf = this.device.createBuffer({
            label,
            size,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(buf, 0, new Uint32Array(values));
        return buf;
    }

    /**
     * Host readback of `numWords` u32s. The faithful version's per-decision
     * synchronisation point — the WebGPU analogue of gdlog's
     * cudaDeviceSynchronize + host-visible size.
     */
    async readU32s(src: GPUBuffer, numWords: number, byteOffset: number = 0): Promise<Uint32Array> {
        this.stats.submits++;
        this.stats.waits++;
        this.stats.readbacks++;
        const staging = this.device.createBuffer({
            label: 'readback staging',
            size: numWords * 4,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(src, byteOffset, staging, 0, numWords * 4);
        this.device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const result = new Uint32Array(staging.getMappedRange().slice(0));
        staging.unmap();
        staging.destroy();
        return result;
    }

    /** One compute pass, host ceil-div dispatch. `wgSize` must match the
     *  pipeline's @workgroup_size (only the join family deviates from 256,
     *  via the ?wg= knob). */
    dispatch(
        encoder: GPUCommandEncoder,
        pipeline: GPUComputePipeline,
        entries: { binding: number; buffer: GPUBuffer }[],
        workItems: number,
        stage: string,
        wgSize: number = WG_SIZE,
    ): void {
        const bindGroup = this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: entries.map(e => ({ binding: e.binding, resource: { buffer: e.buffer } })),
        });
        const pass = encoder.beginComputePass(this.timer?.beginPass(stage) ?? {});
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        // 2D dispatch: WebGPU caps each dimension at 65535 workgroups.
        const wg = ceilDiv(workItems, wgSize);
        const x = Math.min(wg, 65535);
        const y = Math.ceil(wg / 65535);
        pass.dispatchWorkgroups(x, y);
        pass.end();
    }

    async submitAndWait(encoder: GPUCommandEncoder): Promise<void> {
        this.stats.submits++;
        this.stats.waits++;
        this.device.queue.submit([encoder.finish()]);
        await this.device.queue.onSubmittedWorkDone();
        if (this.timer?.needsFlush(400)) {
            await this.timer.flushGpu();
        }
    }
}
