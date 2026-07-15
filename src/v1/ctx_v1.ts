/**
 * CtxV1 — context for the V1 (indirect-dispatch) variant.
 *
 * V1 keeps V0's algorithm and per-RA-op structure but removes the
 * intermediate host synchronisation points INSIDE each operation:
 *  - pass chains (sort → dedup → index, split → set-op → pack) are recorded
 *    into a single command encoder and submitted once;
 *  - sizes produced on the GPU (dedup counts, set-op output sizes) feed the
 *    next pass via GPU-resident meta/args buffers + dispatchWorkgroupsIndirect
 *    instead of a readback + host ceil-div;
 *  - TDR slices are submitted back-to-back without waiting on each one;
 *  - the host reads back only true decision points: the join result total
 *    (output allocation) and each op's final tuple count (control flow).
 */

import { Ctx, patchWorkgroupSize } from '../ctx';
import { RadixBits } from '../radix_sort/sort';
import { PerfTimer } from '../perf';
import { GPUArgsWriter } from '../radix_sort/args_writer';
import { GPUFusedDedupSetDiff } from '../set_ops/fused_dedup_setdiff';

import indexMetaShader from '../kernels/index_meta.wgsl';
import initIndexMetaShader from '../kernels/init_index_meta.wgsl';
import buildIndexMetaShader from '../kernels/build_index_meta.wgsl';
import chunkBoundsShader from '../kernels/chunk_bounds.wgsl';
import joinResultBsSoaShader from '../kernels/join_result_bs_soa.wgsl';
import { JOIN_PROJECTIONS, JoinProjName } from '../projections';

export class CtxV1 extends Ctx {
    argsWriter: GPUArgsWriter;
    indexMetaPipeline: GPUComputePipeline;
    initIndexMetaPipeline: GPUComputePipeline;
    buildIndexMetaPipeline: GPUComputePipeline;
    chunkBoundsPipeline: GPUComputePipeline;
    fusedDedupSetDiff: GPUFusedDedupSetDiff;
    joinResultBsSoaPipelines: Map<JoinProjName, GPUComputePipeline> = new Map();

    /** Kernel-variant knob (?fused=1): the merge phase's newt − full runs
     *  the fused dedup+set-difference kernel (one walk over newt with a lex
     *  binary search of full per tuple) instead of the merge-path
     *  set-difference (which walks |newt| + |full| diagonals — much more
     *  work when newt is small against a large full, i.e. late iterations). */
    fusedMode = false;

    /** Kernel-variant knob (?soa=1, implies join=bs): the join merge chain
     *  runs in split (SoA) form end to end — materialise straight into the
     *  sorter's split buffers, sort in place (no split/pack), fused
     *  dedup+subtract-newt, disjoint merge — packing only once at the newt
     *  boundary. Containers stay packed (gdlog layout) at op boundaries. */
    soaMode = false;

    /** Buffers whose last use is already submitted, awaiting a safe destroy
     *  point (the next host wait). */
    private deferred: Array<() => void> = [];

    constructor(device: GPUDevice, subgroupSize: number, capacity: number, timer?: PerfTimer, sortBits: RadixBits = 32, joinWg: number = 256) {
        super(device, subgroupSize, capacity, timer, sortBits, joinWg);
        this.argsWriter = new GPUArgsWriter(device);
        const mk = (code: string, label: string) => device.createComputePipeline({
            label,
            layout: 'auto',
            compute: { module: device.createShaderModule({ code, label }), entryPoint: 'main' },
        });
        this.indexMetaPipeline = mk(indexMetaShader, 'index_meta');
        this.initIndexMetaPipeline = mk(initIndexMetaShader, 'init_index_meta');
        this.buildIndexMetaPipeline = mk(buildIndexMetaShader, 'build_index_meta');
        this.chunkBoundsPipeline = mk(chunkBoundsShader, 'chunk_bounds');
        this.fusedDedupSetDiff = new GPUFusedDedupSetDiff(device, capacity);
        for (const [name, expr] of Object.entries(JOIN_PROJECTIONS)) {
            this.joinResultBsSoaPipelines.set(
                name as JoinProjName,
                mk(patchWorkgroupSize(joinResultBsSoaShader, this.joinWg).split('__PROJECT__').join(expr), `join_result_bs_soa:${name}`),
            );
        }
    }

    /** 12-byte indirect-dispatch args buffer (also storage-writable so the
     *  args/meta kernels can fill it on GPU). */
    createArgsBuffer(label: string): GPUBuffer {
        return this.device.createBuffer({
            label,
            size: 12,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
        });
    }

    /** One compute pass with GPU-resident dispatch args. */
    dispatchIndirect(
        encoder: GPUCommandEncoder,
        pipeline: GPUComputePipeline,
        entries: { binding: number; buffer: GPUBuffer }[],
        argsBuffer: GPUBuffer,
        stage: string,
    ): void {
        const bindGroup = this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: entries.map(e => ({ binding: e.binding, resource: { buffer: e.buffer } })),
        });
        const pass = encoder.beginComputePass(this.timer?.beginPass(stage) ?? {});
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroupsIndirect(argsBuffer, 0);
        pass.end();
    }

    /** Submit without stalling the host (the V1 point: waits only happen at
     *  readbacks). */
    submitNoWait(encoder: GPUCommandEncoder): void {
        this.stats.submits++;
        this.device.queue.submit([encoder.finish()]);
    }

    /** Queue `buf` for destruction at the next host wait. Safe once the
     *  buffer's last use has been submitted. */
    deferDestroy(buf: GPUBuffer | null | undefined): void {
        if (buf) this.deferred.push(() => buf.destroy());
    }

    deferCleanup(fn: () => void): void {
        this.deferred.push(fn);
    }

    /** Call right after an awaited readback / wait: everything submitted
     *  before it has completed, so deferred buffers are safe to destroy. */
    flushDeferred(): void {
        for (const fn of this.deferred) fn();
        this.deferred = [];
    }

    /** Readback that also flushes deferred destroys and, when the timestamp
     *  budget runs low, the GPU timer (both are only safe after a wait). */
    async readAtSyncPoint(src: GPUBuffer, numWords: number, byteOffset = 0): Promise<Uint32Array> {
        const result = await this.readU32s(src, numWords, byteOffset);
        this.flushDeferred();
        if (this.timer?.needsFlush(400)) {
            await this.timer.flushGpu();
        }
        return result;
    }
}
