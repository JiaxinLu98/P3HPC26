/**
 * GPUMergeDisjointByKey — GPU-resident sorted merge of two DISJOINT
 * lex-sorted (key, value) sequences A and B into output C = A ⊎ B.
 *
 * Specialisation of GPUSetUnionByKey for the case A ∩ B = ∅. In TC's
 * set-ops path this is always true: setUnion's B input is `newDelta`,
 * which is set-diff's output `delta \ Full`, and setUnion's A input is
 * `Full` itself — so A and B can't share tuples by construction.
 *
 * Wins vs the general union kernel:
 *   - No `state` buffer (no decoupled-lookback chain).
 *   - No workgroup-level scan (per-thread output position is statically
 *     known from balanced-path's (a_idx, b_idx)).
 *   - No `total_count` atomic write — output size is `aSize + bSize`,
 *     written by a 1-thread `add_sizes` kernel right after the args
 *     kernel.
 *   - Fewer compute passes: 4 (args, addSize, DPI, merge) vs union's 5
 *     (args, clearState, DPI, lookback, lookback writes total atomically).
 *
 * Reuses:
 *   - `balanced_path_biased_by_key.wgsl` (DPI compute_diagonals — same
 *     as GPUSetDifferenceByKey / GPUSetUnionByKey).
 *   - `set_ops_args.wgsl` (computes num_wg + DPI/lookback dispatch args).
 */

import computeDiagonalsByKeyShader from './balanced_path/common/balanced_path_biased_by_key.wgsl';
import mergeDisjointByKeyShader from './balanced_path/common/by_key/merge_disjoint_by_key.wgsl';
import setOpsArgsShaderBase from './set_ops_args.wgsl';
import addSizesShader from './add_sizes.wgsl';
import { PerfTimer } from '../perf';

const NT = 256;
const VT = 12;
const NV = NT * VT;

function setSubgroupsPerWg(shader: string, spw: number): string {
    return shader.replace(
        'const SUBGROUPS_PER_WG: u32 = 8u;',
        `const SUBGROUPS_PER_WG: u32 = ${spw}u;`,
    );
}

export class GPUMergeDisjointByKey {
    private device: GPUDevice;
    private maxNumWg: number;

    private argsPipeline: GPUComputePipeline;
    private argsLayout: GPUBindGroupLayout;

    private addSizesPipeline: GPUComputePipeline;
    private addSizesLayout: GPUBindGroupLayout;

    private dpiPipeline: GPUComputePipeline;
    private dpiLayout: GPUBindGroupLayout;

    private mergePipeline: GPUComputePipeline;
    private mergeLayout: GPUBindGroupLayout;

    // Internal scratch (reused per call).
    private bufferALen: GPUBuffer;
    private bufferBLen: GPUBuffer;
    private bufferNumWg: GPUBuffer;
    private bufferDpiArgs: GPUBuffer;
    private bufferLookbackArgs: GPUBuffer;
    private bufferDPI: GPUBuffer;

    constructor(device: GPUDevice, subgroupSize: number, maxTotalSize: number) {
        this.device = device;
        this.maxNumWg = Math.max(1, Math.ceil(maxTotalSize / NV));
        const subgroupsPerWg = 256 / subgroupSize;

        // ---- Args writer (5 bindings: aSize, bSize, numWg, dpiArgs, lookbackArgs) ----
        this.argsLayout = device.createBindGroupLayout({
            label: 'GPUMergeDisjointByKey args layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        this.argsPipeline = device.createComputePipeline({
            label: 'GPUMergeDisjointByKey args pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.argsLayout] }),
            compute: {
                module: device.createShaderModule({
                    code: setSubgroupsPerWg(setOpsArgsShaderBase, subgroupsPerWg),
                }),
                entryPoint: 'write_setops_args',
            },
        });

        // ---- add_sizes (3 bindings: aSize, bSize, outSize) ----
        this.addSizesLayout = device.createBindGroupLayout({
            label: 'GPUMergeDisjointByKey addSizes layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        this.addSizesPipeline = device.createComputePipeline({
            label: 'GPUMergeDisjointByKey addSizes pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.addSizesLayout] }),
            compute: {
                module: device.createShaderModule({ code: addSizesShader }),
                entryPoint: 'add_sizes',
            },
        });

        // ---- DPI (8 bindings, shared with set-diff/set-union) ----
        this.dpiLayout = device.createBindGroupLayout({
            label: 'GPUMergeDisjointByKey DPI layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // a_keys
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // b_keys
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // dpi
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },            // a_length
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },            // b_length
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },            // num_wg
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // a_values
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // b_values
            ],
        });
        this.dpiPipeline = device.createComputePipeline({
            label: 'GPUMergeDisjointByKey DPI pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.dpiLayout] }),
            compute: {
                module: device.createShaderModule({ code: computeDiagonalsByKeyShader }),
                entryPoint: 'compute_diagonals',
            },
        });

        // ---- Merge (10 bindings — no state, no total_count) ----
        this.mergeLayout = device.createBindGroupLayout({
            label: 'GPUMergeDisjointByKey merge layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // a_keys
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // a_values
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // b_keys
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // b_values
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // dpi
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // output_keys
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // output_values
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },            // a_length
                { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },            // b_length
                { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },            // num_wg_total
            ],
        });
        this.mergePipeline = device.createComputePipeline({
            label: 'GPUMergeDisjointByKey merge pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.mergeLayout] }),
            compute: {
                module: device.createShaderModule({ code: mergeDisjointByKeyShader }),
                entryPoint: 'merge_disjoint_by_key_kernel',
            },
        });

        // ---- Scratch ----
        const u = GPUBufferUsage;
        this.bufferALen = device.createBuffer({
            label: 'GPUMergeDisjointByKey a_len staging',
            size: 4,
            usage: u.STORAGE | u.UNIFORM | u.COPY_DST,
        });
        this.bufferBLen = device.createBuffer({
            label: 'GPUMergeDisjointByKey b_len staging',
            size: 4,
            usage: u.STORAGE | u.UNIFORM | u.COPY_DST,
        });
        this.bufferNumWg = device.createBuffer({
            label: 'GPUMergeDisjointByKey num_wg',
            size: 4,
            usage: u.STORAGE | u.UNIFORM | u.COPY_DST,
        });
        this.bufferDpiArgs = device.createBuffer({
            label: 'GPUMergeDisjointByKey dpi dispatch args',
            size: 12,
            usage: u.STORAGE | u.INDIRECT,
        });
        this.bufferLookbackArgs = device.createBuffer({
            label: 'GPUMergeDisjointByKey merge dispatch args',
            size: 12,
            usage: u.STORAGE | u.INDIRECT,
        });
        this.bufferDPI = device.createBuffer({
            label: 'GPUMergeDisjointByKey DPI buffer',
            size: 2 * (this.maxNumWg + 1) * 4,
            usage: u.STORAGE,
        });
    }

    /**
     * Records the disjoint merge into `encoder`. Caller MUST guarantee that A
     * and B share no tuples (no (key, value) pair appears in both); the kernel
     * does NOT detect or dedup cross-duplicates.
     *
     * outSize is overwritten with aSize + bSize via a tiny add-sizes kernel.
     *
     * Caller-buffer usage flags:
     *   aKeys/aValues/bKeys/bValues/outKeys/outValues: STORAGE
     *   aSize/bSize: STORAGE | COPY_SRC (we both bind them as read-only-storage
     *                                   and copy them into UNIFORM staging)
     *   outSize: STORAGE | COPY_DST
     */
    record(
        encoder: GPUCommandEncoder,
        aKeys: GPUBuffer, aValues: GPUBuffer, aSize: GPUBuffer,
        bKeys: GPUBuffer, bValues: GPUBuffer, bSize: GPUBuffer,
        outKeys: GPUBuffer, outValues: GPUBuffer, outSize: GPUBuffer,
        timer?: PerfTimer, stageName?: string,
    ): void {
        const device = this.device;
        const stage = stageName ?? 'mergeDisjoint';

        // Stage caller sizes into internal uniforms.
        encoder.copyBufferToBuffer(aSize, 0, this.bufferALen, 0, 4);
        encoder.copyBufferToBuffer(bSize, 0, this.bufferBLen, 0, 4);

        // ---- Args + addSizes passes ----
        const argsBindGroup = device.createBindGroup({
            layout: this.argsLayout,
            entries: [
                { binding: 0, resource: { buffer: this.bufferALen } },
                { binding: 1, resource: { buffer: this.bufferBLen } },
                { binding: 2, resource: { buffer: this.bufferNumWg } },
                { binding: 3, resource: { buffer: this.bufferDpiArgs } },
                { binding: 4, resource: { buffer: this.bufferLookbackArgs } },
            ],
        });
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.argsPipeline);
            pass.setBindGroup(0, argsBindGroup);
            pass.dispatchWorkgroups(1);
            pass.end();
        }

        const addSizesBindGroup = device.createBindGroup({
            layout: this.addSizesLayout,
            entries: [
                { binding: 0, resource: { buffer: aSize } },
                { binding: 1, resource: { buffer: bSize } },
                { binding: 2, resource: { buffer: outSize } },
            ],
        });
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.addSizesPipeline);
            pass.setBindGroup(0, addSizesBindGroup);
            pass.dispatchWorkgroups(1);
            pass.end();
        }

        // ---- DPI (indirect) ----
        const dpiBindGroup = device.createBindGroup({
            layout: this.dpiLayout,
            entries: [
                { binding: 0, resource: { buffer: aKeys } },
                { binding: 1, resource: { buffer: bKeys } },
                { binding: 2, resource: { buffer: this.bufferDPI } },
                { binding: 3, resource: { buffer: this.bufferALen } },
                { binding: 4, resource: { buffer: this.bufferBLen } },
                { binding: 5, resource: { buffer: this.bufferNumWg } },
                { binding: 6, resource: { buffer: aValues } },
                { binding: 7, resource: { buffer: bValues } },
            ],
        });
        {
            const pass = encoder.beginComputePass(timer?.beginPass(stage));
            pass.setPipeline(this.dpiPipeline);
            pass.setBindGroup(0, dpiBindGroup);
            pass.dispatchWorkgroupsIndirect(this.bufferDpiArgs, 0);
            pass.end();
        }

        // ---- Merge (indirect) ----
        const mergeBindGroup = device.createBindGroup({
            layout: this.mergeLayout,
            entries: [
                { binding: 0, resource: { buffer: aKeys } },
                { binding: 1, resource: { buffer: aValues } },
                { binding: 2, resource: { buffer: bKeys } },
                { binding: 3, resource: { buffer: bValues } },
                { binding: 4, resource: { buffer: this.bufferDPI } },
                { binding: 5, resource: { buffer: outKeys } },
                { binding: 6, resource: { buffer: outValues } },
                { binding: 7, resource: { buffer: this.bufferALen } },
                { binding: 8, resource: { buffer: this.bufferBLen } },
                { binding: 9, resource: { buffer: this.bufferNumWg } },
            ],
        });
        {
            const pass = encoder.beginComputePass(timer?.beginPass(stage));
            pass.setPipeline(this.mergePipeline);
            pass.setBindGroup(0, mergeBindGroup);
            pass.dispatchWorkgroupsIndirect(this.bufferLookbackArgs, 0);
            pass.end();
        }
    }

    destroy(): void {
        this.bufferALen.destroy();
        this.bufferBLen.destroy();
        this.bufferNumWg.destroy();
        this.bufferDpiArgs.destroy();
        this.bufferLookbackArgs.destroy();
        this.bufferDPI.destroy();
    }
}
