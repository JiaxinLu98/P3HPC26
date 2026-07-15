/**
 * GPUSetUnionByKey — GPU-resident set union `A ∪ B` with tuple-equality.
 *
 * Semantics (lex (key, value) compare; inputs must be sorted unique):
 *   Output = A ∪ B, sorted unique. Max output size = |A| + |B| (shrinks by
 *   one per cross-duplicate). In TC's usage, A = bufferFullSorted and
 *   B = newDelta, with B guaranteed disjoint from A by construction
 *   (newDelta came out of set-diff), so cross-dup count is 0 and output
 *   size == |A| + |B| exactly.
 *
 * Intended call pattern (ping-pong to update bufferFullSorted in place):
 *   let fullA = fullSortedKeys1/Values1, fullB = fullSortedKeys2/Values2
 *   each iter:
 *     record(encoder, fullA, newDelta, fullB)
 *     swap(fullA, fullB)   // next iter reads from fullB
 *
 * Pass sequence and scratch layout are IDENTICAL to GPUSetDifferenceByKey
 * except:
 *   - lookback pipeline uses OP_MODE=2 (union) instead of 1 (difference)
 *   - output buffer must be sized for |A| + |B| rather than |A|
 * Everything else (args kernel, DPI pipeline, internal staging, indirect
 * dispatch) is the same.
 */

import { setOpMode } from './utils';
import computeDiagonalsByKeyShader from './balanced_path/common/balanced_path_biased_by_key.wgsl';
import lookbackByKeyShaderBase from './balanced_path/common/by_key/set_availability_decoupled_lookback_by_key.wgsl';
import setOpsArgsShaderBase from './set_ops_args.wgsl';
import { PerfTimer } from '../perf';

const NT = 256;
const VT = 12;
const NV = NT * VT; // 3072 — must match set_availability_...by_key.wgsl + set_ops_args.wgsl

const OP_MODE_UNION = 2;

function setSubgroupsPerWg(shader: string, spw: number): string {
    return shader.replace(
        'const SUBGROUPS_PER_WG: u32 = 8u;',
        `const SUBGROUPS_PER_WG: u32 = ${spw}u;`,
    );
}

export class GPUSetUnionByKey {
    private device: GPUDevice;
    private maxNumWg: number;

    private argsPipeline: GPUComputePipeline;
    private argsLayout: GPUBindGroupLayout;

    private dpiPipeline: GPUComputePipeline;
    private dpiLayout: GPUBindGroupLayout;

    private lookbackPipeline: GPUComputePipeline;
    private lookbackLayout: GPUBindGroupLayout;

    private bufferALen: GPUBuffer;
    private bufferBLen: GPUBuffer;
    private bufferNumWg: GPUBuffer;
    private bufferDpiArgs: GPUBuffer;
    private bufferLookbackArgs: GPUBuffer;
    private bufferDPI: GPUBuffer;
    private bufferState: GPUBuffer;

    /**
     * @param device GPUDevice with `subgroups` feature enabled.
     * @param subgroupSize device.adapterInfo.subgroupSize (32 on NVIDIA).
     * @param maxTotalSize upper bound on |A| + |B| across any single call.
     */
    constructor(device: GPUDevice, subgroupSize: number, maxTotalSize: number) {
        this.device = device;
        this.maxNumWg = Math.max(1, Math.ceil(maxTotalSize / NV));
        const subgroupsPerWg = 256 / subgroupSize;

        // ---------- Args writer pipeline ----------
        this.argsLayout = device.createBindGroupLayout({
            label: 'GPUSetUnionByKey args layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        this.argsPipeline = device.createComputePipeline({
            label: 'GPUSetUnionByKey args pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.argsLayout] }),
            compute: {
                module: device.createShaderModule({
                    code: setSubgroupsPerWg(setOpsArgsShaderBase, subgroupsPerWg),
                }),
                entryPoint: 'write_setops_args',
            },
        });

        // ---------- DPI pipeline (tuple-eq by-key) ----------
        this.dpiLayout = device.createBindGroupLayout({
            label: 'GPUSetUnionByKey DPI layout',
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
            label: 'GPUSetUnionByKey DPI pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.dpiLayout] }),
            compute: {
                module: device.createShaderModule({ code: computeDiagonalsByKeyShader }),
                entryPoint: 'compute_diagonals',
            },
        });

        // ---------- Lookback pipeline (OP_MODE=2 union, tuple-eq by-key) ----------
        this.lookbackLayout = device.createBindGroupLayout({
            label: 'GPUSetUnionByKey lookback layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // a_keys
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // a_values
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // b_keys
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // b_values
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // dpi
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // state
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // output_keys
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // output_values
                { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // total_count
                { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },            // a_length
                { binding: 10, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },           // b_length
                { binding: 11, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },           // num_wg_total
            ],
        });
        this.lookbackPipeline = device.createComputePipeline({
            label: 'GPUSetUnionByKey lookback pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.lookbackLayout] }),
            compute: {
                module: device.createShaderModule({
                    code: setOpMode(lookbackByKeyShaderBase, OP_MODE_UNION),
                }),
                entryPoint: 'decoupled_lookback_by_key_kernel',
            },
        });

        // ---------- Scratch buffers ----------
        const u = GPUBufferUsage;
        this.bufferALen = device.createBuffer({
            label: 'GPUSetUnionByKey a_len staging',
            size: 4,
            usage: u.STORAGE | u.UNIFORM | u.COPY_DST,
        });
        this.bufferBLen = device.createBuffer({
            label: 'GPUSetUnionByKey b_len staging',
            size: 4,
            usage: u.STORAGE | u.UNIFORM | u.COPY_DST,
        });
        this.bufferNumWg = device.createBuffer({
            label: 'GPUSetUnionByKey num_wg',
            size: 4,
            usage: u.STORAGE | u.UNIFORM | u.COPY_DST,
        });
        this.bufferDpiArgs = device.createBuffer({
            label: 'GPUSetUnionByKey dpi dispatch args',
            size: 12,
            usage: u.STORAGE | u.INDIRECT,
        });
        this.bufferLookbackArgs = device.createBuffer({
            label: 'GPUSetUnionByKey lookback dispatch args',
            size: 12,
            usage: u.STORAGE | u.INDIRECT,
        });
        this.bufferDPI = device.createBuffer({
            label: 'GPUSetUnionByKey DPI buffer',
            size: 2 * (this.maxNumWg + 1) * 4,
            usage: u.STORAGE,
        });
        this.bufferState = device.createBuffer({
            label: 'GPUSetUnionByKey decoupled-lookback state',
            size: this.maxNumWg * 4,
            usage: u.STORAGE | u.COPY_DST,
        });
    }

    /**
     * Records one union computation `outKeys/outValues = aKeys/aValues ∪ bKeys/bValues`
     * into `encoder`. Inputs must be sorted lex by (key, value) and internally
     * unique. Output is sorted lex by (key, value) and unique. Cross-duplicates
     * between A and B are deduplicated (A's copy kept).
     *
     * Caller MUST NOT pass outKeys/outValues as the same buffer as any input —
     * WebGPU disallows read+write aliasing within a single pass. For in-place
     * update of a "full" buffer, use ping-pong: swap two pairs of buffers each
     * iter.
     *
     * Caller-buffer usage requirements (same as GPUSetDifferenceByKey):
     *   aKeys/aValues/bKeys/bValues/outKeys/outValues: STORAGE
     *   aSize/bSize: COPY_SRC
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
        const stage = stageName ?? 'setUnion';

        encoder.copyBufferToBuffer(aSize, 0, this.bufferALen, 0, 4);
        encoder.copyBufferToBuffer(bSize, 0, this.bufferBLen, 0, 4);

        encoder.clearBuffer(this.bufferState, 0, this.maxNumWg * 4);
        encoder.clearBuffer(outSize, 0, 4);

        // --- Args writer ---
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

        // --- DPI ---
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
            // DPI and lookback share the same stage name (see GPUSetDifferenceByKey).
            const pass = encoder.beginComputePass(timer?.beginPass(stage));
            pass.setPipeline(this.dpiPipeline);
            pass.setBindGroup(0, dpiBindGroup);
            pass.dispatchWorkgroupsIndirect(this.bufferDpiArgs, 0);
            pass.end();
        }

        // --- Lookback ---
        const lookbackBindGroup = device.createBindGroup({
            layout: this.lookbackLayout,
            entries: [
                { binding: 0, resource: { buffer: aKeys } },
                { binding: 1, resource: { buffer: aValues } },
                { binding: 2, resource: { buffer: bKeys } },
                { binding: 3, resource: { buffer: bValues } },
                { binding: 4, resource: { buffer: this.bufferDPI } },
                { binding: 5, resource: { buffer: this.bufferState } },
                { binding: 6, resource: { buffer: outKeys } },
                { binding: 7, resource: { buffer: outValues } },
                { binding: 8, resource: { buffer: outSize } },
                { binding: 9, resource: { buffer: this.bufferALen } },
                { binding: 10, resource: { buffer: this.bufferBLen } },
                { binding: 11, resource: { buffer: this.bufferNumWg } },
            ],
        });
        {
            const pass = encoder.beginComputePass(timer?.beginPass(stage));
            pass.setPipeline(this.lookbackPipeline);
            pass.setBindGroup(0, lookbackBindGroup);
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
        this.bufferState.destroy();
    }
}
