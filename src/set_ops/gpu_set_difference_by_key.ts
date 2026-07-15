/**
 * GPUSetDifferenceByKey — GPU-resident set difference `A \ B` with tuple-equality.
 *
 * All data stays on the GPU: inputs are caller-owned GPUBuffers, outputs are
 * caller-owned GPUBuffers, sizes are u32 GPUBuffers (read/written on GPU),
 * and workgroup counts are computed inside the args kernel so we can use
 * `dispatchWorkgroupsIndirect`. No CPU roundtrips per call — fits cleanly
 * inside a batched command encoder (the same pattern as the Tier-6 hash path).
 *
 * Pass sequence per `record()`:
 *   1. clearBuffer(state, outSize)     — prep for atomic lookback / writes
 *   2. copyBufferToBuffer(aSize → bufferALen, bSize → bufferBLen)
 *      — uniform staging (caller's sizes may lack UNIFORM usage flag)
 *   3. args kernel                      — writes numWg + DPI/lookback dispatch args
 *   4. DPI indirect dispatch            — tuple-eq by-key compute_diagonals
 *   5. Lookback indirect dispatch       — tuple-eq by-key OP_MODE=1
 *
 * Pre-allocated scratch buffers (lifetime = wrapper instance):
 *   bufferALen, bufferBLen             4 B each (STORAGE | UNIFORM | COPY_DST)
 *   bufferNumWg                        4 B       (STORAGE | UNIFORM | COPY_DST)
 *   bufferDpiArgs                     12 B       (STORAGE | INDIRECT)
 *   bufferLookbackArgs                12 B       (STORAGE | INDIRECT)
 *   bufferDPI                          2 × (maxNumWg+1) × 4 B (STORAGE)
 *   bufferState                        maxNumWg × 4 B         (STORAGE | COPY_DST)
 */

import { setOpMode } from './utils';
import computeDiagonalsByKeyShader from './balanced_path/common/balanced_path_biased_by_key.wgsl';
import lookbackByKeyShaderBase from './balanced_path/common/by_key/set_availability_decoupled_lookback_by_key.wgsl';
import setOpsArgsShaderBase from './set_ops_args.wgsl';
import { PerfTimer } from '../perf';

const NT = 256;
const VT = 12;
const NV = NT * VT; // 3072 — must match both set_availability_...by_key.wgsl and set_ops_args.wgsl

const OP_MODE_DIFFERENCE = 1;

/** Replace the SUBGROUPS_PER_WG compile-time const in set_ops_args.wgsl. */
function setSubgroupsPerWg(shader: string, spw: number): string {
    return shader.replace(
        'const SUBGROUPS_PER_WG: u32 = 8u;',
        `const SUBGROUPS_PER_WG: u32 = ${spw}u;`,
    );
}

export class GPUSetDifferenceByKey {
    private device: GPUDevice;
    private maxNumWg: number;

    private argsPipeline: GPUComputePipeline;
    private argsLayout: GPUBindGroupLayout;

    private dpiPipeline: GPUComputePipeline;
    private dpiLayout: GPUBindGroupLayout;

    private lookbackPipeline: GPUComputePipeline;
    private lookbackLayout: GPUBindGroupLayout;

    // Scratch buffers (reused every call).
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
     *        DPI dispatch uses DPI_WG_SIZE(256) / subgroupSize subgroups per workgroup.
     * @param maxTotalSize upper bound on |A| + |B| across any single call to this
     *        wrapper. Used to size bufferDPI / bufferState for worst case.
     */
    constructor(device: GPUDevice, subgroupSize: number, maxTotalSize: number) {
        this.device = device;
        this.maxNumWg = Math.max(1, Math.ceil(maxTotalSize / NV));
        const subgroupsPerWg = 256 / subgroupSize;

        // ---------- Args writer pipeline ----------
        this.argsLayout = device.createBindGroupLayout({
            label: 'GPUSetDifferenceByKey args layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // aSize src
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // bSize src
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // numWg out
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // dpi args
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // lookback args
            ],
        });
        this.argsPipeline = device.createComputePipeline({
            label: 'GPUSetDifferenceByKey args pipeline',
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
            label: 'GPUSetDifferenceByKey DPI layout',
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
            label: 'GPUSetDifferenceByKey DPI pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.dpiLayout] }),
            compute: {
                module: device.createShaderModule({ code: computeDiagonalsByKeyShader }),
                entryPoint: 'compute_diagonals',
            },
        });

        // ---------- Lookback pipeline (OP_MODE=1 difference, tuple-eq by-key) ----------
        this.lookbackLayout = device.createBindGroupLayout({
            label: 'GPUSetDifferenceByKey lookback layout',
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
            label: 'GPUSetDifferenceByKey lookback pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.lookbackLayout] }),
            compute: {
                module: device.createShaderModule({
                    code: setOpMode(lookbackByKeyShaderBase, OP_MODE_DIFFERENCE),
                }),
                entryPoint: 'decoupled_lookback_by_key_kernel',
            },
        });

        // ---------- Scratch buffers ----------
        const u = GPUBufferUsage;
        this.bufferALen = device.createBuffer({
            label: 'GPUSetDifferenceByKey a_len staging',
            size: 4,
            usage: u.STORAGE | u.UNIFORM | u.COPY_DST,
        });
        this.bufferBLen = device.createBuffer({
            label: 'GPUSetDifferenceByKey b_len staging',
            size: 4,
            usage: u.STORAGE | u.UNIFORM | u.COPY_DST,
        });
        this.bufferNumWg = device.createBuffer({
            label: 'GPUSetDifferenceByKey num_wg',
            size: 4,
            usage: u.STORAGE | u.UNIFORM | u.COPY_DST,
        });
        this.bufferDpiArgs = device.createBuffer({
            label: 'GPUSetDifferenceByKey dpi dispatch args',
            size: 12,
            usage: u.STORAGE | u.INDIRECT,
        });
        this.bufferLookbackArgs = device.createBuffer({
            label: 'GPUSetDifferenceByKey lookback dispatch args',
            size: 12,
            usage: u.STORAGE | u.INDIRECT,
        });
        this.bufferDPI = device.createBuffer({
            label: 'GPUSetDifferenceByKey DPI buffer',
            size: 2 * (this.maxNumWg + 1) * 4,
            usage: u.STORAGE,
        });
        this.bufferState = device.createBuffer({
            label: 'GPUSetDifferenceByKey decoupled-lookback state',
            size: this.maxNumWg * 4,
            usage: u.STORAGE | u.COPY_DST,
        });
    }

    /**
     * Records one set-difference computation `outKeys/outValues = aKeys/aValues \ bKeys/bValues`
     * into `encoder`. Inputs must be sorted lex by (key, value) and internally
     * unique. Output is sorted lex by (key, value) and unique. `outSize` is
     * overwritten with the number of tuples produced.
     *
     * Caller-buffer usage requirements:
     *   aKeys/aValues/bKeys/bValues/outKeys/outValues: STORAGE (read / read-write as applicable)
     *   aSize/bSize: COPY_SRC (we stage into an internal uniform)
     *   outSize: STORAGE | COPY_DST (kernel atomic-writes, we pre-clear)
     *
     * All input GPUBuffers are bound at record time — no device.queue usage,
     * no mapAsync, no CPU fence.
     */
    record(
        encoder: GPUCommandEncoder,
        aKeys: GPUBuffer, aValues: GPUBuffer, aSize: GPUBuffer,
        bKeys: GPUBuffer, bValues: GPUBuffer, bSize: GPUBuffer,
        outKeys: GPUBuffer, outValues: GPUBuffer, outSize: GPUBuffer,
        timer?: PerfTimer, stageName?: string,
    ): void {
        const device = this.device;
        const stage = stageName ?? 'setDifference';

        // --- Stage caller sizes into internal uniforms ---
        encoder.copyBufferToBuffer(aSize, 0, this.bufferALen, 0, 4);
        encoder.copyBufferToBuffer(bSize, 0, this.bufferBLen, 0, 4);

        // --- Pre-clear state and output size ---
        encoder.clearBuffer(this.bufferState, 0, this.maxNumWg * 4);
        encoder.clearBuffer(outSize, 0, 4);

        // --- Args writer pass ---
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

        // --- DPI pass (indirect dispatch) ---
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
            // DPI and lookback share the same stage name so the per-stage GPU
            // timing report aggregates them as one "setDifference" line — they
            // are always paired and the user just wants total set-diff time.
            const pass = encoder.beginComputePass(timer?.beginPass(stage));
            pass.setPipeline(this.dpiPipeline);
            pass.setBindGroup(0, dpiBindGroup);
            pass.dispatchWorkgroupsIndirect(this.bufferDpiArgs, 0);
            pass.end();
        }

        // --- Lookback pass (indirect dispatch) ---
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
