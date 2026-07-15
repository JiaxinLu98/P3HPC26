/**
 * GPUFusedDedupSetDiff — Phase B fusion of dedup_ordered + split + setDifference.
 *
 * Replaces 3 separate stages with a single merge-walk kernel:
 *   - reads sorted bufferNewT (packed (src, dst), may have duplicates)
 *   - reads sorted unique bufferFullSorted{Keys,Values} (set difference filter)
 *   - writes sorted unique not-in-Full tuples to bufferNewDelta{Keys,Values}
 *   - stamps bufferNewDeltaSize with the count
 *
 * One kernel pass + one args-writer pass = 2 compute passes, vs the
 * 7 dispatches of the original (dedup_ordered + split + setDifference) chain.
 *
 * Internally: BLOCKED layout (NT=256 threads × VT=12 entries) with per-WG scan
 * + Merrill/Garland decoupled-lookback chain for global output offsets. Per
 * tuple: 1 adjacent-dedup compare + 1 lex binary search of Full
 * (`O(log |Full|)` reads of fullKeys + fullValues).
 *
 * Pre-conditions:
 *   - bufferNewT is lex-sorted.
 *   - bufferFullSortedKeys/Values are sorted unique by lex (key, value).
 *   - bufferNewDeltaSize must be cleared by the caller (only the LAST WG writes it).
 */

import fusedShader from './fused_dedup_setdiff.wgsl';
import dedupOrderedArgs from '../update/dedup_ordered_args.wgsl';
import { PerfTimer } from '../perf';

const NV = 256 * 12;  // = 3072, matches the kernel's NT*VT

export class GPUFusedDedupSetDiff {
    private device: GPUDevice;
    private maxNumWg: number;

    public fusedPipeline: GPUComputePipeline;
    public fusedLayout: GPUBindGroupLayout;

    private argsPipeline: GPUComputePipeline;
    private argsLayout: GPUBindGroupLayout;

    /** Decoupled-lookback flags, one u32 per WG. Cleared per call. */
    private bufferState: GPUBuffer;
    /** Indirect dispatch args (wgX, wgY, 1) for the fused kernel. */
    private bufferArgs: GPUBuffer;
    /** UNIFORM-bindable copy of bufferNewTSize. */
    private bufferNewTSizeUniform: GPUBuffer;
    /** UNIFORM-bindable copy of bufferFullSortedSize[fs]. */
    private bufferFullSizeUniform: GPUBuffer;

    /**
     * @param device     GPUDevice
     * @param maxCount   upper bound on bufferNewTSize across any record() call.
     *                   Used to size the state buffer.
     */
    constructor(device: GPUDevice, maxCount: number) {
        this.device = device;
        this.maxNumWg = Math.max(1, Math.ceil(maxCount / NV));

        // ---- Fused pipeline (10 bindings; Phase C split-input format) ----
        this.fusedLayout = device.createBindGroupLayout({
            label: 'GPUFusedDedupSetDiff fused layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // newTKeys (src)
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // newTValues (dst)
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },            // newT_size
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // fullKeys
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // fullValues
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },            // full_size
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // outKeys
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // outValues
                { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // outSize
                { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },            // state
            ],
        });
        this.fusedPipeline = device.createComputePipeline({
            label: 'GPUFusedDedupSetDiff fused pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.fusedLayout] }),
            compute: {
                module: device.createShaderModule({ code: fusedShader }),
                entryPoint: 'fused_dedup_setdiff',
            },
        });

        // ---- Args writer (reuses dedup_ordered_args, NV=3072) ----
        this.argsLayout = device.createBindGroupLayout({
            label: 'GPUFusedDedupSetDiff args layout',
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // count_src
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },           // args
            ],
        });
        this.argsPipeline = device.createComputePipeline({
            label: 'GPUFusedDedupSetDiff args pipeline',
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.argsLayout] }),
            compute: {
                module: device.createShaderModule({ code: dedupOrderedArgs }),
                entryPoint: 'write_dedup_ordered_args',
            },
        });

        // ---- Internal scratch ----
        const u = GPUBufferUsage;
        this.bufferState = device.createBuffer({
            label: 'GPUFusedDedupSetDiff state',
            size: this.maxNumWg * 4,
            usage: u.STORAGE | u.COPY_DST,
        });
        this.bufferArgs = device.createBuffer({
            label: 'GPUFusedDedupSetDiff indirect args',
            size: 12,
            usage: u.STORAGE | u.INDIRECT,
        });
        this.bufferNewTSizeUniform = device.createBuffer({
            label: 'GPUFusedDedupSetDiff newT_size uniform',
            size: 4,
            usage: u.UNIFORM | u.COPY_DST,
        });
        this.bufferFullSizeUniform = device.createBuffer({
            label: 'GPUFusedDedupSetDiff full_size uniform',
            size: 4,
            usage: u.UNIFORM | u.COPY_DST,
        });
    }

    /**
     * Records the fused kernel into `encoder`.
     *
     * Caller responsibilities:
     *   - bufferNewT must be lex-sorted (per-iter sort already does this).
     *   - bufferFullSortedKeys/Values must be sorted unique.
     *   - bufferNewDeltaSize must be cleared to 0 in the encoder before this call
     *     (recordOneIter's stage (0) already clears bufferNewDeltaSize).
     *
     * Pipeline:
     *   1. Stage bufferNewTSize + bufferFullSortedSize into UNIFORM staging.
     *   2. Clear state buffer (decoupled-lookback flags).
     *   3. Args kernel: writes (wgX, wgY, 1) for ceil(newTSize / NV) WGs.
     *   4. Fused kernel (indirect dispatch): per-tuple dedup + set-diff lex
     *      binary search + decoupled-lookback prefix sum + scatter.
     */
    record(
        encoder: GPUCommandEncoder,
        bufferNewTKeys: GPUBuffer,
        bufferNewTValues: GPUBuffer,
        bufferNewTSize: GPUBuffer,
        bufferFullKeys: GPUBuffer,
        bufferFullValues: GPUBuffer,
        bufferFullSize: GPUBuffer,
        bufferOutKeys: GPUBuffer,
        bufferOutValues: GPUBuffer,
        bufferOutSize: GPUBuffer,
        timer?: PerfTimer,
        stageName?: string,
    ): void {
        const device = this.device;
        const stage = stageName ?? 'dedup+split+setDifference';

        // 1. Stage sizes into UNIFORM-bindable copies.
        encoder.copyBufferToBuffer(bufferNewTSize, 0, this.bufferNewTSizeUniform, 0, 4);
        encoder.copyBufferToBuffer(bufferFullSize, 0, this.bufferFullSizeUniform, 0, 4);

        // 2. Clear lookback state (required for correctness).
        encoder.clearBuffer(this.bufferState, 0, this.maxNumWg * 4);

        // 3. Args kernel: count → (wgX, wgY, 1).
        const argsBindGroup = device.createBindGroup({
            layout: this.argsLayout,
            entries: [
                { binding: 0, resource: { buffer: bufferNewTSize } },
                { binding: 1, resource: { buffer: this.bufferArgs } },
            ],
        });
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.argsPipeline);
            pass.setBindGroup(0, argsBindGroup);
            pass.dispatchWorkgroups(1);
            pass.end();
        }

        // 4. Fused kernel (indirect dispatch).
        const fusedBindGroup = device.createBindGroup({
            layout: this.fusedLayout,
            entries: [
                { binding: 0, resource: { buffer: bufferNewTKeys } },
                { binding: 1, resource: { buffer: bufferNewTValues } },
                { binding: 2, resource: { buffer: this.bufferNewTSizeUniform } },
                { binding: 3, resource: { buffer: bufferFullKeys } },
                { binding: 4, resource: { buffer: bufferFullValues } },
                { binding: 5, resource: { buffer: this.bufferFullSizeUniform } },
                { binding: 6, resource: { buffer: bufferOutKeys } },
                { binding: 7, resource: { buffer: bufferOutValues } },
                { binding: 8, resource: { buffer: bufferOutSize } },
                { binding: 9, resource: { buffer: this.bufferState } },
            ],
        });
        {
            const pass = encoder.beginComputePass(timer?.beginPass(stage));
            pass.setPipeline(this.fusedPipeline);
            pass.setBindGroup(0, fusedBindGroup);
            pass.dispatchWorkgroupsIndirect(this.bufferArgs, 0);
            pass.end();
        }
    }

    destroy(): void {
        this.bufferState.destroy();
        this.bufferArgs.destroy();
        this.bufferNewTSizeUniform.destroy();
        this.bufferFullSizeUniform.destroy();
    }
}
