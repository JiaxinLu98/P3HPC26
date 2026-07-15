/*
    This file implements a gpu version of radix sort. A good introduction to general purpose radix sort can
    be found here: http://www.codercorner.com/RadixSortRevisited.htm

    The gpu radix sort implemented here is a re-implementation of the Vulkan radix sort found in the fuchsia repos: https://fuchsia.googlesource.com/fuchsia/+/refs/heads/main/src/graphics/lib/compute/radix_sort/
    Currently only the sorting for 32-bit key-value pairs is implemented

    All shaders can be found in radix_sort.wgsl
*/
import radix_sort from "./radix_sort.wgsl";
import { PerfTimer } from "../perf";

// IMPORTANT: the following constants have to be synced with the numbers in radix_sort.wgsl

/// workgroup size of histogram shader
const HISTOGRAM_WG_SIZE = 256;

/// one thread operates on 2 prefixes at the same time
const PREFIX_WG_SIZE = 1 << 7;

/// scatter compute shader work group size
const SCATTER_WG_SIZE = 1 << 8;

/// we sort 8 bits per pass
const RS_RADIX_LOG2 = 8;

/// 256 entries into the radix table
const RS_RADIX_SIZE = 1 << RS_RADIX_LOG2;

/// TODO describe me
const RS_HISTOGRAM_BLOCK_ROWS = 15;

/// DO NOT CHANGE, shader assume this!!!
const RS_SCATTER_BLOCK_ROWS = RS_HISTOGRAM_BLOCK_ROWS;

/// number of elements scattered by one work group
const SCATTER_BLOCK_KVS = HISTOGRAM_WG_SIZE * RS_SCATTER_BLOCK_ROWS;

/// number of elements scattered by one work group
const HISTO_BLOCK_KVS = HISTOGRAM_WG_SIZE * RS_HISTOGRAM_BLOCK_ROWS;

/// bytes per value
/// currently only 4 byte values are allowed
const BYTES_PER_PAYLOAD_ELEM = 4;

/// Default sort width — full 32-bit. Can be overridden via the GPUSorter
/// constructor's `radixBits` parameter (16, 24, or 32). Each step down skips
/// one 8-bit scatter pass, saving ~25-33% sort time.
///   16-bit: 2 passes — safe when keys < 2^16 (= 65,536)
///   24-bit: 3 passes — safe when keys < 2^24 (= 16,777,216)
///   32-bit: 4 passes — full range (default)
/// Buffer sizing always uses the 32-bit maximum (RS_KEYVAL_SIZE_MAX) so a
/// single GPUSorter instance can be reconstructed at a different radixBits
/// without re-sizing the buffer pool.
export type RadixBits = 16 | 24 | 32;
const DEFAULT_RADIX_BITS: RadixBits = 32;
/// max number of internal radix passes (used for shader buffer sizing — keep at 4)
const RS_KEYVAL_SIZE_MAX = 32 / RS_RADIX_LOG2;

export class GPUSorter {
    zeroPipeline: GPUComputePipeline;
    histogramPipeline: GPUComputePipeline;
    prefixPipeline: GPUComputePipeline;
    scatterEvenPipeline: GPUComputePipeline;
    scatterOddPipeline: GPUComputePipeline;
    device: GPUDevice;
    bindGroupLayout: GPUBindGroupLayout;
    /// width of the sort key in bits (16, 24, or 32). Determines numPasses below.
    public readonly radixBits: RadixBits;
    /// number of radix passes performed per sort (radixBits / 8 — 2, 3, or 4).
    public readonly numPasses: number;

    constructor(device: GPUDevice, subgroupSize: number, radixBits: RadixBits = DEFAULT_RADIX_BITS) {
        this.device = device;
        this.radixBits = radixBits;
        this.numPasses = radixBits / RS_RADIX_LOG2;  // 2 for 16-bit, 3 for 24-bit, 4 for 32-bit
        const RS_KEYVAL_SIZE = this.numPasses;
        let histogram_sg_size = subgroupSize;
        let rs_sweep_0_size = Math.floor(RS_RADIX_SIZE / histogram_sg_size);
        let rs_sweep_1_size = Math.floor(rs_sweep_0_size / histogram_sg_size);
        let rs_sweep_2_size = Math.floor(rs_sweep_1_size / histogram_sg_size);
        let rs_sweep_size = rs_sweep_0_size + rs_sweep_1_size + rs_sweep_2_size;
        let _rs_smem_phase_1 = RS_RADIX_SIZE + RS_RADIX_SIZE + rs_sweep_size;
        let rs_smem_phase_2 = RS_RADIX_SIZE + RS_SCATTER_BLOCK_ROWS * SCATTER_WG_SIZE;
        // rs_smem_phase_2 will always be larger, so always use phase2
        let rs_mem_dwords = rs_smem_phase_2;
        let rs_mem_sweep_0_offset = 0;
        let rs_mem_sweep_1_offset = rs_mem_sweep_0_offset + rs_sweep_0_size;
        let rs_mem_sweep_2_offset = rs_mem_sweep_1_offset + rs_sweep_1_size;
        // console.log(rs_mem_sweep_2_offset);

        this.bindGroupLayout = this.device.createBindGroupLayout({
            label: "radix sort bind group layout",
            entries: [
                {
                    binding: 0,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: "storage" }
                },
                {
                    binding: 1,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: "storage" }
                },
                {
                    binding: 2,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: "storage" }
                },
                {
                    binding: 3,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: "storage" }
                },
                {
                    binding: 4,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: "storage" }
                },
                {
                    binding: 5,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: "storage" }
                },
            ]
        });
        const pipelineLayout = this.device.createPipelineLayout({
            label: "radix sort pipeline layout",
            bindGroupLayouts: [this.bindGroupLayout],
        });
        let shader_code = `
        const histogram_sg_size: u32 = ${histogram_sg_size}u;
        const histogram_wg_size: u32 = ${HISTOGRAM_WG_SIZE}u;
        const rs_radix_log2: u32 = ${RS_RADIX_LOG2}u;
        const rs_radix_size: u32 = ${RS_RADIX_SIZE}u;
        const rs_keyval_size: u32 = ${RS_KEYVAL_SIZE}u;
        const rs_histogram_block_rows: u32 = ${RS_HISTOGRAM_BLOCK_ROWS}u;
        const rs_scatter_block_rows: u32 = ${RS_SCATTER_BLOCK_ROWS}u;
        const rs_mem_dwords: u32 = ${rs_mem_dwords}u;
        const rs_mem_sweep_0_offset: u32 = ${rs_mem_sweep_0_offset}u;
        const rs_mem_sweep_1_offset: u32 = ${rs_mem_sweep_1_offset}u;
        const rs_mem_sweep_2_offset: u32 = ${rs_mem_sweep_2_offset}u;
        ${radix_sort}
        `;
        // Generate explicit unrolled histogram_pass() calls for calculate_histogram.
        // Descending order (highest digit first) matches the original hardcoded
        // sequence. Injecting literal calls avoids depending on Naga to unroll a
        // const-bound `for` loop — that turns into per-iter overhead at runtime
        // and shows up as elevated σ on iteration-heavy datasets.
        let histogramPassCalls = '';
        for (let p = RS_KEYVAL_SIZE - 1; p >= 0; p--) {
            histogramPassCalls += `histogram_pass(${p}u, lid.x);\n            `;
        }
        shader_code = shader_code
            .replace(/{histogram_wg_size}/g, HISTOGRAM_WG_SIZE.toString())
            .replace(/{prefix_wg_size}/g, PREFIX_WG_SIZE.toString())
            .replace(/{scatter_wg_size}/g, SCATTER_WG_SIZE.toString())
            .replace(/{histogram_pass_calls}/g, histogramPassCalls);
        const shader = this.device.createShaderModule({
            label: "Radix sort shader",
            code: shader_code,
        });

        this.zeroPipeline = this.device.createComputePipeline({
            label: "zero_histograms",
            layout: pipelineLayout,
            compute: {
                module: shader,
                entryPoint: "zero_histograms"
            }
        });
        this.histogramPipeline = this.device.createComputePipeline({
            label: "calculate_histogram",
            layout: pipelineLayout,
            compute: {
                module: shader,
                entryPoint: "calculate_histogram"
            }
        });
        this.prefixPipeline = this.device.createComputePipeline({
            label: "prefix_histogram",
            layout: pipelineLayout,
            compute: {
                module: shader,
                entryPoint: "prefix_histogram"
            }
        });
        this.scatterEvenPipeline = this.device.createComputePipeline({
            label: "scatter_even",
            layout: pipelineLayout,
            compute: {
                module: shader,
                entryPoint: "scatter_even"
            }
        });
        this.scatterOddPipeline = this.device.createComputePipeline({
            label: "scatter_odd",
            layout: pipelineLayout,
            compute: {
                module: shader,
                entryPoint: "scatter_odd"
            }
        });
    }

    public createKeyvalBuffers(length: number): [GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer] {
        // Add padding so that our buffer size is a multiple of keys_per_workgroup.
        // 2026-04-28: removed a 4× over-allocation (`* RS_KEYVAL_SIZE_MAX`) inherited
        // from the original Vulkan port. Shader only writes keys[0..padded_size),
        // verified by grep of `keys[` / `keys_b[` accesses in radix_sort.wgsl.
        // The internalMemBuffer (binding 1, sized below in createInternalMemBuffer)
        // still uses RS_KEYVAL_SIZE_MAX for its histograms — that one is correct
        // (one histogram per pass). Saves 75% of keys-buffer VRAM, enabling
        // MAX_SORT_SIZE=128M on a 6 GB GPU.
        let count_ru_histo = this.keysBufferSize(length);

        // creating the two needed buffers for sorting
        let keys = this.device.createBuffer({
            label: "radix sort keys buffer",
            size: count_ru_histo * BYTES_PER_PAYLOAD_ELEM,
            usage: GPUBufferUsage.STORAGE
                | GPUBufferUsage.COPY_DST
                | GPUBufferUsage.COPY_SRC,
        });

        // auxiliary buffer for keys
        let keys_aux = this.device.createBuffer({
            label: "radix sort keys auxiliary buffer",
            size: count_ru_histo * BYTES_PER_PAYLOAD_ELEM,
            // COPY_SRC: with an odd pass count (24-bit / 3 passes) a single
            // sort ends on the B side, and the lex-sort pipeline copies the
            // intermediate out of these buffers.
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });

        // Padded like the keys buffers: the lex-sort SWAPPED bind groups put a
        // payload buffer in the keys role, and the zeroing prepass fills
        // keys[num_keys..padded_size) with 0xFFFFFFFF — an exact-length
        // payload buffer makes those pad writes out of bounds (clamped or
        // dropped), leaving zero pads that sort to the FRONT and corrupt the
        // result. Only bites when sort buffers are sized close to the count
        // (per-call buffers); pool-sized persistent buffers masked it.
        let payload_size = count_ru_histo * BYTES_PER_PAYLOAD_ELEM;
        let payload = this.device.createBuffer({
            label: "radix sort payload buffer",
            size: payload_size,
            usage: GPUBufferUsage.STORAGE
                | GPUBufferUsage.COPY_DST
                | GPUBufferUsage.COPY_SRC,
        });
        // auxiliary buffer for payload/values
        let payload_aux = this.device.createBuffer({
            label: "radix sort payload auxiliary buffer",
            size: payload_size,
            // COPY_SRC: see keys_aux note (odd-pass-count lex sort).
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        return [keys, keys_aux, payload, payload_aux];
    }

    // calculates and allocates a buffer that is sufficient for holding all needed information for
    // sorting. This includes the histograms and the temporary scatter buffer
    // @return: tuple containing [internal memory buffer (should be bound at shader binding 1, count_ru_histo (padded size needed for the keyval buffer)]
    public createInternalMemBuffer(length: number): GPUBuffer {
        // currently only a few different key bits are supported, maybe has to be extended

        // The "internal" memory map looks like this:
        //   +---------------------------------+ <-- 0
        //   | histograms[keyval_size]         |
        //   +---------------------------------+ <-- keyval_size                           * histo_size
        //   | partitions[scatter_blocks_ru-1] |
        //   +---------------------------------+ <-- (keyval_size + scatter_blocks_ru - 1) * histo_size
        //   | workgroup_ids[keyval_size]      |
        //   +---------------------------------+ <-- (keyval_size + scatter_blocks_ru - 1) * histo_size + workgroup_ids_size

        let s_b_ru = this.scatterBlocksRu(length);

        let histo_size = RS_RADIX_SIZE * 4;

        let internal_size = (RS_KEYVAL_SIZE_MAX + s_b_ru) * histo_size; // sized for max passes

        let buffer = this.device.createBuffer({
            label: "Internal radix sort buffer",
            size: internal_size,
            usage: GPUBufferUsage.STORAGE,
        });
        return buffer;
    }

    public createSortBuffers(length: number): SortBuffers {
        const [keysA, keysB, payloadA, payloadB] = this.createKeyvalBuffers(length);
        const internalMemBuffer = this.createInternalMemBuffer(length);

        let uniform_infos = {
            num_keys: length,
            padded_size: this.keysBufferSize(length),
            even_pass: 0,
            odd_pass: 0,
        };
        // console.log("num_keys (length): ", uniform_infos.num_keys);
        let uniformBuffer = this.device.createBuffer({
            label: "radix sort uniform buffer",
            size: 4 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        })
        const uniformData = new Uint32Array([
            uniform_infos.num_keys,
            uniform_infos.padded_size,
            uniform_infos.even_pass,
            uniform_infos.odd_pass
        ]);
        this.device.queue.writeBuffer(uniformBuffer, 0, uniformData);

        const bindGroup = this.device.createBindGroup({
            label: "radix sort bind group",
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: uniformBuffer } },
                { binding: 1, resource: { buffer: internalMemBuffer } },
                { binding: 2, resource: { buffer: keysA } },
                { binding: 3, resource: { buffer: keysB } },
                { binding: 4, resource: { buffer: payloadA } },
                { binding: 5, resource: { buffer: payloadB } },
            ]
        });

        // Tier-4: swapped bind group for the second pass of a lex sort.
        // Used when the FIRST sort had even numPasses (2 for 16-bit or 4 for
        // 32-bit) → data ended in (keysA, payloadA). The second sort then sorts
        // by x (was payloadA) while y rides as payload — no physical copy needed.
        //   binding 2 (keys role)     = payloadA  (x in y-order)
        //   binding 3 (keys_b role)   = payloadB
        //   binding 4 (payload_a role)= keysA     (y in y-order)
        //   binding 5 (payload_b role)= keysB
        // After even numPasses on this swapped group, final data is in payloadA + keysA.
        const bindGroupSwapped = this.device.createBindGroup({
            label: "radix sort bind group (swapped, for even-numPasses 2nd lex pass)",
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: uniformBuffer } },
                { binding: 1, resource: { buffer: internalMemBuffer } },
                { binding: 2, resource: { buffer: payloadA } },
                { binding: 3, resource: { buffer: payloadB } },
                { binding: 4, resource: { buffer: keysA } },
                { binding: 5, resource: { buffer: keysB } },
            ]
        });

        // Phase-1.5: swapped bind group for ODD numPasses (3) lex sort.
        // When numPasses is odd, the FIRST sort lands data in (keysB, payloadB)
        // — so the 2nd sort needs to read from the B-side. Roles:
        //   binding 2 (keys role)     = payloadB  (x in y-order)
        //   binding 3 (keys_b role)   = payloadA  (scratch)
        //   binding 4 (payload_a role)= keysB     (y in y-order)
        //   binding 5 (payload_b role)= keysA     (scratch)
        // After odd numPasses on this swapped group: even/odd/even pattern lands
        // final data in "keys_b" = payloadA, payload_b = keysA — i.e. payloadA + keysA.
        // So pack reads sortBuffers.values=payloadA, sortBuffers.keys=keysA, same
        // as the even path. No downstream code change needed.
        const bindGroupSwappedOdd = this.device.createBindGroup({
            label: "radix sort bind group (swapped-odd, for odd-numPasses 2nd lex pass)",
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: uniformBuffer } },
                { binding: 1, resource: { buffer: internalMemBuffer } },
                { binding: 2, resource: { buffer: payloadB } },
                { binding: 3, resource: { buffer: payloadA } },
                { binding: 4, resource: { buffer: keysB } },
                { binding: 5, resource: { buffer: keysA } },
            ]
        });

        return new SortBuffers(keysA, keysB, payloadA, payloadB, internalMemBuffer, uniformBuffer, bindGroup, bindGroupSwapped, bindGroupSwappedOdd, length);
    }

    // !!Debug function!!
    public async debugZeroHistogram(commandEncoder: GPUCommandEncoder, bindGroup: GPUBindGroup, length: number, internalMemBuffer: GPUBuffer) {
        // as we only deal with 32 bit float values always 4 passes are conducted
        const histBlocksRu = this.histoBlocksRu(length);

        const passEncoder = commandEncoder.beginComputePass({label: "debug zeroing histogram"});
        passEncoder.setPipeline(this.zeroPipeline);
        passEncoder.setBindGroup(0, bindGroup);
        passEncoder.dispatchWorkgroups(histBlocksRu, 1, 1);
        passEncoder.end();
        this.device.queue.submit([commandEncoder.finish()]);
        await this.device.queue.onSubmittedWorkDone();

        // const scatter_block_kvs = SCATTER_WG_SIZE * RS_SCATTER_BLOCK_ROWS;
        // const SCATTER_BLOCK_RU = Math.ceil(length / scatter_block_kvs);
        // console.log("scatter block ru: ", SCATTER_BLOCK_RU);
        // console.log("rs_keyval_size: ", RS_KEYVAL_SIZE);
        // console.log("histo size: ", HISTOGRAM_WG_SIZE);
        // const byteSize = (RS_KEYVAL_SIZE + SCATTER_BLOCK_RU - 1) * HISTOGRAM_WG_SIZE;
        // console.log("byte size: ", byteSize);

        // const debugBuffer = this.device.createBuffer({
        //     label: "debug histogram buffer",
        //     size: byteSize * 4,
        //     usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        // });

        // const cp = this.device.createCommandEncoder({label: "debug histogram copy"});
        // cp.copyBufferToBuffer(internalMemBuffer, 0, debugBuffer, 0, byteSize * 4);
        // this.device.queue.submit([cp.finish()]);
        // await debugBuffer.mapAsync(GPUMapMode.READ);
        // const debugData = new Uint32Array(debugBuffer.getMappedRange());
        // console.log(`before zeroing histogram: ${debugData}`);
        // debugBuffer.unmap();

        // // debug Keys buffer
        // const readKeys = this.device.createBuffer({
        //     label: "debug keys buffer",
        //     size: this.keysBufferSize(length) * 4,
        //     usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        // });
        // const cpKeys = this.device.createCommandEncoder({label: "debug keys copy"});
        // cpKeys.copyBufferToBuffer(sortBuffers.keys, 0, readKeys, 0, this.keysBufferSize(length) * 4);
        // this.device.queue.submit([cpKeys.finish()]);
        // await readKeys.mapAsync(GPUMapMode.READ);
        // const readKeysData = new Uint32Array(readKeys.getMappedRange());
        // console.log(`before sorting: ${readKeysData}`);
    }
    
    public recordCalculateHistogram(
        commandEncoder: GPUCommandEncoder,
        bindGroup: GPUBindGroup,
        length: number,
        timer?: PerfTimer,
        stageName?: string,
    ) {
        // as we only deal with 32 bit float values always 4 passes are conducted
        const histBlocksRu = this.histoBlocksRu(length);

        const descZero = { label: "zeroing histogram", ...(timer?.beginPass(stageName ?? 'radixSort') ?? {}) };
        const passEncoder = commandEncoder.beginComputePass(descZero);
        passEncoder.setPipeline(this.zeroPipeline);
        passEncoder.setBindGroup(0, bindGroup);
        passEncoder.dispatchWorkgroups(histBlocksRu, 1, 1);
        passEncoder.end();

        const descHisto = { label: "calculate histogram", ...(timer?.beginPass(stageName ?? 'radixSort') ?? {}) };
        const passEncoder2 = commandEncoder.beginComputePass(descHisto);
        passEncoder2.setPipeline(this.histogramPipeline);
        passEncoder2.setBindGroup(0, bindGroup);
        passEncoder2.dispatchWorkgroups(histBlocksRu, 1, 1);
        passEncoder2.end();
    }

    // There does not exist an indirect histogram dispatch as the number of prefixes is determined by the amount of passes
    public recordPrefixHistogram(
        commandEncoder: GPUCommandEncoder,
        bindGroup: GPUBindGroup,
        timer?: PerfTimer,
        stageName?: string,
    ) {
        const desc = { label: "prefix histogram", ...(timer?.beginPass(stageName ?? 'radixSort') ?? {}) };
        const passEncoder = commandEncoder.beginComputePass(desc);
        passEncoder.setPipeline(this.prefixPipeline);
        passEncoder.setBindGroup(0, bindGroup);
        passEncoder.dispatchWorkgroups(this.numPasses, 1, 1);
        passEncoder.end();
    }

    public recordScatterKeys(
        commandEncoder: GPUCommandEncoder,
        bindGroup: GPUBindGroup,
        length: number,
        timer?: PerfTimer,
        stageName?: string,
    ) {
        const scatterBlocksRu = this.scatterBlocksRu(length);

        const desc = { label: "Scatter keyvals", ...(timer?.beginPass(stageName ?? 'radixSort') ?? {}) };
        const passEncoder = commandEncoder.beginComputePass(desc);
        passEncoder.setBindGroup(0, bindGroup);

        // Alternate even/odd pipelines, this.numPasses times. Pass 0 is always even
        // (reads keys/payload_a, writes keys_b/payload_b); pass 1 odd (reverse); etc.
        // For numPasses=4 final write lands in keys/payload_a (A); numPasses=3 lands
        // in keys_b/payload_b (B) — caller (gpu_lex_sort) handles the parity.
        for (let p = 0; p < this.numPasses; p++) {
            passEncoder.setPipeline(p % 2 === 0 ? this.scatterEvenPipeline : this.scatterOddPipeline);
            passEncoder.dispatchWorkgroups(scatterBlocksRu, 1, 1);
        }

        passEncoder.end();
    }

    /// Writes sort commands to command encoder.
    /// If sort_first_n is not none one the first n elements are sorted
    /// otherwise everything is sorted.
    ///
    /// When `timer` is provided, all internal compute passes are wrapped with
    /// timestamp writes accumulated under `stageName`.
    ///
    /// **IMPORTANT**: if less than the whole buffer is sorted the rest of the keys buffer will be be corrupted
    public sort(
        commandEncoder: GPUCommandEncoder,
        queue: GPUQueue,
        sortBuffers: SortBuffers,
        sortFirstN?: number,
        timer?: PerfTimer,
        stageName?: string,
    ) {
        const numElements = sortFirstN ?? sortBuffers.length;

        // Update state buffer
        queue.writeBuffer(sortBuffers.uniformBuffer, 0, new Uint32Array([numElements]));

        this.recordCalculateHistogram(commandEncoder, sortBuffers.bindGroup, numElements, timer, stageName);
        this.recordPrefixHistogram(commandEncoder, sortBuffers.bindGroup, timer, stageName);
        this.recordScatterKeys(commandEncoder, sortBuffers.bindGroup, numElements, timer, stageName);
    }

    /* ============================================================================
     * Tier-4: indirect-dispatch variants
     * Caller pre-computes dispatch args (ceil(count/256) etc.) into indirect-usable
     * buffers via GPUArgsWriter, then passes them here. No CPU-side count required.
     * ============================================================================ */

    public recordCalculateHistogramIndirect(
        encoder: GPUCommandEncoder,
        bindGroup: GPUBindGroup,
        histoArgs: GPUBuffer,
        timer?: PerfTimer,
        stageName?: string,
    ) {
        const passEncoder = encoder.beginComputePass(timer?.beginPass(stageName ?? 'radixSort') ?? {});
        passEncoder.setPipeline(this.zeroPipeline);
        passEncoder.setBindGroup(0, bindGroup);
        passEncoder.dispatchWorkgroupsIndirect(histoArgs, 0);
        passEncoder.end();

        const passEncoder2 = encoder.beginComputePass(timer?.beginPass(stageName ?? 'radixSort') ?? {});
        passEncoder2.setPipeline(this.histogramPipeline);
        passEncoder2.setBindGroup(0, bindGroup);
        passEncoder2.dispatchWorkgroupsIndirect(histoArgs, 0);
        passEncoder2.end();
    }

    public recordScatterKeysIndirect(
        encoder: GPUCommandEncoder,
        bindGroup: GPUBindGroup,
        scatterArgs: GPUBuffer,
        timer?: PerfTimer,
        stageName?: string,
    ) {
        const passEncoder = encoder.beginComputePass(timer?.beginPass(stageName ?? 'radixSort') ?? {});
        passEncoder.setBindGroup(0, bindGroup);

        for (let p = 0; p < this.numPasses; p++) {
            passEncoder.setPipeline(p % 2 === 0 ? this.scatterEvenPipeline : this.scatterOddPipeline);
            passEncoder.dispatchWorkgroupsIndirect(scatterArgs, 0);
        }

        passEncoder.end();
    }

    /**
     * Indirect-dispatch radix sort. Assumes the caller has already stamped
     * `sortBuffers.uniformBuffer` with [num_keys, padded_size, 0, 0] via the
     * write_sort_args kernel (see GPUArgsWriter). `bindGroup` selects the
     * normal or swapped bindGroup (for the 1st or 2nd lex-sort pass).
     */
    public sortIndirect(
        encoder: GPUCommandEncoder,
        bindGroup: GPUBindGroup,
        histoArgs: GPUBuffer,
        scatterArgs: GPUBuffer,
        timer?: PerfTimer,
        stageName?: string,
    ) {
        this.recordCalculateHistogramIndirect(encoder, bindGroup, histoArgs, timer, stageName);
        this.recordPrefixHistogram(encoder, bindGroup, timer, stageName);
        this.recordScatterKeysIndirect(encoder, bindGroup, scatterArgs, timer, stageName);
    }

    public scatterBlocksRu(n: number): number {
        return Math.ceil(n / SCATTER_BLOCK_KVS);
    }

    public histoBlocksRu(n: number): number {
        return Math.ceil((this.scatterBlocksRu(n) * SCATTER_BLOCK_KVS) / HISTO_BLOCK_KVS);
    }

    public keysBufferSize(n: number): number {
        return this.histoBlocksRu(n) * HISTO_BLOCK_KVS;
    }
}

export class SortBuffers {
    constructor(
        public keysA: GPUBuffer,
        public keysB: GPUBuffer,
        public payloadA: GPUBuffer,
        public payloadB: GPUBuffer,
        public internalMemBuffer: GPUBuffer,
        public uniformBuffer: GPUBuffer,
        public bindGroup: GPUBindGroup,
        public bindGroupSwapped: GPUBindGroup,
        public bindGroupSwappedOdd: GPUBindGroup,
        public length: number
    ) {}

    get keys(): GPUBuffer {
        return this.keysA;
    }

    get values(): GPUBuffer {
        return this.payloadA;
    }

    /// After a single (non-lex) sort with `numPasses`, sorted data lives in
    /// keysA + payloadA when numPasses is even (4) and in keysB + payloadB when
    /// odd (3). Helpers used by the lex-sort wiring.
    finalKeysAfterSort(numPasses: number): GPUBuffer {
        return numPasses % 2 === 0 ? this.keysA : this.keysB;
    }
    finalValuesAfterSort(numPasses: number): GPUBuffer {
        return numPasses % 2 === 0 ? this.payloadA : this.payloadB;
    }

    /// Picks the swapped bind group appropriate for a 2nd lex-sort pass given the
    /// 1st sort's `numPasses` parity. After the swapped sort with the matching
    /// bindgroup, final data always lands in payloadA + keysA (so pack reads
    /// sortBuffers.values + sortBuffers.keys regardless of radix width).
    swappedBindGroupFor(numPasses: number): GPUBindGroup {
        return numPasses % 2 === 0 ? this.bindGroupSwapped : this.bindGroupSwappedOdd;
    }

    keysValidSize(): number {
        return this.length * RS_KEYVAL_SIZE_MAX;
    }

    destroy() {
        this.keysA.destroy();
        this.keysB.destroy();
        this.payloadA.destroy();
        this.payloadB.destroy();
        this.internalMemBuffer.destroy();
        this.uniformBuffer.destroy();
    }
}