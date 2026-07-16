// Faithful C++ ports of the GPU primitive host wrappers used by the V0
// engine (radix sort, split/pack, ordered dedup, by-key set ops, scan).
// Structure mirrors the TS classes one-to-one; WGSL loaded verbatim from
// the copied kernel tree with the same string substitutions the TS side
// performs (sort prelude constants, SUBGROUPS_PER_WG, OP_MODE).
#pragma once
#include "wgpu_boot.hpp"
#include <cmath>
#include <functional>

// ---------------------------------------------------------------------------
// GPUSorter (radix_sort/sort.ts) — non-indirect path only (V0).
// ---------------------------------------------------------------------------
struct SortBuffers {
    WGPUBuffer keysA{}, keysB{}, payloadA{}, payloadB{}, internalMem{}, uniform{};
    WGPUBindGroup bindGroup{};
    // Lex-sort second pass reads through a swapped bind group (keys role =
    // payload buffers) — parity-dependent (sort.ts bindGroupSwapped[Odd]).
    WGPUBindGroup bindGroupSwapped{}, bindGroupSwappedOdd{};
    uint32_t length = 0;
    WGPUBuffer finalKeys(int numPasses) const { return numPasses % 2 == 0 ? keysA : keysB; }
    WGPUBuffer finalValues(int numPasses) const { return numPasses % 2 == 0 ? payloadA : payloadB; }
    WGPUBindGroup swappedFor(int numPasses) const {
        return numPasses % 2 == 0 ? bindGroupSwapped : bindGroupSwappedOdd;
    }
    void destroy() {
        releaseBuf(keysA); releaseBuf(keysB); releaseBuf(payloadA); releaseBuf(payloadB);
        releaseBuf(internalMem); releaseBuf(uniform);
        if (bindGroup) wgpuBindGroupRelease(bindGroup);
        if (bindGroupSwapped) wgpuBindGroupRelease(bindGroupSwapped);
        if (bindGroupSwappedOdd) wgpuBindGroupRelease(bindGroupSwappedOdd);
    }
};

struct Sorter {
    static constexpr uint32_t HISTOGRAM_WG_SIZE = 256;
    static constexpr uint32_t PREFIX_WG_SIZE = 128;
    static constexpr uint32_t SCATTER_WG_SIZE = 256;
    static constexpr uint32_t RS_RADIX_LOG2 = 8;
    static constexpr uint32_t RS_RADIX_SIZE = 256;
    static constexpr uint32_t RS_HISTOGRAM_BLOCK_ROWS = 15;
    static constexpr uint32_t RS_SCATTER_BLOCK_ROWS = 15;
    static constexpr uint32_t SCATTER_BLOCK_KVS = HISTOGRAM_WG_SIZE * RS_SCATTER_BLOCK_ROWS;
    static constexpr uint32_t HISTO_BLOCK_KVS = HISTOGRAM_WG_SIZE * RS_HISTOGRAM_BLOCK_ROWS;
    static constexpr uint32_t RS_KEYVAL_SIZE_MAX = 4;

    Gpu* g{};
    int numPasses = 4;
    WGPUBindGroupLayout bgl{};
    WGPUComputePipeline zeroP{}, histoP{}, prefixP{}, scatEvenP{}, scatOddP{};

    // numPassesIn: 4 = 32-bit keys (V0/V1 faithful), 3 = 24-bit, 2 = 16-bit
    // (?sortbits=auto). Affects the histogram unroll, prefix dispatch width
    // and scatter pass count only — buffer sizing stays at the 4-pass max.
    void init(Gpu& gpu, uint32_t subgroupSize, const std::string& wgslDir, int numPassesIn = 4) {
        g = &gpu;
        numPasses = numPassesIn;
        uint32_t sg = subgroupSize;
        uint32_t sweep0 = RS_RADIX_SIZE / sg, sweep1 = sweep0 / sg, sweep2 = sweep1 / sg;
        uint32_t memDwords = RS_RADIX_SIZE + RS_SCATTER_BLOCK_ROWS * SCATTER_WG_SIZE;
        uint32_t o0 = 0, o1 = o0 + sweep0, o2 = o1 + sweep1;
        std::string body = readFileText(wgslDir + "/radix_sort/radix_sort.wgsl");
        char prelude[1024];
        snprintf(prelude, sizeof prelude,
            "const histogram_sg_size: u32 = %uu;\n"
            "const histogram_wg_size: u32 = %uu;\n"
            "const rs_radix_log2: u32 = %uu;\n"
            "const rs_radix_size: u32 = %uu;\n"
            "const rs_keyval_size: u32 = %uu;\n"
            "const rs_histogram_block_rows: u32 = %uu;\n"
            "const rs_scatter_block_rows: u32 = %uu;\n"
            "const rs_mem_dwords: u32 = %uu;\n"
            "const rs_mem_sweep_0_offset: u32 = %uu;\n"
            "const rs_mem_sweep_1_offset: u32 = %uu;\n"
            "const rs_mem_sweep_2_offset: u32 = %uu;\n",
            sg, HISTOGRAM_WG_SIZE, RS_RADIX_LOG2, RS_RADIX_SIZE, (uint32_t)numPasses,
            RS_HISTOGRAM_BLOCK_ROWS, RS_SCATTER_BLOCK_ROWS, memDwords, o0, o1, o2);
        std::string code = std::string(prelude) + body;
        std::string calls;
        for (int p = numPasses - 1; p >= 0; p--) calls += "histogram_pass(" + std::to_string(p) + "u, lid.x);\n            ";
        code = replaceAll(code, "{histogram_wg_size}", std::to_string(HISTOGRAM_WG_SIZE));
        code = replaceAll(code, "{prefix_wg_size}", std::to_string(PREFIX_WG_SIZE));
        code = replaceAll(code, "{scatter_wg_size}", std::to_string(SCATTER_WG_SIZE));
        code = replaceAll(code, "{histogram_pass_calls}", calls);

        bgl = makeBGL(*g, { {0,'s'},{1,'s'},{2,'s'},{3,'s'},{4,'s'},{5,'s'} });
        WGPUShaderModule sm = makeShader(*g, "radix_sort", code);
        zeroP = makePipelineWithLayout(*g, "zero_histograms", bgl, sm, "zero_histograms");
        histoP = makePipelineWithLayout(*g, "calculate_histogram", bgl, sm, "calculate_histogram");
        prefixP = makePipelineWithLayout(*g, "prefix_histogram", bgl, sm, "prefix_histogram");
        scatEvenP = makePipelineWithLayout(*g, "scatter_even", bgl, sm, "scatter_even");
        scatOddP = makePipelineWithLayout(*g, "scatter_odd", bgl, sm, "scatter_odd");
    }

    uint32_t scatterBlocksRu(uint32_t n) const { return (n + SCATTER_BLOCK_KVS - 1) / SCATTER_BLOCK_KVS; }
    uint32_t histoBlocksRu(uint32_t n) const {
        return (scatterBlocksRu(n) * SCATTER_BLOCK_KVS + HISTO_BLOCK_KVS - 1) / HISTO_BLOCK_KVS;
    }
    uint32_t keysBufferSize(uint32_t n) const { return histoBlocksRu(n) * HISTO_BLOCK_KVS; }

    SortBuffers createSortBuffers(uint32_t length) {
        SortBuffers sb;
        sb.length = length;
        uint32_t padded = keysBufferSize(length);
        sb.keysA = makeBuf(*g, "sort keys", (uint64_t)padded * 4, USAGE_SCM);
        sb.keysB = makeBuf(*g, "sort keys aux", (uint64_t)padded * 4,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc));
        sb.payloadA = makeBuf(*g, "sort payload", (uint64_t)padded * 4, USAGE_SCM);
        sb.payloadB = makeBuf(*g, "sort payload aux", (uint64_t)padded * 4,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc));
        uint32_t sbru = scatterBlocksRu(length);
        uint64_t internal = (uint64_t)(RS_KEYVAL_SIZE_MAX + sbru) * RS_RADIX_SIZE * 4;
        sb.internalMem = makeBuf(*g, "sort internal", internal, WGPUBufferUsage_Storage);
        uint32_t uni[4] = { length, keysBufferSize(length), 0, 0 };
        sb.uniform = makeBuf(*g, "sort uniform", 16,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst));
        wgpuQueueWriteBuffer(g->queue, sb.uniform, 0, uni, 16);
        sb.bindGroup = makeBindGroup(*g, bgl, {
            {0, sb.uniform}, {1, sb.internalMem},
            {2, sb.keysA}, {3, sb.keysB}, {4, sb.payloadA}, {5, sb.payloadB} });
        sb.bindGroupSwapped = makeBindGroup(*g, bgl, {
            {0, sb.uniform}, {1, sb.internalMem},
            {2, sb.payloadA}, {3, sb.payloadB}, {4, sb.keysA}, {5, sb.keysB} });
        sb.bindGroupSwappedOdd = makeBindGroup(*g, bgl, {
            {0, sb.uniform}, {1, sb.internalMem},
            {2, sb.payloadB}, {3, sb.payloadA}, {4, sb.keysB}, {5, sb.keysA} });
        return sb;
    }

};

// The Sorter::sort above needs sb.bindGroup rather than ad-hoc binds; provide
// a bind-group-based pass recorder used only by the sorter.
inline void sorterPass(WGPUCommandEncoder enc, WGPUComputePipeline pipe, WGPUBindGroup bg,
                       uint32_t wgX, uint32_t wgY = 1) {
    WGPUComputePassDescriptor pd{};
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
    wgpuComputePassEncoderSetPipeline(pass, pipe);
    wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, wgX, wgY, 1);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
}

inline void sorterSort(Gpu& g, Sorter& s, WGPUCommandEncoder enc, SortBuffers& sb, uint32_t n) {
    uint32_t v = n;
    wgpuQueueWriteBuffer(g.queue, sb.uniform, 0, &v, 4);
    uint32_t hb = s.histoBlocksRu(n);
    sorterPass(enc, s.zeroP, sb.bindGroup, hb);
    sorterPass(enc, s.histoP, sb.bindGroup, hb);
    sorterPass(enc, s.prefixP, sb.bindGroup, (uint32_t)s.numPasses);
    uint32_t sc = s.scatterBlocksRu(n);
    for (int p = 0; p < s.numPasses; p++) {
        sorterPass(enc, p % 2 == 0 ? s.scatEvenP : s.scatOddP, sb.bindGroup, sc);
    }
}

// Indirect radix sort (sort.ts sortIndirect): caller has stamped sb.uniform
// via write_sort_args and prepared histo/scatter args buffers.
inline void sorterPassIndirect(WGPUCommandEncoder enc, WGPUComputePipeline pipe, WGPUBindGroup bg,
                               WGPUBuffer args) {
    WGPUComputePassDescriptor pd{};
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
    wgpuComputePassEncoderSetPipeline(pass, pipe);
    wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroupsIndirect(pass, args, 0);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
}

inline void sorterSortIndirect(Sorter& s, WGPUCommandEncoder enc, WGPUBindGroup bg,
                               WGPUBuffer histoArgs, WGPUBuffer scatterArgs) {
    sorterPassIndirect(enc, s.zeroP, bg, histoArgs);
    sorterPassIndirect(enc, s.histoP, bg, histoArgs);
    sorterPass(enc, s.prefixP, bg, (uint32_t)s.numPasses);
    for (int p = 0; p < s.numPasses; p++) {
        sorterPassIndirect(enc, p % 2 == 0 ? s.scatEvenP : s.scatOddP, bg, scatterArgs);
    }
}

// ---------------------------------------------------------------------------
// GPUSplit / GPUPack (radix_sort/split.ts, pack_pairs.ts) — host-count path.
// ---------------------------------------------------------------------------
struct SplitPack {
    Gpu* g{};
    WGPUBindGroupLayout splitBGL{}, packBGL{};
    WGPUComputePipeline splitP{}, packP{};
    // Persistent params for the indirect variants (count refreshed by B2B copy).
    WGPUBuffer paramsIndirectKey1{}, paramsIndirectKey0{}, packParamsIndirect{};

    void init(Gpu& gpu, const std::string& wgslDir) {
        g = &gpu;
        splitBGL = makeBGL(*g, { {0,'r'},{1,'s'},{2,'s'},{3,'u'} });
        packBGL = makeBGL(*g, { {0,'r'},{1,'r'},{2,'s'},{3,'u'} });
        splitP = makePipelineWithLayout(*g, "split_pairs", splitBGL,
            makeShader(*g, "split_pairs", readFileText(wgslDir + "/radix_sort/split_pairs.wgsl")), "split_pairs");
        packP = makePipelineWithLayout(*g, "pack_pairs", packBGL,
            makeShader(*g, "pack_pairs", readFileText(wgslDir + "/radix_sort/pack_pairs.wgsl")), "pack_pairs");
        WGPUBufferUsage udc = (WGPUBufferUsage)(WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
        uint32_t one = 1, zero = 0;
        paramsIndirectKey1 = makeBuf(*g, "split params ind k1", 8, udc);
        wgpuQueueWriteBuffer(g->queue, paramsIndirectKey1, 4, &one, 4);
        paramsIndirectKey0 = makeBuf(*g, "split params ind k0", 8, udc);
        wgpuQueueWriteBuffer(g->queue, paramsIndirectKey0, 4, &zero, 4);
        packParamsIndirect = makeBuf(*g, "pack params ind", 4, udc);
    }

    void recordSplitIndirect(WGPUCommandEncoder enc, WGPUBuffer pairs, WGPUBuffer keys, WGPUBuffer vals,
                             WGPUBuffer countBuf, WGPUBuffer args, uint32_t keyIndex) {
        WGPUBuffer params = keyIndex == 1 ? paramsIndirectKey1 : paramsIndirectKey0;
        copyB2B(enc, countBuf, 0, params, 0, 4);
        dispatchIndirect(*g, enc, splitP, { {0,pairs},{1,keys},{2,vals},{3,params} }, args, splitBGL);
    }
    void recordPackIndirect(WGPUCommandEncoder enc, WGPUBuffer xs, WGPUBuffer ys, WGPUBuffer pairs,
                            WGPUBuffer countBuf, WGPUBuffer args) {
        copyB2B(enc, countBuf, 0, packParamsIndirect, 0, 4);
        dispatchIndirect(*g, enc, packP, { {0,xs},{1,ys},{2,pairs},{3,packParamsIndirect} }, args, packBGL);
    }

    /** Returns the ephemeral params buffer (caller releases after wait). */
    WGPUBuffer recordSplit(WGPUCommandEncoder enc, WGPUBuffer pairs, WGPUBuffer keys, WGPUBuffer vals,
                           uint32_t count, uint32_t keyIndex) {
        uint32_t pv[2] = { count, keyIndex };
        WGPUBuffer params = makeBuf(*g, "split params", 8,
            (WGPUBufferUsage)(WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst));
        wgpuQueueWriteBuffer(g->queue, params, 0, pv, 8);
        uint32_t wg = (count + 255) / 256; if (wg < 1) wg = 1;
        uint32_t x = wg < 65535 ? wg : 65535, y = (wg + x - 1) / x;
        dispatchRaw(*g, enc, splitP, { {0,pairs},{1,keys},{2,vals},{3,params} }, x, y, splitBGL);
        return params;
    }
    WGPUBuffer recordPack(WGPUCommandEncoder enc, WGPUBuffer xs, WGPUBuffer ys, WGPUBuffer pairs, uint32_t count) {
        WGPUBuffer params = makeBuf(*g, "pack params", 4,
            (WGPUBufferUsage)(WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst));
        wgpuQueueWriteBuffer(g->queue, params, 0, &count, 4);
        uint32_t wg = (count + 255) / 256; if (wg < 1) wg = 1;
        uint32_t x = wg < 65535 ? wg : 65535, y = (wg + x - 1) / x;
        dispatchRaw(*g, enc, packP, { {0,xs},{1,ys},{2,pairs},{3,params} }, x, y, packBGL);
        return params;
    }
};

// ---------------------------------------------------------------------------
// Lex sort (radix_sort/gpu_lex_sort.ts, non-indirect): split(y) -> sort ->
// copy swap -> sort -> pack. In-place on `pairs`.
// ---------------------------------------------------------------------------
inline void lexSortSubmit(Gpu& g, Sorter& sorter, SplitPack& sp, WGPUBuffer pairs, uint32_t count) {
    if (count == 0) return;
    SortBuffers sb1 = sorter.createSortBuffers(count);
    SortBuffers sb2 = sorter.createSortBuffers(count);
    WGPUCommandEncoder enc = newEncoder(g);
    WGPUBuffer p1 = sp.recordSplit(enc, pairs, sb1.keysA, sb1.payloadA, count, 1);
    sorterSort(g, sorter, enc, sb1, count);
    uint64_t bytes = (uint64_t)count * 4;
    copyB2B(enc, sb1.finalValues(sorter.numPasses), 0, sb2.keysA, 0, bytes);
    copyB2B(enc, sb1.finalKeys(sorter.numPasses), 0, sb2.payloadA, 0, bytes);
    sorterSort(g, sorter, enc, sb2, count);
    WGPUBuffer p2 = sp.recordPack(enc, sb2.finalKeys(sorter.numPasses), sb2.finalValues(sorter.numPasses), pairs, count);
    submitAndWait(g, enc);
    releaseBuf(p1); releaseBuf(p2);
    sb1.destroy(); sb2.destroy();
}

// ---------------------------------------------------------------------------
// GPUDedupOrdered (update/dedup_delta_ordered.ts).
// ---------------------------------------------------------------------------
struct Dedup {
    static constexpr uint32_t NV = 256 * 12;
    Gpu* g{};
    uint32_t maxNumWg = 1;
    WGPUBindGroupLayout dedupBGL{}, argsBGL{};
    WGPUComputePipeline dedupP{}, argsP{};
    WGPUBuffer state{}, args{}, countUniform{};

    void init(Gpu& gpu, uint64_t maxCount, const std::string& wgslDir) {
        g = &gpu;
        maxNumWg = (uint32_t)((maxCount + NV - 1) / NV); if (maxNumWg < 1) maxNumWg = 1;
        dedupBGL = makeBGL(*g, { {0,'r'},{1,'u'},{2,'s'},{3,'s'},{4,'s'} });
        argsBGL = makeBGL(*g, { {0,'r'},{1,'s'} });
        dedupP = makePipelineWithLayout(*g, "dedup_ordered", dedupBGL,
            makeShader(*g, "dedup_ordered", readFileText(wgslDir + "/update/update_delta_ordered.wgsl")), "dedup_ordered");
        argsP = makePipelineWithLayout(*g, "dedup_args", argsBGL,
            makeShader(*g, "dedup_args", readFileText(wgslDir + "/update/dedup_ordered_args.wgsl")), "write_dedup_ordered_args");
        state = makeBuf(*g, "dedup state", (uint64_t)maxNumWg * 4,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst));
        args = makeBuf(*g, "dedup args", 12,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect));
        countUniform = makeBuf(*g, "dedup count uniform", 4,
            (WGPUBufferUsage)(WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc));
    }

    void record(WGPUCommandEncoder enc, WGPUBuffer newT, WGPUBuffer newTSize,
                WGPUBuffer delta, WGPUBuffer deltaSize) {
        copyB2B(enc, newTSize, 0, countUniform, 0, 4);
        clearBuf(enc, state, 0, (uint64_t)maxNumWg * 4);
        dispatchRaw(*g, enc, argsP, { {0,newTSize},{1,args} }, 1, 1, argsBGL);
        dispatchIndirect(*g, enc, dedupP,
            { {0,newT},{1,countUniform},{2,delta},{3,deltaSize},{4,state} }, args, dedupBGL);
    }
};

// ---------------------------------------------------------------------------
// By-key set ops (set_ops/gpu_set_{difference,union}_by_key.ts and
// gpu_merge_disjoint_by_key.ts). Shared skeleton: args -> DPI -> op kernel.
// ---------------------------------------------------------------------------
struct ByKeyOp {
    static constexpr uint32_t NV = 256 * 12;
    Gpu* g{};
    uint32_t maxNumWg = 1;
    bool isMerge = false;
    WGPUBindGroupLayout argsBGL{}, dpiBGL{}, opBGL{}, addBGL{};
    WGPUComputePipeline argsP{}, dpiP{}, opP{}, addP{};
    WGPUBuffer aLen{}, bLen{}, numWg{}, dpiArgs{}, lookbackArgs{}, dpi{}, state{};

    // mode: 1 = difference, 2 = union, 0 = disjoint merge (separate kernel).
    void init(Gpu& gpu, uint32_t subgroupSize, uint64_t maxTotal, int mode, const std::string& wgslDir) {
        g = &gpu;
        isMerge = (mode == 0);
        maxNumWg = (uint32_t)((maxTotal + NV - 1) / NV); if (maxNumWg < 1) maxNumWg = 1;
        uint32_t spw = 256 / subgroupSize;

        std::string argsSrc = readFileText(wgslDir + "/set_ops/set_ops_args.wgsl");
        argsSrc = replaceAll(argsSrc, "const SUBGROUPS_PER_WG: u32 = 8u;",
                             "const SUBGROUPS_PER_WG: u32 = " + std::to_string(spw) + "u;");
        argsBGL = makeBGL(*g, { {0,'r'},{1,'r'},{2,'s'},{3,'s'},{4,'s'} });
        argsP = makePipelineWithLayout(*g, "setops_args", argsBGL,
            makeShader(*g, "setops_args", argsSrc), "write_setops_args");

        std::string dpiSrc = readFileText(wgslDir + "/set_ops/balanced_path/common/balanced_path_biased_by_key.wgsl");
        dpiBGL = makeBGL(*g, { {0,'r'},{1,'r'},{2,'s'},{3,'u'},{4,'u'},{5,'u'},{6,'r'},{7,'r'} });
        dpiP = makePipelineWithLayout(*g, "setops_dpi", dpiBGL,
            makeShader(*g, "setops_dpi", dpiSrc), "compute_diagonals");

        if (!isMerge) {
            std::string lb = readFileText(wgslDir + "/set_ops/balanced_path/common/by_key/set_availability_decoupled_lookback_by_key.wgsl");
            lb = replaceAll(lb, "const OP_MODE: u32 = 0u;", "const OP_MODE: u32 = " + std::to_string(mode) + "u;");
            opBGL = makeBGL(*g, { {0,'r'},{1,'r'},{2,'r'},{3,'r'},{4,'r'},{5,'s'},{6,'s'},{7,'s'},{8,'s'},{9,'u'},{10,'u'},{11,'u'} });
            opP = makePipelineWithLayout(*g, "setops_lookback", opBGL,
                makeShader(*g, "setops_lookback", lb), "decoupled_lookback_by_key_kernel");
            state = makeBuf(*g, "setops state", (uint64_t)maxNumWg * 4,
                (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst));
        } else {
            std::string mg = readFileText(wgslDir + "/set_ops/balanced_path/common/by_key/merge_disjoint_by_key.wgsl");
            opBGL = makeBGL(*g, { {0,'r'},{1,'r'},{2,'r'},{3,'r'},{4,'r'},{5,'s'},{6,'s'},{7,'u'},{8,'u'},{9,'u'} });
            opP = makePipelineWithLayout(*g, "merge_disjoint", opBGL,
                makeShader(*g, "merge_disjoint", mg), "merge_disjoint_by_key_kernel");
            addBGL = makeBGL(*g, { {0,'r'},{1,'r'},{2,'s'} });
            addP = makePipelineWithLayout(*g, "add_sizes", addBGL,
                makeShader(*g, "add_sizes", readFileText(wgslDir + "/set_ops/add_sizes.wgsl")), "add_sizes");
        }
        WGPUBufferUsage sudc = (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
        aLen = makeBuf(*g, "setops aLen", 4, sudc);
        bLen = makeBuf(*g, "setops bLen", 4, sudc);
        numWg = makeBuf(*g, "setops numWg", 4, sudc);
        dpiArgs = makeBuf(*g, "setops dpiArgs", 12,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect));
        lookbackArgs = makeBuf(*g, "setops lbArgs", 12,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect));
        dpi = makeBuf(*g, "setops dpi", 2ull * (maxNumWg + 1) * 4, WGPUBufferUsage_Storage);
    }

    void record(WGPUCommandEncoder enc,
                WGPUBuffer aKeys, WGPUBuffer aVals, WGPUBuffer aSize,
                WGPUBuffer bKeys, WGPUBuffer bVals, WGPUBuffer bSize,
                WGPUBuffer outKeys, WGPUBuffer outVals, WGPUBuffer outSize) {
        copyB2B(enc, aSize, 0, aLen, 0, 4);
        copyB2B(enc, bSize, 0, bLen, 0, 4);
        if (!isMerge) {
            clearBuf(enc, state, 0, (uint64_t)maxNumWg * 4);
            clearBuf(enc, outSize, 0, 4);
        }
        dispatchRaw(*g, enc, argsP, { {0,aLen},{1,bLen},{2,numWg},{3,dpiArgs},{4,lookbackArgs} }, 1, 1, argsBGL);
        if (isMerge) {
            dispatchRaw(*g, enc, addP, { {0,aSize},{1,bSize},{2,outSize} }, 1, 1, addBGL);
        }
        dispatchIndirect(*g, enc, dpiP,
            { {0,aKeys},{1,bKeys},{2,dpi},{3,aLen},{4,bLen},{5,numWg},{6,aVals},{7,bVals} }, dpiArgs, dpiBGL);
        if (!isMerge) {
            dispatchIndirect(*g, enc, opP,
                { {0,aKeys},{1,aVals},{2,bKeys},{3,bVals},{4,dpi},{5,state},{6,outKeys},{7,outVals},
                  {8,outSize},{9,aLen},{10,bLen},{11,numWg} }, lookbackArgs, opBGL);
        } else {
            dispatchIndirect(*g, enc, opP,
                { {0,aKeys},{1,aVals},{2,bKeys},{3,bVals},{4,dpi},{5,outKeys},{6,outVals},
                  {7,aLen},{8,bLen},{9,numWg} }, lookbackArgs, opBGL);
        }
    }
};

// ---------------------------------------------------------------------------
// GPUArgsWriter (radix_sort/args_writer.ts): GPU-resident indirect-args.
// ---------------------------------------------------------------------------
struct ArgsWriter {
    Gpu* g{};
    WGPUBindGroupLayout sortBGL{}, simpleBGL{};
    WGPUComputePipeline sortP{}, simpleP{};

    void init(Gpu& gpu, const std::string& wgslDir) {
        g = &gpu;
        sortBGL = makeBGL(*g, { {0,'r'},{1,'s'},{2,'s'},{3,'s'},{4,'s'} });
        sortP = makePipelineWithLayout(*g, "write_sort_args", sortBGL,
            makeShader(*g, "write_sort_args", readFileText(wgslDir + "/radix_sort/write_sort_args.wgsl")), "write_sort_args");
        simpleBGL = makeBGL(*g, { {0,'r'},{1,'s'} });
        simpleP = makePipelineWithLayout(*g, "write_args_simple", simpleBGL,
            makeShader(*g, "write_args_simple", readFileText(wgslDir + "/radix_sort/write_args_simple.wgsl")), "write_args_simple");
    }
    void recordSortArgs(WGPUCommandEncoder enc, WGPUBuffer countSrc, WGPUBuffer splitArgs,
                        WGPUBuffer histoArgs, WGPUBuffer scatterArgs, WGPUBuffer sortUniform) {
        dispatchRaw(*g, enc, sortP,
            { {0,countSrc},{1,splitArgs},{2,histoArgs},{3,scatterArgs},{4,sortUniform} }, 1, 1, sortBGL);
    }
    void recordSimpleArgs(WGPUCommandEncoder enc, WGPUBuffer countSrc, WGPUBuffer argsDst) {
        dispatchRaw(*g, enc, simpleP, { {0,countSrc},{1,argsDst} }, 1, 1, simpleBGL);
    }
};

// Indirect lex sort (gpu_lex_sort.ts recordGPULexSortIndirect): shared
// SortBuffers, swapped bind group for the 2nd pass, pack back to pairs.
// Caller must have run argsWriter.recordSortArgs earlier in the encoder.
inline void recordLexSortIndirect(Sorter& sorter, SplitPack& sp, WGPUCommandEncoder enc,
                                  SortBuffers& sb, WGPUBuffer pairs, WGPUBuffer countBuf,
                                  WGPUBuffer splitArgs, WGPUBuffer histoArgs, WGPUBuffer scatterArgs) {
    sp.recordSplitIndirect(enc, pairs, sb.keysA, sb.payloadA, countBuf, splitArgs, 1);
    sorterSortIndirect(sorter, enc, sb.bindGroup, histoArgs, scatterArgs);
    sorterSortIndirect(sorter, enc, sb.swappedFor(sorter.numPasses), histoArgs, scatterArgs);
    // After the swapped pass, sorted x = payloadA, y-in-x-order = keysA.
    sp.recordPackIndirect(enc, sb.payloadA, sb.keysA, pairs, countBuf, splitArgs);
}

// ---------------------------------------------------------------------------
// GPUFusedDedupSetDiff (set_ops/fused_dedup_setdiff.ts): dedup + set-diff in
// one merge-walk kernel over split-form inputs, decoupled lookback.
// ---------------------------------------------------------------------------
struct FusedDedupSetDiff {
    static constexpr uint32_t NV = 256 * 12;
    Gpu* g{};
    uint32_t maxNumWg = 1;
    WGPUBindGroupLayout fusedBGL{}, argsBGL{};
    WGPUComputePipeline fusedP{}, argsP{};
    WGPUBuffer state{}, args{}, newTSizeU{}, fullSizeU{};

    void init(Gpu& gpu, uint64_t maxCount, const std::string& wgslDir) {
        g = &gpu;
        maxNumWg = (uint32_t)((maxCount + NV - 1) / NV); if (maxNumWg < 1) maxNumWg = 1;
        fusedBGL = makeBGL(*g, { {0,'r'},{1,'r'},{2,'u'},{3,'r'},{4,'r'},{5,'u'},{6,'s'},{7,'s'},{8,'s'},{9,'s'} });
        fusedP = makePipelineWithLayout(*g, "fused_dedup_setdiff", fusedBGL,
            makeShader(*g, "fused_dedup_setdiff",
                readFileText(wgslDir + "/set_ops/fused_dedup_setdiff.wgsl")), "fused_dedup_setdiff");
        argsBGL = makeBGL(*g, { {0,'r'},{1,'s'} });
        argsP = makePipelineWithLayout(*g, "fused_args", argsBGL,
            makeShader(*g, "fused_args", readFileText(wgslDir + "/update/dedup_ordered_args.wgsl")), "write_dedup_ordered_args");
        state = makeBuf(*g, "fused state", (uint64_t)maxNumWg * 4,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst));
        args = makeBuf(*g, "fused args", 12,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect));
        WGPUBufferUsage udc = (WGPUBufferUsage)(WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
        newTSizeU = makeBuf(*g, "fused newT size u", 4, udc);
        fullSizeU = makeBuf(*g, "fused full size u", 4, udc);
    }

    /** Caller clears outSize beforehand. Inputs lex-sorted (a may have dups). */
    void record(WGPUCommandEncoder enc,
                WGPUBuffer aKeys, WGPUBuffer aVals, WGPUBuffer aSize,
                WGPUBuffer bKeys, WGPUBuffer bVals, WGPUBuffer bSize,
                WGPUBuffer outKeys, WGPUBuffer outVals, WGPUBuffer outSize) {
        copyB2B(enc, aSize, 0, newTSizeU, 0, 4);
        copyB2B(enc, bSize, 0, fullSizeU, 0, 4);
        clearBuf(enc, state, 0, (uint64_t)maxNumWg * 4);
        dispatchRaw(*g, enc, argsP, { {0,aSize},{1,args} }, 1, 1, argsBGL);
        dispatchIndirect(*g, enc, fusedP,
            { {0,aKeys},{1,aVals},{2,newTSizeU},{3,bKeys},{4,bVals},{5,fullSizeU},
              {6,outKeys},{7,outVals},{8,outSize},{9,state} }, args, fusedBGL);
    }
};

// ---------------------------------------------------------------------------
// GPUScan (scan.ts) — recursive Blelloch over prefix_sum.wgsl (bindings 9/12/17).
// ---------------------------------------------------------------------------
struct Scan {
    static constexpr uint32_t ITEMS_PER_WG = 512;
    Gpu* g{};
    WGPUBindGroupLayout bgl{};
    WGPUComputePipeline reduceP{}, addP{};

    void init(Gpu& gpu, const std::string& wgslDir) {
        g = &gpu;
        std::string src = readFileText(wgslDir + "/kernels/prefix_sum.wgsl");
        WGPUShaderModule sm = makeShader(*g, "prefix_sum", src);
        bgl = makeBGL(*g, { {9,'s'},{12,'s'},{17,'s'} }); // 9 is read_write atomic in the shader
        reduceP = makePipelineWithLayout(*g, "reduce_downsweep", bgl, sm, "reduce_downsweep");
        addP = makePipelineWithLayout(*g, "add_block_sums", bgl, sm, "add_block_sums");
    }

    void recordLevel(WGPUCommandEncoder enc, WGPUBuffer data, uint32_t count,
                     std::vector<WGPUBuffer>& scratch) {
        uint32_t blocks = (count + ITEMS_PER_WG - 1) / ITEMS_PER_WG; if (blocks < 1) blocks = 1;
        WGPUBuffer countBuf = makeBuf(*g, "scan count", 4,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst));
        wgpuQueueWriteBuffer(g->queue, countBuf, 0, &count, 4);
        scratch.push_back(countBuf);
        WGPUBuffer sums = makeBuf(*g, "scan sums", (uint64_t)blocks * 4, USAGE_SCM);
        scratch.push_back(sums);
        uint32_t x = blocks < 65535 ? blocks : 65535, y = (blocks + 65534) / 65535;
        dispatchRaw(*g, enc, reduceP, { {9,countBuf},{12,data},{17,sums} }, x, y, bgl);
        if (blocks > 1) {
            recordLevel(enc, sums, blocks, scratch);
            dispatchRaw(*g, enc, addP, { {9,countBuf},{12,data},{17,sums} }, x, y, bgl);
        }
    }
};
