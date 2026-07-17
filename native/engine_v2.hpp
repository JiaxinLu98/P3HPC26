// V2 (batched readback + pooling) engine — C++ port of src/v2/*, fixed at
// the CHAMPION configuration of the browser measurements: bs join (no hash
// index anywhere), fused dedup+set-diff pool merge, sortbits chosen from the
// dataset max id. Per iteration the host syncs once per tmp-consumer join
// (outer count) plus ONE counters readback at the end.
#pragma once
#include "engine_v1.hpp"
#include <unordered_map>

struct RelStateV2 {
    WGPUBuffer newtCountBuf{};
    uint32_t newtCap = 1u << 23;
    std::vector<WGPUBuffer> newtBufs; // ping-pong pair; tmp: single arena ref
    uint32_t newtBufCap = 0;
    int newtCur = 0;
    WGPUBuffer deltaBuf{};
    uint32_t deltaBufCap = 0;
    std::vector<WGPUBuffer> fullBufs;
    uint32_t fullBufCaps[2] = { 0, 0 };
    int fullCur = 0;
};

struct SetopScratch {
    WGPUBuffer aKeys{}, aVals{}; uint32_t aCap = 1;
    WGPUBuffer bKeys{}, bVals{}; uint32_t bCap = 1;
    WGPUBuffer outKeys{}, outVals{}; uint32_t outCap = 1;
};

struct CtxV2 : CtxV1 {
    FusedDedupSetDiff fused;
    uint32_t poolRows = 1u << 25;
    WGPUBuffer joinPool{};
    WGPUBuffer tmpArena{};
    uint32_t tmpArenaCap = 1;
    SortBuffers sortBuffers{};
    WGPUBuffer sortSplitArgs{}, sortHistoArgs{}, sortScatterArgs{};
    WGPUBuffer totalBuf{}, aClampBuf{}, bClampBuf{}, flagsBuf{};
    WGPUBuffer emptyPairs{}, stagedCopyCount{};
    WGPUComputePipeline totalFromScanP{}, setopGuardP{}, appendPairsP{}, bumpCountP{};
    WGPUComputePipeline joinCountBsP{};
    std::map<std::string, WGPUComputePipeline> joinResultCapBsP;
    std::map<std::string, uint32_t> newtCapInit;
    std::unordered_map<Relation*, RelStateV2> relState;
    SetopScratch sc;

    void initV2(Gpu& gpu, uint64_t capacity, const std::string& wgslDir,
                uint32_t poolRowsIn, int numPasses) {
        initV1(gpu, capacity, wgslDir, numPasses);
        poolRows = poolRowsIn;
        fused.init(gpu, poolRows, wgslDir);
        joinPool = pairsBuf(gpu, "v2 join pool", poolRows);
        tmpArena = pairsBuf(gpu, "v2 tmp arena", 1);
        tmpArenaCap = 1;
        sortBuffers = sorter.createSortBuffers(poolRows);
        sortSplitArgs = argsBuf("v2 sort split args");
        sortHistoArgs = argsBuf("v2 sort histo args");
        sortScatterArgs = argsBuf("v2 sort scatter args");
        totalBuf = sizeBuf(gpu, "v2 join total", 0);
        aClampBuf = sizeBuf(gpu, "v2 a clamped", 0);
        bClampBuf = sizeBuf(gpu, "v2 b clamped", 0);
        flagsBuf = sizeBuf(gpu, "v2 overflow flags", 0);
        emptyPairs = pairsBuf(gpu, "v2 empty pairs", 1);
        stagedCopyCount = makeBuf(gpu, "v2 staged copy count", 16,
            (WGPUBufferUsage)(WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst));

        auto mk = [&](const char* name, const char* file) {
            return makePipeline(gpu, name,
                makeShader(gpu, name, readFileText(wgslDir + std::string("/kernels/") + file)), "main");
        };
        totalFromScanP = mk("total_from_scan", "total_from_scan.wgsl");
        setopGuardP = mk("setop_guard", "setop_guard.wgsl");
        appendPairsP = mk("append_pairs", "append_pairs.wgsl");
        bumpCountP = mk("bump_count", "bump_count.wgsl");
        joinCountBsP = mk("join_count_bs", "join_count_bs.wgsl");

        const std::map<std::string, std::string> JOIN_PROJ = {
            { "join_10_11", "vec2<u32>(outer_t.y, inner_t.y)" },
            { "join_01_11", "vec2<u32>(inner_t.y, outer_t.y)" },
        };
        std::string jr = readFileText(wgslDir + "/kernels/join_result_cap_bs.wgsl");
        for (auto& [name, expr] : JOIN_PROJ) {
            joinResultCapBsP[name] = makePipeline(gpu, ("join_result_cap_bs:" + name).c_str(),
                makeShader(gpu, "join_result_cap_bs", replaceAll(jr, "__PROJECT__", expr)), "main");
        }

        sc.aKeys = u32Buf(gpu, "sc aKeys", 1); sc.aVals = u32Buf(gpu, "sc aVals", 1);
        sc.bKeys = u32Buf(gpu, "sc bKeys", 1); sc.bVals = u32Buf(gpu, "sc bVals", 1);
        sc.outKeys = u32Buf(gpu, "sc outKeys", 1); sc.outVals = u32Buf(gpu, "sc outVals", 1);
    }

    RelStateV2& state(Relation* rel) {
        auto it = relState.find(rel);
        if (it != relState.end()) return it->second;
        RelStateV2 st;
        st.newtCountBuf = sizeBuf(*g, "newt count", 0);
        auto ci = newtCapInit.find(rel->name);
        st.newtCap = ci != newtCapInit.end() ? ci->second : (1u << 23);
        return relState.emplace(rel, st).first->second;
    }

    void ensureTmpArena(uint32_t cap) {
        if (cap > tmpArenaCap) {
            releaseBuf(tmpArena);
            tmpArena = pairsBuf(*g, "v2 tmp arena", cap);
            tmpArenaCap = cap;
        }
    }

    void ensureSetopScratch(uint32_t aCap, uint32_t bCap, uint32_t outCap) {
        auto grow = [](uint32_t cur, uint32_t need) {
            return need > cur ? (uint32_t)std::ceil(need * 1.05) : cur;
        };
        uint32_t na = grow(sc.aCap, aCap), nb = grow(sc.bCap, bCap), no = grow(sc.outCap, outCap);
        if (na != sc.aCap) {
            releaseBuf(sc.aKeys); releaseBuf(sc.aVals);
            sc.aKeys = u32Buf(*g, "sc aKeys", na); sc.aVals = u32Buf(*g, "sc aVals", na);
            sc.aCap = na;
        }
        if (nb != sc.bCap) {
            releaseBuf(sc.bKeys); releaseBuf(sc.bVals);
            sc.bKeys = u32Buf(*g, "sc bKeys", nb); sc.bVals = u32Buf(*g, "sc bVals", nb);
            sc.bCap = nb;
        }
        if (no != sc.outCap) {
            releaseBuf(sc.outKeys); releaseBuf(sc.outVals);
            sc.outKeys = u32Buf(*g, "sc outKeys", no); sc.outVals = u32Buf(*g, "sc outVals", no);
            sc.outCap = no;
        }
    }
};

// ---- setops_v2.ts -----------------------------------------------------------

struct RecordedSetOpV2 { WGPUBuffer outSize{}; bool owns = false; };

inline RecordedSetOpV2 recordSetOpPackedV2(CtxV2& ctx, WGPUCommandEncoder enc, ByKeyOp& op,
        WGPUBuffer aPairs, OperandV1 aSize,
        WGPUBuffer bPairs, OperandV1 bSize,
        WGPUBuffer outPairs, uint32_t outCapacity,
        int64_t guardCap = -1, WGPUBuffer outSizeBuf = nullptr) {
    Gpu& g = *ctx.g;
    SetopScratch& sc = ctx.sc;
    if (aSize.capacity > sc.aCap || bSize.capacity > sc.bCap || outCapacity > sc.outCap) {
        fprintf(stderr, "FATAL: set-op scratch too small (a=%u/%u b=%u/%u out=%u/%u)\n",
            aSize.capacity, sc.aCap, bSize.capacity, sc.bCap, outCapacity, sc.outCap);
        exit(1);
    }
    WGPUBuffer outSize = outSizeBuf ? outSizeBuf : sizeBuf(g, "setop outSize", 0);

    auto recordSplit = [&](WGPUBuffer pairs, WGPUBuffer keys, WGPUBuffer vals, OperandV1& s) -> WGPUBuffer {
        if (!s.gpu) {
            if (s.count > 0) {
                ctx.deferDestroy(ctx.sp.recordSplit(enc, pairs, keys, vals, s.count, 0));
            }
            WGPUBuffer sb = sizeBuf(g, "setop size", s.count);
            ctx.deferDestroy(sb);
            return sb;
        }
        WGPUBuffer args = ctx.argsBuf("setop split args");
        ctx.argsWriter.recordSimpleArgs(enc, s.sizeBuf, args);
        ctx.sp.recordSplitIndirect(enc, pairs, keys, vals, s.sizeBuf, args, 0);
        ctx.deferDestroy(args);
        return s.sizeBuf;
    };
    WGPUBuffer aSizeBuf = recordSplit(aPairs, sc.aKeys, sc.aVals, aSize);
    WGPUBuffer bSizeBuf = recordSplit(bPairs, sc.bKeys, sc.bVals, bSize);

    WGPUBuffer opASize = aSizeBuf, opBSize = bSizeBuf;
    if (guardCap >= 0) {
        WGPUBuffer capU = uniformU32s(g, "setop guard cap", { (uint32_t)guardCap });
        dispatchPass(g, enc, ctx.setopGuardP,
            { {0,aSizeBuf},{1,bSizeBuf},{2,capU},{3,ctx.aClampBuf},{4,ctx.bClampBuf},{5,ctx.flagsBuf} }, 1);
        ctx.deferDestroy(capU);
        opASize = ctx.aClampBuf;
        opBSize = ctx.bClampBuf;
    }

    op.record(enc, sc.aKeys, sc.aVals, opASize, sc.bKeys, sc.bVals, opBSize,
        sc.outKeys, sc.outVals, outSize);

    WGPUBuffer packArgs = ctx.argsBuf("setop pack args");
    ctx.argsWriter.recordSimpleArgs(enc, outSize, packArgs);
    ctx.sp.recordPackIndirect(enc, sc.outKeys, sc.outVals, outPairs, outSize, packArgs);
    ctx.deferDestroy(packArgs);
    return { outSize, outSizeBuf == nullptr };
}

// ---- ra_v2.ts ---------------------------------------------------------------

/** sort → fused dedup+(−newt) → guarded disjoint merge of joinPool[0..totalSrc)
 *  into rel's newt (tmp: raw append). Champion fused path only. */
inline void recordMergePoolIntoNewt(CtxV2& ctx, WGPUCommandEncoder enc, Relation* rel,
                                    WGPUBuffer totalSrc) {
    Gpu& g = *ctx.g;
    RelStateV2& st = ctx.state(rel);
    if (rel->tmpFlag) {
        WGPUBuffer args = ctx.argsBuf("append args");
        ctx.argsWriter.recordSimpleArgs(enc, totalSrc, args);
        WGPUBuffer capU = uniformU32s(g, "append cap", { st.newtBufCap });
        dispatchIndirect(g, enc, ctx.appendPairsP,
            { {0,ctx.joinPool},{1,totalSrc},{2,st.newtBufs[0]},{3,st.newtCountBuf},{4,capU} }, args);
        rel->newt.tuples = st.newtBufs[0];
        dispatchPass(g, enc, ctx.bumpCountP,
            { {0,totalSrc},{1,st.newtCountBuf},{2,capU},{3,ctx.flagsBuf} }, 1);
        ctx.deferDestroy(args);
        ctx.deferDestroy(capU);
        return;
    }

    // Indirect lex sort of the pool slice.
    ctx.argsWriter.recordSortArgs(enc, totalSrc,
        ctx.sortSplitArgs, ctx.sortHistoArgs, ctx.sortScatterArgs, ctx.sortBuffers.uniform);
    recordLexSortIndirect(ctx.sorter, ctx.sp, enc, ctx.sortBuffers, ctx.joinPool, totalSrc,
        ctx.sortSplitArgs, ctx.sortHistoArgs, ctx.sortScatterArgs);

    // fresh = dedup(sorted pool) − newt in ONE fused pass; packed fresh lands
    // back in joinPool; then guarded DISJOINT merge (guard = true newt size).
    WGPUBuffer cur = st.newtBufs[st.newtCur];
    WGPUBuffer other = st.newtBufs[1 - st.newtCur];
    SetopScratch& sc = ctx.sc;
    WGPUBuffer args = ctx.argsBuf("v2 fused split args");
    ctx.argsWriter.recordSimpleArgs(enc, totalSrc, args);
    ctx.sp.recordSplitIndirect(enc, ctx.joinPool, sc.aKeys, sc.aVals, totalSrc, args, 0);
    WGPUBuffer argsB = ctx.argsBuf("v2 fused newt split args");
    ctx.argsWriter.recordSimpleArgs(enc, st.newtCountBuf, argsB);
    ctx.sp.recordSplitIndirect(enc, cur, sc.bKeys, sc.bVals, st.newtCountBuf, argsB, 0);
    WGPUBuffer freshSize = sizeBuf(g, "v2 fresh size", 0);
    ctx.fused.record(enc, sc.aKeys, sc.aVals, totalSrc,
        sc.bKeys, sc.bVals, st.newtCountBuf, sc.outKeys, sc.outVals, freshSize);
    WGPUBuffer packArgs = ctx.argsBuf("v2 fused pack args");
    ctx.argsWriter.recordSimpleArgs(enc, freshSize, packArgs);
    ctx.sp.recordPackIndirect(enc, sc.outKeys, sc.outVals, ctx.joinPool, freshSize, packArgs);
    for (auto b : { args, argsB, packArgs }) ctx.deferDestroy(b);

    recordSetOpPackedV2(ctx, enc, ctx.mergeDisjoint,
        cur, OperandV1::gpuSize(st.newtCountBuf, st.newtBufCap),
        ctx.joinPool, OperandV1::gpuSize(freshSize, ctx.poolRows),
        other, st.newtBufCap, (int64_t)st.newtCap, st.newtCountBuf);
    ctx.deferDestroy(freshSize);
    st.newtCur = 1 - st.newtCur;
    rel->newt.tuples = other;
}

struct RelationalJoinV2 {
    Relation* innerRel{}; Ver innerVer{};
    Relation* outerRel{}; Ver outerVer{};
    Relation* outputRel{};
    std::string proj;

    void execute(CtxV2& ctx) {
        GRelContainer& inner = resolve(*innerRel, innerVer);
        GRelContainer& outer = resolve(*outerRel, outerVer);
        Gpu& g = *ctx.g;

        if (outerVer == Ver::NEWT) {
            // The one V2 mid-iteration sync: tmp newt count for TDR slicing.
            RelStateV2& st = ctx.state(outerRel);
            uint32_t c = ctx.readAtSync(st.newtCountBuf, 1)[0];
            outer.count = c;
            if (c > st.newtCap / 2) st.newtCap *= 2;
        }
        if (!outer.tuples || outer.count == 0) return;
        if (!inner.tuples || inner.count == 0) return;

        // Phase 1: counts + scan + GPU total (pool-clamped, overflow flagged).
        WGPUBuffer counts = u32Buf(g, "join counts", outer.count);
        WGPUBuffer params = uniformU32s(g, "join params", { outer.count, inner.count });
        for (uint32_t s = 0; s < outer.count; s += TDR_SLICE) {
            WGPUBuffer sliceU = uniformU32s(g, "join slice", { s });
            WGPUCommandEncoder enc = newEncoder(g);
            dispatchPass(g, enc, ctx.joinCountBsP,
                { {0,outer.tuples},{1,inner.tuples},{2,counts},{3,params},{4,sliceU} },
                std::min(TDR_SLICE, outer.count - s));
            ctx.submitNoWait(enc);
            ctx.deferDestroy(sliceU);
        }

        WGPUBuffer offsets = u32Buf(g, "join offsets", outer.count);
        {
            WGPUCommandEncoder enc = newEncoder(g);
            copyB2B(enc, counts, 0, offsets, 0, (uint64_t)outer.count * 4);
            std::vector<WGPUBuffer> scratch;
            ctx.scan.recordLevel(enc, offsets, outer.count, scratch);
            WGPUBuffer totalParams = uniformU32s(g, "total params", { outer.count, ctx.poolRows });
            dispatchPass(g, enc, ctx.totalFromScanP,
                { {0,offsets},{1,counts},{2,totalParams},{3,ctx.totalBuf},{4,ctx.flagsBuf} }, 1);
            ctx.submitNoWait(enc);
            for (auto b : scratch) ctx.deferDestroy(b);
            ctx.deferDestroy(totalParams);
        }

        // Phase 2: materialise into the pool (write-guarded), no readback.
        for (uint32_t s = 0; s < outer.count; s += TDR_SLICE) {
            WGPUBuffer chunkU = uniformU32s(g, "join chunk", { s, ctx.poolRows, outer.count });
            WGPUCommandEncoder enc = newEncoder(g);
            dispatchPass(g, enc, ctx.joinResultCapBsP[proj],
                { {0,outer.tuples},{1,inner.tuples},{2,counts},{3,offsets},
                  {4,ctx.joinPool},{5,params},{6,chunkU} },
                std::min(TDR_SLICE, outer.count - s));
            ctx.submitNoWait(enc);
            ctx.deferDestroy(chunkU);
        }

        {
            WGPUCommandEncoder enc = newEncoder(g);
            recordMergePoolIntoNewt(ctx, enc, outputRel, ctx.totalBuf);
            ctx.submitNoWait(enc);
        }
        ctx.deferDestroy(counts);
        ctx.deferDestroy(offsets);
        ctx.deferDestroy(params);
        ctx.flushDeferred(); // all uses submitted — release eagerly
    }
};

struct RelationalCopyV2 {
    Relation* srcRel{}; Ver srcVer{};
    Relation* destRel{};
    std::string proj;
    bool copied = false;

    void execute(CtxV2& ctx) {
        GRelContainer& src = resolve(*srcRel, srcVer);
        if (!src.tuples || src.count == 0) return;
        Gpu& g = *ctx.g;
        if (src.count > ctx.poolRows) {
            fprintf(stderr, "FATAL: copy source %s (%u) exceeds pool\n", srcRel->name.c_str(), src.count);
            exit(1);
        }
        WGPUBuffer countU = uniformU32s(g, "copy count", { src.count });
        WGPUBuffer srcCountBuf = sizeBuf(g, "copy src count", src.count);
        WGPUCommandEncoder enc = newEncoder(g);
        dispatchPass(g, enc, ctx.copyProjectP[proj], { {0,src.tuples},{1,ctx.joinPool},{2,countU} }, src.count);
        recordMergePoolIntoNewt(ctx, enc, destRel, srcCountBuf);
        ctx.submitNoWait(enc);
        ctx.deferDestroy(countU);
        ctx.deferDestroy(srcCountBuf);
        ctx.flushDeferred();
    }
};

struct RelationalACopyV2 {
    Relation* srcRel{};
    Relation* destRel{};
    std::string proj;

    void execute(CtxV2& ctx) {
        GRelContainer& src = srcRel->newt;
        RelStateV2& srcSt = ctx.state(srcRel);
        RelStateV2& dstSt = ctx.state(destRel);
        if (!src.tuples) {
            destRel->newt.tuples = nullptr;
            destRel->newt.count = 0;
            return;
        }
        Gpu& g = *ctx.g;
        WGPUCommandEncoder enc = newEncoder(g);

        // Projection dispatched indirectly off the source newt count.
        copyB2B(enc, srcSt.newtCountBuf, 0, ctx.stagedCopyCount, 0, 4);
        WGPUBuffer args = ctx.argsBuf("acopy args");
        ctx.argsWriter.recordSimpleArgs(enc, srcSt.newtCountBuf, args);
        dispatchIndirect(g, enc, ctx.copyProjectP[proj],
            { {0,src.tuples},{1,ctx.joinPool},{2,ctx.stagedCopyCount} }, args);
        ctx.deferDestroy(args);

        // REPLACE dest newt: indirect sort + dedup into the dest ping-pong
        // buffer; dest count on GPU. bs mode → no index.
        ctx.argsWriter.recordSortArgs(enc, srcSt.newtCountBuf,
            ctx.sortSplitArgs, ctx.sortHistoArgs, ctx.sortScatterArgs, ctx.sortBuffers.uniform);
        recordLexSortIndirect(ctx.sorter, ctx.sp, enc, ctx.sortBuffers, ctx.joinPool, srcSt.newtCountBuf,
            ctx.sortSplitArgs, ctx.sortHistoArgs, ctx.sortScatterArgs);
        WGPUBuffer dest = dstSt.newtBufs[1 - dstSt.newtCur];
        clearBuf(enc, dstSt.newtCountBuf, 0, 4);
        ctx.dedup.record(enc, ctx.joinPool, srcSt.newtCountBuf, dest, dstSt.newtCountBuf);
        dstSt.newtCur = 1 - dstSt.newtCur;
        destRel->newt.tuples = dest;

        ctx.submitNoWait(enc);
        ctx.flushDeferred();
    }
};

struct RaOpV2 {
    enum class Kind { Join, Copy, ACopy } kind{};
    RelationalJoinV2 join;
    RelationalCopyV2 copy;
    RelationalACopyV2 acopy;
};

// ---- lie_v2.ts --------------------------------------------------------------

struct LIEV2 {
    std::vector<Relation*> updateRelations, tmpRelations;
    std::vector<RaOpV2> raOps;

    /** Iteration-boundary capacity management (quiescent GPU). */
    void ensureCapacities(CtxV2& ctx) {
        Gpu& g = *ctx.g;
        for (auto& op : raOps) {
            if (op.kind == RaOpV2::Kind::ACopy) {
                RelStateV2& srcSt = ctx.state(op.acopy.srcRel);
                RelStateV2& dstSt = ctx.state(op.acopy.destRel);
                if (srcSt.newtCap > dstSt.newtCap) dstSt.newtCap = srcSt.newtCap;
            }
        }

        uint32_t capMax = 1, fullMax = 1, outMax = 1;
        uint32_t tmpCapMax = 0;
        for (auto* rel : tmpRelations) tmpCapMax = std::max(tmpCapMax, ctx.state(rel).newtCap);
        if (tmpCapMax > 0) ctx.ensureTmpArena(tmpCapMax);

        std::vector<Relation*> all = updateRelations;
        all.insert(all.end(), tmpRelations.begin(), tmpRelations.end());
        for (auto* rel : all) {
            RelStateV2& st = ctx.state(rel);
            if (rel->tmpFlag) {
                st.newtBufs = { ctx.tmpArena };
                st.newtBufCap = ctx.tmpArenaCap;
                capMax = std::max(capMax, st.newtBufCap);
                continue;
            }
            if (st.newtBufs.empty() || st.newtBufCap < st.newtCap) {
                for (auto b : st.newtBufs) releaseBuf(b);
                st.newtBufs = {
                    pairsBuf(g, "newt[0]", st.newtCap),
                    pairsBuf(g, "newt[1]", st.newtCap),
                };
                st.newtBufCap = st.newtCap;
                st.newtCur = 0;
            }

            // Delta: live content — copy on grow / adopt copyContainer seeds.
            bool seeded = rel->delta.tuples && rel->delta.tuples != st.deltaBuf;
            uint32_t deltaNeed = std::max(st.newtCap, seeded ? rel->delta.count : 0);
            if (!st.deltaBuf || st.deltaBufCap < deltaNeed) {
                WGPUBuffer nu = pairsBuf(g, "delta", deltaNeed);
                if (rel->delta.tuples && rel->delta.count > 0) {
                    WGPUCommandEncoder enc = newEncoder(g);
                    copyB2B(enc, rel->delta.tuples, 0, nu, 0, (uint64_t)rel->delta.count * 8);
                    ctx.submitNoWait(enc);
                }
                if (seeded) ctx.deferDestroy(rel->delta.tuples);
                releaseBuf(st.deltaBuf);
                st.deltaBuf = nu;
                st.deltaBufCap = deltaNeed;
                rel->delta.tuples = nu;
            } else if (seeded) {
                if (rel->delta.count > 0) {
                    WGPUCommandEncoder enc = newEncoder(g);
                    copyB2B(enc, rel->delta.tuples, 0, st.deltaBuf, 0, (uint64_t)rel->delta.count * 8);
                    ctx.submitNoWait(enc);
                }
                ctx.deferDestroy(rel->delta.tuples);
                rel->delta.tuples = st.deltaBuf;
            }

            // Full ping-pong: inactive slot needs full.count + newtCap, with
            // ×1.3 growth headroom (create-time zero-fill is real GPU work).
            if (st.fullBufs.empty()) {
                st.fullBufs = { pairsBuf(g, "full[0]", 1), pairsBuf(g, "full[1]", 1) };
                st.fullBufCaps[0] = st.fullBufCaps[1] = 1;
                st.fullCur = 0;
            }
            uint32_t need = rel->full.count + st.newtCap;
            int inactive = 1 - st.fullCur;
            if (st.fullBufCaps[inactive] < need) {
                // A full container is bound as ONE storage binding in the
                // merge set-ops, so its byte size must stay under the
                // device's maxStorageBufferBindingSize (2^31 on this
                // wgpu/Vulkan stack). Clamp the 1.3x growth headroom to
                // that ceiling; if the hard need itself exceeds it the
                // dataset is out of this engine's single-binding reach
                // (httpd VA: 285.4M rows = 2.28GB > 2^31) — fail loudly.
                uint32_t bindRows = (uint32_t)(g.maxStorageBinding / 8);
                if (need > bindRows) {
                    fprintf(stderr, "FATAL: relation full container needs %u rows"
                        " (%.2f GB) — exceeds single storage binding limit %llu"
                        " (%u rows). Dataset beyond V2 single-binding capacity.\n",
                        need, need * 8.0 / 1e9,
                        (unsigned long long)g.maxStorageBinding, bindRows);
                    fflush(stderr);
                    exit(1);
                }
                releaseBuf(st.fullBufs[inactive]);
                uint32_t cap = (uint32_t)std::min((double)bindRows, std::ceil(need * 1.3));
                st.fullBufs[inactive] = pairsBuf(g, "full", cap);
                st.fullBufCaps[inactive] = cap;
            }

            capMax = std::max(capMax, st.newtBufCap);
            fullMax = std::max(fullMax, rel->full.count);
            outMax = std::max(outMax, need);
        }
        ctx.ensureSetopScratch(
            std::max({ capMax, fullMax, ctx.poolRows }),
            // b side must cover FULL containers too: the merge-phase
            // setDiff records (newt, full -> delta) with full as b, so a
            // dataset whose largest full exceeds poolRows (httpd VA hits
            // 120.9M at iter 8 vs 94.4M pool; postgresql 52.5M vs 44.0M)
            // tripped the scratch guard. Sizing only — no semantic change.
            std::max({ ctx.poolRows, capMax, fullMax }),
            std::max({ outMax, capMax, ctx.poolRows }));
    }

    int fixpointLoop(CtxV2& ctx) {
        Gpu& g = *ctx.g;
        uint32_t zero = 0;
        for (auto* rel : updateRelations) ctx.state(rel);
        for (auto* rel : tmpRelations) ctx.state(rel);
        for (auto* rel : updateRelations) {
            RelStateV2& st = ctx.state(rel);
            if (rel->delta.tuples == st.deltaBuf) rel->delta.tuples = nullptr;
            copyContainer(ctx, rel->delta, rel->full);
        }

        const bool iterLog = getenv("CSPA_ITER_LOG") != nullptr;
        auto iterT0 = std::chrono::high_resolution_clock::now();
        int iteration = 0;
        while (true) {
            ensureCapacities(ctx);

            for (auto& op : raOps) {
                if (op.kind == RaOpV2::Kind::Copy && op.copy.srcVer == Ver::FULL) {
                    if (!op.copy.copied) { op.copy.execute(ctx); op.copy.copied = true; }
                } else if (op.kind == RaOpV2::Kind::Copy) {
                    op.copy.execute(ctx);
                } else if (op.kind == RaOpV2::Kind::Join) {
                    op.join.execute(ctx);
                } else {
                    op.acopy.execute(ctx);
                }
            }

            for (auto* rel : tmpRelations) {
                RelStateV2& st = ctx.state(rel);
                rel->newt.tuples = nullptr;
                rel->newt.count = 0;
                wgpuQueueWriteBuffer(g.queue, st.newtCountBuf, 0, &zero, 4);
            }

            // ---- Merge phase: recorded per relation, zero readbacks ----
            size_t n = updateRelations.size();
            WGPUBuffer counters = u32Buf(g, "merge counters", 3 * n + 1);
            for (size_t i = 0; i < n; i++) {
                Relation* rel = updateRelations[i];
                RelStateV2& st = ctx.state(rel);
                WGPUBuffer newtBuf = rel->newt.tuples ? rel->newt.tuples : ctx.emptyPairs;
                uint32_t newtCapB = rel->newt.tuples ? st.newtBufCap : 1;
                WGPUBuffer fullBuf = rel->full.tuples ? rel->full.tuples : ctx.emptyPairs;
                uint32_t fullCount = rel->full.tuples ? rel->full.count : 0;
                WGPUCommandEncoder enc = newEncoder(g);

                RecordedSetOpV2 diff = recordSetOpPackedV2(ctx, enc, ctx.setDiff,
                    newtBuf, OperandV1::gpuSize(st.newtCountBuf, newtCapB),
                    fullBuf, OperandV1::host(fullCount),
                    st.deltaBuf, st.deltaBufCap);
                rel->delta.tuples = st.deltaBuf;
                // bs mode: delta index never probed in CSPA — skipped.

                int inactive = 1 - st.fullCur;
                uint32_t mergeCap = std::min(st.fullBufCaps[inactive], ctx.sc.outCap);
                RecordedSetOpV2 merged = recordSetOpPackedV2(ctx, enc, ctx.mergeDisjoint,
                    fullBuf, OperandV1::host(fullCount),
                    st.deltaBuf, OperandV1::gpuSize(diff.outSize, st.newtCap),
                    st.fullBufs[inactive], mergeCap, (int64_t)mergeCap);
                st.fullCur = inactive;
                rel->full.tuples = st.fullBufs[inactive];

                copyB2B(enc, diff.outSize, 0, counters, i * 12, 4);
                copyB2B(enc, merged.outSize, 0, counters, i * 12 + 4, 4);
                copyB2B(enc, st.newtCountBuf, 0, counters, i * 12 + 8, 4);
                ctx.submitNoWait(enc);
                if (diff.owns) ctx.deferDestroy(diff.outSize);
                if (merged.owns) ctx.deferDestroy(merged.outSize);
                ctx.flushDeferred();
                rel->newt.tuples = nullptr;
            }
            {
                WGPUCommandEncoder enc = newEncoder(g);
                copyB2B(enc, ctx.flagsBuf, 0, counters, 3 * n * 4, 4);
                ctx.submitNoWait(enc);
            }

            // ---- The iteration's single synchronisation point ----
            auto values = ctx.readAtSync(counters, (uint32_t)(3 * n + 1));
            releaseBuf(counters);
            uint32_t flags = values[3 * n];
            if (flags != 0) {
                fprintf(stderr, "FATAL: V2 capacity overflow (flags=%u: 1=pool 2=union 4=tmp)\n", flags);
                exit(1);
            }
            bool fixpoint = true;
            for (size_t i = 0; i < n; i++) {
                Relation* rel = updateRelations[i];
                RelStateV2& st = ctx.state(rel);
                rel->delta.count = values[i * 3];
                rel->full.count = values[i * 3 + 1];
                uint32_t newtCount = values[i * 3 + 2];
                rel->newt.count = 0;
                if (newtCount > st.newtCap * 0.8) {
                    st.newtCap = (uint32_t)std::ceil(newtCount * 1.25);
                }
                wgpuQueueWriteBuffer(g.queue, st.newtCountBuf, 0, &zero, 4);
                if (rel->delta.count > 0) fixpoint = false;
            }
            wgpuQueueWriteBuffer(g.queue, ctx.flagsBuf, 0, &zero, 4);

            iteration++;
            if (iterLog) {
                auto now = std::chrono::high_resolution_clock::now();
                printf("iter %d: wall=%.1fms", iteration,
                    std::chrono::duration<double, std::milli>(now - iterT0).count());
                for (size_t i = 0; i < n; i++)
                    printf(" %s.delta=%u", updateRelations[i]->name.c_str(), updateRelations[i]->delta.count);
                printf("\n");
                iterT0 = now;
            }
            if (fixpoint) break;
        }
        return iteration;
    }
};
