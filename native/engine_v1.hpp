// V1 (indirect dispatch) engine — C++ port of src/v1/{ctx,relation,setops,
// ra,lie}_v1.ts, faithful browser-V1 defaults (hash join, no fused/soa,
// 32-bit sort). Pass chains are recorded into single encoders with
// GPU-resident sizes; the host waits only at true decision points.
#pragma once
#include "engine.hpp"

/** ceil(count / 0.8) as (count*5+3)>>2 — bit-identical to index_meta.wgsl. */
inline uint32_t mapSizeV1(uint32_t count) {
    return count == 0 ? 0 : (uint32_t)(((uint64_t)count * 5 + 3) / 4);
}

struct CtxV1 : Ctx {
    ArgsWriter argsWriter;
    WGPUComputePipeline indexMetaP{}, initIndexMetaP{}, buildIndexMetaP{}, chunkBoundsP{};
    // Buffers whose last use is submitted, awaiting a safe release point.
    std::vector<WGPUBuffer> deferredBufs;
    std::vector<SortBuffers> deferredSbs;

    void initV1(Gpu& gpu, uint64_t capacity, const std::string& wgslDir, int numPasses = 4) {
        init(gpu, capacity, wgslDir, numPasses);
        argsWriter.init(gpu, wgslDir);
        auto mk = [&](const char* name, const char* file) {
            return makePipeline(gpu, name,
                makeShader(gpu, name, readFileText(wgslDir + std::string("/kernels/") + file)), "main");
        };
        indexMetaP = mk("index_meta", "index_meta.wgsl");
        initIndexMetaP = mk("init_index_meta", "init_index_meta.wgsl");
        buildIndexMetaP = mk("build_index_meta", "build_index_meta.wgsl");
        chunkBoundsP = mk("chunk_bounds", "chunk_bounds.wgsl");
    }

    WGPUBuffer argsBuf(const char* label) {
        return makeBuf(*g, label, 12,
            (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect));
    }
    void deferDestroy(WGPUBuffer b) { if (b) deferredBufs.push_back(b); }
    void deferDestroy(SortBuffers& sb) { deferredSbs.push_back(sb); }
    void flushDeferred() {
        for (auto b : deferredBufs) releaseBuf(b);
        for (auto& sb : deferredSbs) sb.destroy();
        deferredBufs.clear();
        deferredSbs.clear();
    }
    /** Readback that flushes deferred releases (only safe after the wait). */
    std::vector<uint32_t> readAtSync(WGPUBuffer src, uint32_t numWords) {
        auto v = readU32s(*g, src, numWords);
        flushDeferred();
        return v;
    }
    void submitNoWait(WGPUCommandEncoder enc) { submitEncoder(*g, enc); }
};

// ---- relation_v1.ts --------------------------------------------------------

inline void recordBuildIndexMetaV1(CtxV1& ctx, WGPUCommandEncoder enc, GRelContainer& c,
                                   WGPUBuffer countSrc, uint32_t addend, uint32_t capacityCount) {
    Gpu& g = *ctx.g;
    ctx.deferDestroy(c.mapKey);
    ctx.deferDestroy(c.mapVal);
    uint32_t capMap = mapSizeV1(capacityCount > 1 ? capacityCount : 1);
    if (capMap < 1) capMap = 1;
    c.mapKey = u32Buf(g, "index map keys", capMap);
    c.mapVal = u32Buf(g, "index map vals", capMap);

    WGPUBuffer meta = u32Buf(g, "index meta", 2);
    WGPUBuffer addendU = uniformU32s(g, "index meta addend", { addend });
    WGPUBuffer initArgs = ctx.argsBuf("init_index args");
    WGPUBuffer buildArgs = ctx.argsBuf("build_index args");

    dispatchPass(g, enc, ctx.indexMetaP,
        { {0,countSrc},{1,addendU},{2,meta},{3,initArgs},{4,buildArgs} }, 1);
    dispatchIndirect(g, enc, ctx.initIndexMetaP,
        { {0,c.mapKey},{1,c.mapVal},{2,meta} }, initArgs);
    dispatchIndirect(g, enc, ctx.buildIndexMetaP,
        { {0,c.tuples},{1,c.mapKey},{2,c.mapVal},{3,meta} }, buildArgs);

    for (auto b : { meta, addendU, initArgs, buildArgs }) ctx.deferDestroy(b);
}

/** Recorded (not submitted) lex sort with host-known count; per-call sort
 *  buffers deferred to the caller's sync point (gpu_lex_sort.recordGPULexSort). */
inline void recordLexSortV1(CtxV1& ctx, WGPUCommandEncoder enc, WGPUBuffer pairs, uint32_t count) {
    if (count == 0) return;
    Gpu& g = *ctx.g;
    SortBuffers sb1 = ctx.sorter.createSortBuffers(count);
    SortBuffers sb2 = ctx.sorter.createSortBuffers(count);
    ctx.deferDestroy(ctx.sp.recordSplit(enc, pairs, sb1.keysA, sb1.payloadA, count, 1));
    sorterSort(g, ctx.sorter, enc, sb1, count);
    uint64_t bytes = (uint64_t)count * 4;
    copyB2B(enc, sb1.finalValues(ctx.sorter.numPasses), 0, sb2.keysA, 0, bytes);
    copyB2B(enc, sb1.finalKeys(ctx.sorter.numPasses), 0, sb2.payloadA, 0, bytes);
    sorterSort(g, ctx.sorter, enc, sb2, count);
    ctx.deferDestroy(ctx.sp.recordPack(enc,
        sb2.finalKeys(ctx.sorter.numPasses), sb2.finalValues(ctx.sorter.numPasses), pairs, count));
    ctx.deferDestroy(sb1);
    ctx.deferDestroy(sb2);
}

/** V1 load for UNSORTED input: records sort+dedup(+meta index) into `enc`,
 *  takes ownership of `pairs`, returns the GPU-resident post-dedup count. */
inline WGPUBuffer recordLoadContainerV1(CtxV1& ctx, WGPUCommandEncoder enc, GRelContainer& c,
                                        WGPUBuffer pairs, uint32_t count, bool buildIndexFlag) {
    Gpu& g = *ctx.g;
    if (c.tuples && c.tuples != pairs) ctx.deferDestroy(c.tuples);
    ctx.deferDestroy(c.mapKey);
    ctx.deferDestroy(c.mapVal);
    c.mapKey = c.mapVal = nullptr;
    c.mapSize = 0;

    recordLexSortV1(ctx, enc, pairs, count);
    WGPUBuffer deduped = pairsBuf(g, "dedup out", count);
    WGPUBuffer inSize = sizeBuf(g, "dedup in size", count);
    WGPUBuffer outSize = sizeBuf(g, "dedup out size", 0);
    ctx.dedup.record(enc, pairs, inSize, deduped, outSize);
    ctx.deferDestroy(pairs);
    ctx.deferDestroy(inSize);
    c.tuples = deduped;
    c.count = 0; // unknown until the caller's readback
    if (buildIndexFlag) {
        recordBuildIndexMetaV1(ctx, enc, c, outSize, 0, count);
    }
    return outSize;
}

// ---- setops_v1.ts -----------------------------------------------------------

/** One set-op operand: host-known count OR GPU size buffer + capacity bound. */
struct OperandV1 {
    uint32_t count = 0;         // host size (gpu == false)
    WGPUBuffer sizeBuf = nullptr; // GPU size (gpu == true)
    uint32_t capacity = 0;
    bool gpu = false;
    static OperandV1 host(uint32_t c) { OperandV1 o; o.count = c; o.capacity = c; return o; }
    static OperandV1 gpuSize(WGPUBuffer b, uint32_t cap) {
        OperandV1 o; o.sizeBuf = b; o.capacity = cap; o.gpu = true; return o;
    }
};

struct RecordedSetOpV1 { WGPUBuffer pairs{}; WGPUBuffer outSize{}; };

inline RecordedSetOpV1 recordSetOpPackedV1(CtxV1& ctx, WGPUCommandEncoder enc, ByKeyOp& op,
                                           WGPUBuffer aPairs, OperandV1 aSize,
                                           WGPUBuffer bPairs, OperandV1 bSize,
                                           uint32_t outCapacity) {
    Gpu& g = *ctx.g;
    uint32_t aCap = aSize.capacity > 1 ? aSize.capacity : 1;
    uint32_t bCap = bSize.capacity > 1 ? bSize.capacity : 1;
    uint32_t oCap = outCapacity > 1 ? outCapacity : 1;
    WGPUBuffer aKeys = u32Buf(g, "setop aKeys", aCap), aVals = u32Buf(g, "setop aVals", aCap);
    WGPUBuffer bKeys = u32Buf(g, "setop bKeys", bCap), bVals = u32Buf(g, "setop bVals", bCap);
    WGPUBuffer outKeys = u32Buf(g, "setop outKeys", oCap), outVals = u32Buf(g, "setop outVals", oCap);
    WGPUBuffer outSize = sizeBuf(g, "setop outSize", 0);

    auto recordSplit = [&](WGPUBuffer pairs, WGPUBuffer keys, WGPUBuffer vals, OperandV1& s) -> WGPUBuffer {
        if (!s.gpu) {
            ctx.deferDestroy(ctx.sp.recordSplit(enc, pairs, keys, vals, s.count, 0));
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
    WGPUBuffer aSizeBuf = recordSplit(aPairs, aKeys, aVals, aSize);
    WGPUBuffer bSizeBuf = recordSplit(bPairs, bKeys, bVals, bSize);

    op.record(enc, aKeys, aVals, aSizeBuf, bKeys, bVals, bSizeBuf, outKeys, outVals, outSize);

    WGPUBuffer packArgs = ctx.argsBuf("setop pack args");
    ctx.argsWriter.recordSimpleArgs(enc, outSize, packArgs);
    WGPUBuffer pairs = pairsBuf(g, "setop result", oCap);
    ctx.sp.recordPackIndirect(enc, outKeys, outVals, pairs, outSize, packArgs);

    for (auto b : { aKeys, aVals, bKeys, bVals, outKeys, outVals, packArgs }) ctx.deferDestroy(b);
    return { pairs, outSize };
}

// ---- ra_v1.ts ---------------------------------------------------------------

/** Sort+dedup(+union) for fresh result tuples; ONE readback (final count).
 *  Takes ownership of resultPairs. */
inline void mergeIntoNewtV1(CtxV1& ctx, Relation& rel, WGPUBuffer resultPairs, uint32_t resultCount) {
    Gpu& g = *ctx.g;
    GRelContainer& newt = rel.newt;
    if (rel.tmpFlag) {
        if (!newt.tuples || newt.count == 0) {
            freeContainer(newt);
            newt.tuples = resultPairs;
            newt.count = resultCount;
            return;
        }
        WGPUBuffer merged = pairsBuf(g, "newt concat", (uint64_t)newt.count + resultCount);
        WGPUCommandEncoder enc = newEncoder(g);
        copyB2B(enc, newt.tuples, 0, merged, 0, (uint64_t)newt.count * 8);
        copyB2B(enc, resultPairs, 0, merged, (uint64_t)newt.count * 8, (uint64_t)resultCount * 8);
        ctx.submitNoWait(enc);
        ctx.deferDestroy(resultPairs);
        ctx.deferDestroy(newt.tuples);
        newt.count = newt.count + resultCount;
        newt.tuples = merged;
        return;
    }

    WGPUCommandEncoder enc = newEncoder(g);
    if (!newt.tuples || newt.count == 0) {
        WGPUBuffer outSize = recordLoadContainerV1(ctx, enc, newt, resultPairs, resultCount, false);
        ctx.submitNoWait(enc);
        uint32_t count = ctx.readAtSync(outSize, 1)[0];
        releaseBuf(outSize);
        newt.count = count;
        return;
    }

    GRelContainer tmp{};
    WGPUBuffer tmpSize = recordLoadContainerV1(ctx, enc, tmp, resultPairs, resultCount, false);
    RecordedSetOpV1 uni = recordSetOpPackedV1(ctx, enc, ctx.setUnion,
        newt.tuples, OperandV1::host(newt.count),
        tmp.tuples, OperandV1::gpuSize(tmpSize, resultCount),
        newt.count + resultCount);
    ctx.submitNoWait(enc);
    ctx.deferDestroy(tmp.tuples);
    ctx.deferDestroy(newt.tuples);
    uint32_t count = ctx.readAtSync(uni.outSize, 1)[0];
    releaseBuf(tmpSize);
    releaseBuf(uni.outSize);
    newt.tuples = uni.pairs;
    newt.count = count;
}

struct RelationalJoinV1 {
    Relation* innerRel{}; Ver innerVer{};
    Relation* outerRel{}; Ver outerVer{};
    Relation* outputRel{};
    std::string proj;

    void execute(CtxV1& ctx) {
        GRelContainer& inner = resolve(*innerRel, innerVer);
        GRelContainer& outer = resolve(*outerRel, outerVer);
        if (!outer.tuples || outer.count == 0) return;
        if (!inner.tuples || inner.count == 0) return;
        if (!inner.mapKey) { fprintf(stderr, "FATAL: V1 join inner %s has no index\n", innerRel->name.c_str()); exit(1); }
        Gpu& g = *ctx.g;

        // Phase 1: counts (TDR slices, no waits) + scan + one 8-byte readback.
        WGPUBuffer counts = u32Buf(g, "join counts", outer.count);
        WGPUBuffer params = uniformU32s(g, "join params", { outer.count, inner.count, inner.mapSize });
        for (uint32_t s = 0; s < outer.count; s += TDR_SLICE) {
            WGPUBuffer sliceU = uniformU32s(g, "join slice", { s });
            WGPUCommandEncoder enc = newEncoder(g);
            dispatchPass(g, enc, ctx.joinCountP,
                { {0,outer.tuples},{1,inner.tuples},{2,inner.mapKey},{3,inner.mapVal},
                  {4,counts},{5,params},{6,sliceU} },
                std::min(TDR_SLICE, outer.count - s));
            ctx.submitNoWait(enc);
            ctx.deferDestroy(sliceU);
        }

        WGPUBuffer offsets = u32Buf(g, "join offsets", outer.count);
        WGPUBuffer totalRb = u32Buf(g, "join total", 2);
        {
            WGPUCommandEncoder enc = newEncoder(g);
            copyB2B(enc, counts, 0, offsets, 0, (uint64_t)outer.count * 4);
            std::vector<WGPUBuffer> scratch;
            ctx.scan.recordLevel(enc, offsets, outer.count, scratch);
            copyB2B(enc, offsets, (uint64_t)(outer.count - 1) * 4, totalRb, 0, 4);
            copyB2B(enc, counts, (uint64_t)(outer.count - 1) * 4, totalRb, 4, 4);
            ctx.submitNoWait(enc);
            for (auto b : scratch) ctx.deferDestroy(b);
        }

        auto tv = ctx.readAtSync(totalRb, 2);
        releaseBuf(totalRb);
        uint64_t total = (uint64_t)tv[0] + tv[1];
        if (total == 0) {
            releaseBuf(counts); releaseBuf(offsets); releaseBuf(params);
            return;
        }

        // Chunk plan: fast path or one GPU kernel + one readback.
        struct Chunk { uint32_t lo, base, hi, end; };
        std::vector<Chunk> chunks;
        if (total <= CHUNK_ROWS) {
            chunks.push_back({ 0, 0, outer.count, (uint32_t)total });
        } else {
            uint32_t maxChunks = 2 * (uint32_t)((total + CHUNK_ROWS - 1) / CHUNK_ROWS) + 1;
            WGPUBuffer boundsParams = uniformU32s(g, "chunk bounds params",
                { outer.count, CHUNK_ROWS, (uint32_t)total, maxChunks });
            WGPUBuffer bounds = u32Buf(g, "chunk bounds", 2ull * maxChunks);
            WGPUCommandEncoder enc = newEncoder(g);
            dispatchPass(g, enc, ctx.chunkBoundsP,
                { {0,offsets},{1,boundsParams},{2,bounds} }, 1);
            ctx.submitNoWait(enc);
            auto pairsV = ctx.readAtSync(bounds, 2 * maxChunks);
            releaseBuf(bounds);
            releaseBuf(boundsParams);
            uint32_t lo = 0, base = 0;
            for (uint32_t k = 0; k < maxChunks && lo < outer.count; k++) {
                chunks.push_back({ lo, base, pairsV[k * 2], pairsV[k * 2 + 1] });
                lo = pairsV[k * 2];
                base = pairsV[k * 2 + 1];
            }
        }

        // Phase 2: materialise + merge per chunk (slices without waits).
        for (auto& c : chunks) {
            uint32_t rows = c.end - c.base;
            if (rows == 0) continue;
            WGPUBuffer result = pairsBuf(g, "join result chunk", rows);
            for (uint32_t s = c.lo; s < c.hi; s += TDR_SLICE) {
                WGPUBuffer chunkU = uniformU32s(g, "join chunk", { s, c.base, c.hi });
                WGPUCommandEncoder enc = newEncoder(g);
                dispatchPass(g, enc, ctx.joinResultP[proj],
                    { {0,outer.tuples},{1,inner.tuples},{2,inner.mapKey},{3,inner.mapVal},
                      {4,counts},{5,offsets},{6,result},{7,params},{8,chunkU} },
                    std::min(TDR_SLICE, c.hi - s));
                ctx.submitNoWait(enc);
                ctx.deferDestroy(chunkU);
            }
            mergeIntoNewtV1(ctx, *outputRel, result, rows);
        }

        releaseBuf(counts); releaseBuf(offsets); releaseBuf(params);
    }
};

struct RelationalCopyV1 {
    Relation* srcRel{}; Ver srcVer{};
    Relation* destRel{};
    std::string proj;
    bool copied = false;

    void execute(CtxV1& ctx) {
        GRelContainer& src = resolve(*srcRel, srcVer);
        if (!src.tuples || src.count == 0) return;
        Gpu& g = *ctx.g;
        WGPUBuffer out = pairsBuf(g, "copy result", src.count);
        WGPUBuffer countU = uniformU32s(g, "copy count", { src.count });
        WGPUCommandEncoder enc = newEncoder(g);
        dispatchPass(g, enc, ctx.copyProjectP[proj], { {0,src.tuples},{1,out},{2,countU} }, src.count);
        ctx.submitNoWait(enc);
        ctx.deferDestroy(countU);
        mergeIntoNewtV1(ctx, *destRel, out, src.count);
    }
};

struct RelationalACopyV1 {
    Relation* srcRel{};
    Relation* destRel{};
    std::string proj;

    void execute(CtxV1& ctx) {
        GRelContainer& src = srcRel->newt;
        if (!src.tuples || src.count == 0) {
            freeContainer(destRel->newt);
            return;
        }
        Gpu& g = *ctx.g;
        WGPUBuffer out = pairsBuf(g, "acopy result", src.count);
        WGPUBuffer countU = uniformU32s(g, "acopy count", { src.count });
        WGPUCommandEncoder enc = newEncoder(g);
        dispatchPass(g, enc, ctx.copyProjectP[proj], { {0,src.tuples},{1,out},{2,countU} }, src.count);
        ctx.deferDestroy(countU);
        // REPLACE dest newt: sort + dedup + meta index, one encoder.
        WGPUBuffer outSize = recordLoadContainerV1(ctx, enc, destRel->newt, out, src.count, true);
        ctx.submitNoWait(enc);
        uint32_t n = ctx.readAtSync(outSize, 1)[0];
        releaseBuf(outSize);
        destRel->newt.count = n;
        destRel->newt.mapSize = mapSizeV1(n);
    }
};

struct RaOpV1 {
    enum class Kind { Join, Copy, ACopy } kind{};
    RelationalJoinV1 join;
    RelationalCopyV1 copy;
    RelationalACopyV1 acopy;
};

// ---- lie_v1.ts --------------------------------------------------------------

struct LIEV1 {
    std::vector<Relation*> updateRelations, tmpRelations;
    std::vector<RaOpV1> raOps;

    int fixpointLoop(CtxV1& ctx) {
        Gpu& g = *ctx.g;
        // Ctx-level copyContainer (V0 semantics, matches browser V1's use).
        for (auto* rel : updateRelations) copyContainer(ctx, rel->delta, rel->full);

        const bool iterLog = getenv("CSPA_ITER_LOG") != nullptr;
        auto iterT0 = std::chrono::high_resolution_clock::now();
        int iteration = 0;
        while (true) {
            for (auto& op : raOps) {
                if (op.kind == RaOpV1::Kind::Copy && op.copy.srcVer == Ver::FULL) {
                    if (!op.copy.copied) { op.copy.execute(ctx); op.copy.copied = true; }
                } else if (op.kind == RaOpV1::Kind::Copy) {
                    op.copy.execute(ctx);
                } else if (op.kind == RaOpV1::Kind::Join) {
                    op.join.execute(ctx);
                } else {
                    op.acopy.execute(ctx);
                }
            }

            for (auto* rel : tmpRelations) {
                ctx.deferDestroy(rel->newt.tuples);
                rel->newt.tuples = nullptr;
                rel->newt.count = 0;
            }

            // ---- Merge phase: recorded, one readback at the end ----
            size_t n = updateRelations.size();
            WGPUBuffer counters = u32Buf(g, "merge counters", 2 * n);
            std::vector<std::pair<Relation*, size_t>> pending;
            bool fixpoint = true;

            for (size_t i = 0; i < n; i++) {
                Relation* rel = updateRelations[i];
                GRelContainer& newt = rel->newt;
                if (!newt.tuples || newt.count == 0) {
                    ctx.deferDestroy(rel->delta.tuples);
                    ctx.deferDestroy(rel->delta.mapKey);
                    ctx.deferDestroy(rel->delta.mapVal);
                    rel->delta = GRelContainer{};
                    continue;
                }

                WGPUCommandEncoder enc = newEncoder(g);
                if (!rel->full.tuples || rel->full.count == 0) {
                    // diff == newt (host count known).
                    uint32_t count = newt.count;
                    ctx.deferDestroy(rel->delta.tuples);
                    rel->delta.tuples = newt.tuples;
                    rel->delta.count = count;
                    newt.tuples = nullptr;
                    newt.count = 0;
                    std::vector<WGPUBuffer> scratch;
                    recordBuildIndex(ctx, enc, rel->delta, scratch);

                    WGPUBuffer merged = pairsBuf(g, "full seed", count);
                    copyB2B(enc, rel->delta.tuples, 0, merged, 0, (uint64_t)count * 8);
                    ctx.deferDestroy(rel->full.tuples);
                    rel->full.tuples = merged;
                    rel->full.count = count;
                    if (rel->indexFlag) {
                        recordBuildIndex(ctx, enc, rel->full, scratch);
                    }
                    ctx.submitNoWait(enc);
                    for (auto b : scratch) ctx.deferDestroy(b);
                    if (count > 0) fixpoint = false;
                    continue;
                }

                // delta' = newt − full; full = full ⊎ delta'; sizes on GPU.
                RecordedSetOpV1 diff = recordSetOpPackedV1(ctx, enc, ctx.setDiff,
                    newt.tuples, OperandV1::host(newt.count),
                    rel->full.tuples, OperandV1::host(rel->full.count),
                    newt.count);
                ctx.deferDestroy(rel->delta.tuples);
                rel->delta.tuples = diff.pairs;
                recordBuildIndexMetaV1(ctx, enc, rel->delta, diff.outSize, 0, newt.count);

                uint32_t capacity = rel->full.count + newt.count;
                RecordedSetOpV1 merged = recordSetOpPackedV1(ctx, enc, ctx.mergeDisjoint,
                    rel->full.tuples, OperandV1::host(rel->full.count),
                    diff.pairs, OperandV1::gpuSize(diff.outSize, newt.count),
                    capacity);
                ctx.deferDestroy(rel->full.tuples);
                rel->full.tuples = merged.pairs;
                if (rel->indexFlag) {
                    recordBuildIndexMetaV1(ctx, enc, rel->full, merged.outSize, 0, capacity);
                }

                copyB2B(enc, diff.outSize, 0, counters, i * 8, 4);
                copyB2B(enc, merged.outSize, 0, counters, i * 8 + 4, 4);
                ctx.submitNoWait(enc);
                ctx.deferDestroy(diff.outSize);
                ctx.deferDestroy(merged.outSize);
                ctx.deferDestroy(newt.tuples);
                newt.tuples = nullptr;
                newt.count = 0;
                pending.push_back({ rel, i });
            }

            // The iteration's single synchronisation point.
            if (pending.empty()) {
                g.waits++;
                gpuBlock(g);
                ctx.flushDeferred();
            } else {
                auto values = ctx.readAtSync(counters, (uint32_t)(2 * n));
                for (auto& [rel, idx] : pending) {
                    rel->delta.count = values[idx * 2];
                    rel->delta.mapSize = mapSizeV1(rel->delta.count);
                    rel->full.count = values[idx * 2 + 1];
                    if (rel->indexFlag) rel->full.mapSize = mapSizeV1(rel->full.count);
                    if (rel->delta.count > 0) fixpoint = false;
                }
            }
            releaseBuf(counters);

            iteration++;
            if (iterLog) {
                auto now = std::chrono::high_resolution_clock::now();
                printf("iter %d: wall=%.1fms", iteration,
                    std::chrono::duration<double, std::milli>(now - iterT0).count());
                for (auto* rel : updateRelations)
                    printf(" %s.delta=%u", rel->name.c_str(), rel->delta.count);
                printf("\n");
                iterT0 = now;
            }
            if (fixpoint) break;
        }
        return iteration;
    }
};
