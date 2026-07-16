// V0 faithful engine, C++ port of src/{ctx,relation,setops_packed,ra,lie}.ts.
// Control flow matches the browser V0 line for line: submit+wait per stage,
// host ceil-div dispatch, readback at every decision point, chunked join
// materialisation with host binary-search readbacks, per-op scratch allocs.
#pragma once
#include "primitives.hpp"
#include <map>
#include <algorithm>
#include <chrono>
#include <string>

static constexpr double LOAD_FACTOR = 0.8;
static constexpr uint32_t TDR_SLICE = 1u << 20;
static constexpr uint32_t CHUNK_ROWS = 65535u * 256u - 256u;

struct Ctx {
    Gpu* g{};
    Sorter sorter;
    SplitPack sp;
    Dedup dedup;
    ByKeyOp setDiff, setUnion, mergeDisjoint;
    Scan scan;
    WGPUComputePipeline initIndexP{}, buildIndexP{}, joinCountP{};
    std::map<std::string, WGPUComputePipeline> joinResultP;  // per JOIN projection
    std::map<std::string, WGPUComputePipeline> copyProjectP; // per COPY projection

    void init(Gpu& gpu, uint64_t capacity, const std::string& wgslDir, int numPasses = 4) {
        g = &gpu;
        sorter.init(gpu, gpu.subgroupSize, wgslDir, numPasses);
        sp.init(gpu, wgslDir);
        dedup.init(gpu, capacity, wgslDir);
        setDiff.init(gpu, gpu.subgroupSize, capacity, 1, wgslDir);
        setUnion.init(gpu, gpu.subgroupSize, capacity, 2, wgslDir);
        mergeDisjoint.init(gpu, gpu.subgroupSize, capacity, 0, wgslDir);
        scan.init(gpu, wgslDir);

        initIndexP = makePipeline(gpu, "init_index",
            makeShader(gpu, "init_index", readFileText(wgslDir + "/kernels/init_index.wgsl")), "main");
        buildIndexP = makePipeline(gpu, "build_index",
            makeShader(gpu, "build_index", readFileText(wgslDir + "/kernels/build_index.wgsl")), "main");
        joinCountP = makePipeline(gpu, "join_count",
            makeShader(gpu, "join_count", readFileText(wgslDir + "/kernels/join_count.wgsl")), "main");

        const std::map<std::string, std::string> JOIN_PROJ = {
            { "join_10_11", "vec2<u32>(outer_t.y, inner_t.y)" },
            { "join_01_11", "vec2<u32>(inner_t.y, outer_t.y)" },
        };
        const std::map<std::string, std::string> COPY_PROJ = {
            { "cp_1",   "vec2<u32>(t.x, t.x)" },
            { "cp_2",   "vec2<u32>(t.y, t.y)" },
            { "cp_1_2", "vec2<u32>(t.y, t.x)" },
            { "cp_2_1", "vec2<u32>(t.x, t.y)" },
        };
        std::string jr = readFileText(wgslDir + "/kernels/join_result.wgsl");
        for (auto& [name, expr] : JOIN_PROJ) {
            joinResultP[name] = makePipeline(gpu, ("join_result:" + name).c_str(),
                makeShader(gpu, "join_result", replaceAll(jr, "__PROJECT__", expr)), "main");
        }
        std::string cp = readFileText(wgslDir + "/kernels/copy_project.wgsl");
        for (auto& [name, expr] : COPY_PROJ) {
            copyProjectP[name] = makePipeline(gpu, ("copy_project:" + name).c_str(),
                makeShader(gpu, "copy_project", replaceAll(cp, "__PROJECT__", expr)), "main");
        }
    }
};

// ---- containers (relation.ts) ---------------------------------------------

struct GRelContainer {
    WGPUBuffer tuples{};
    uint32_t count = 0;
    WGPUBuffer mapKey{}, mapVal{};
    uint32_t mapSize = 0;
};

inline void freeContainer(GRelContainer& c) {
    releaseBuf(c.tuples); releaseBuf(c.mapKey); releaseBuf(c.mapVal);
    c.tuples = c.mapKey = c.mapVal = nullptr;
    c.count = 0; c.mapSize = 0;
}

struct Relation {
    std::string name;
    GRelContainer full, delta, newt;
    bool indexFlag = true;
    bool tmpFlag = false;
};

inline void recordBuildIndex(Ctx& ctx, WGPUCommandEncoder enc, GRelContainer& c,
                             std::vector<WGPUBuffer>& scratch) {
    releaseBuf(c.mapKey); releaseBuf(c.mapVal);
    c.mapSize = (uint32_t)std::ceil((double)c.count / LOAD_FACTOR);
    Gpu& g = *ctx.g;
    c.mapKey = u32Buf(g, "index map keys", c.mapSize ? c.mapSize : 1);
    c.mapVal = u32Buf(g, "index map vals", c.mapSize ? c.mapSize : 1);
    WGPUBuffer msU = uniformU32s(g, "init_index map_size", { c.mapSize });
    dispatchPass(g, enc, ctx.initIndexP, { {0,c.mapKey},{1,c.mapVal},{2,msU} }, c.mapSize);
    WGPUBuffer bpU = uniformU32s(g, "build_index params", { c.count, c.mapSize });
    dispatchPass(g, enc, ctx.buildIndexP, { {0,c.tuples},{1,c.mapKey},{2,c.mapVal},{3,bpU} }, c.count);
    scratch.push_back(msU); scratch.push_back(bpU);
}

/** load_relation_container (relation.ts): takes ownership of `pairs`. */
inline void loadContainer(Ctx& ctx, GRelContainer& c, WGPUBuffer pairs, uint32_t count,
                          bool sortedFlag, bool buildIndexFlag) {
    Gpu& g = *ctx.g;
    GRelContainer old = c;
    c.tuples = pairs; c.count = count; c.mapKey = c.mapVal = nullptr; c.mapSize = 0;
    if (old.tuples && old.tuples != pairs) releaseBuf(old.tuples);
    releaseBuf(old.mapKey); releaseBuf(old.mapVal);
    if (count == 0) return;

    if (!sortedFlag) {
        lexSortSubmit(g, ctx.sorter, ctx.sp, pairs, count);
        WGPUBuffer deduped = pairsBuf(g, "dedup out", count);
        WGPUBuffer inSize = sizeBuf(g, "dedup in size", count);
        WGPUBuffer outSize = sizeBuf(g, "dedup out size", 0);
        WGPUCommandEncoder enc = newEncoder(g);
        ctx.dedup.record(enc, pairs, inSize, deduped, outSize);
        submitAndWait(g, enc);
        uint32_t dc = readU32s(g, outSize, 1)[0];
        releaseBuf(inSize); releaseBuf(outSize); releaseBuf(pairs);
        c.tuples = deduped; c.count = dc;
    }
    if (buildIndexFlag && c.count > 0) {
        std::vector<WGPUBuffer> scratch;
        WGPUCommandEncoder enc = newEncoder(g);
        recordBuildIndex(ctx, enc, c, scratch);
        submitAndWait(g, enc);
        for (auto b : scratch) releaseBuf(b);
    }
}

inline void copyContainer(Ctx& ctx, GRelContainer& dst, GRelContainer& src) {
    Gpu& g = *ctx.g;
    freeContainer(dst);
    if (!src.tuples || src.count == 0) return;
    WGPUBuffer pairs = pairsBuf(g, "container copy", src.count);
    WGPUCommandEncoder enc = newEncoder(g);
    copyB2B(enc, src.tuples, 0, pairs, 0, (uint64_t)src.count * 8);
    submitEncoder(g, enc);
    loadContainer(ctx, dst, pairs, src.count, true, true);
}

// ---- packed set-op adapters (setops_packed.ts) ----------------------------

struct PackedResult { WGPUBuffer pairs{}; uint32_t count = 0; };

inline PackedResult runByKeyOp(Ctx& ctx, ByKeyOp& op, WGPUBuffer aPairs, uint32_t aCount,
                               WGPUBuffer bPairs, uint32_t bCount, uint32_t outCapacity) {
    Gpu& g = *ctx.g;
    uint32_t aC = aCount ? aCount : 1, bC = bCount ? bCount : 1, oC = outCapacity ? outCapacity : 1;
    WGPUBuffer aKeys = u32Buf(g, "setop aKeys", aC), aVals = u32Buf(g, "setop aVals", aC);
    WGPUBuffer bKeys = u32Buf(g, "setop bKeys", bC), bVals = u32Buf(g, "setop bVals", bC);
    WGPUBuffer outKeys = u32Buf(g, "setop outKeys", oC), outVals = u32Buf(g, "setop outVals", oC);
    WGPUBuffer aSize = sizeBuf(g, "setop aSize", aCount);
    WGPUBuffer bSize = sizeBuf(g, "setop bSize", bCount);
    WGPUBuffer outSize = sizeBuf(g, "setop outSize", 0);

    std::vector<WGPUBuffer> scratch;
    WGPUCommandEncoder enc = newEncoder(g);
    if (aCount > 0) scratch.push_back(ctx.sp.recordSplit(enc, aPairs, aKeys, aVals, aCount, 0));
    if (bCount > 0) scratch.push_back(ctx.sp.recordSplit(enc, bPairs, bKeys, bVals, bCount, 0));
    op.record(enc, aKeys, aVals, aSize, bKeys, bVals, bSize, outKeys, outVals, outSize);
    submitAndWait(g, enc);

    uint32_t count = readU32s(g, outSize, 1)[0];
    WGPUBuffer pairs = pairsBuf(g, "setop result", count ? count : 1);
    if (count > 0) {
        WGPUCommandEncoder e2 = newEncoder(g);
        scratch.push_back(ctx.sp.recordPack(e2, outKeys, outVals, pairs, count));
        submitAndWait(g, e2);
    }
    for (auto b : { aKeys, aVals, bKeys, bVals, outKeys, outVals, aSize, bSize, outSize }) releaseBuf(b);
    for (auto b : scratch) releaseBuf(b);
    return { pairs, count };
}

inline PackedResult setDifferencePacked(Ctx& c, WGPUBuffer a, uint32_t an, WGPUBuffer b, uint32_t bn) {
    return runByKeyOp(c, c.setDiff, a, an, b, bn, an > 0 ? an : 1);
}
inline PackedResult setUnionPacked(Ctx& c, WGPUBuffer a, uint32_t an, WGPUBuffer b, uint32_t bn) {
    return runByKeyOp(c, c.setUnion, a, an, b, bn, an + bn > 0 ? an + bn : 1);
}
inline PackedResult mergeDisjointPacked(Ctx& c, WGPUBuffer a, uint32_t an, WGPUBuffer b, uint32_t bn) {
    return runByKeyOp(c, c.mergeDisjoint, a, an, b, bn, an + bn > 0 ? an + bn : 1);
}

// ---- RA ops (ra.ts) --------------------------------------------------------

enum class Ver { FULL, DELTA, NEWT };
inline GRelContainer& resolve(Relation& r, Ver v) {
    return v == Ver::FULL ? r.full : v == Ver::DELTA ? r.delta : r.newt;
}

/** mergeIntoNewt (ra.ts): takes ownership of resultPairs. */
inline void mergeIntoNewt(Ctx& ctx, Relation& rel, WGPUBuffer resultPairs, uint32_t resultCount) {
    Gpu& g = *ctx.g;
    GRelContainer& newt = rel.newt;
    if (rel.tmpFlag) {
        if (!newt.tuples || newt.count == 0) {
            freeContainer(newt);
            newt.tuples = resultPairs; newt.count = resultCount;
            return;
        }
        WGPUBuffer merged = pairsBuf(g, "newt concat", newt.count + resultCount);
        WGPUCommandEncoder enc = newEncoder(g);
        copyB2B(enc, newt.tuples, 0, merged, 0, (uint64_t)newt.count * 8);
        copyB2B(enc, resultPairs, 0, merged, (uint64_t)newt.count * 8, (uint64_t)resultCount * 8);
        submitAndWait(g, enc);
        releaseBuf(resultPairs);
        uint32_t total = newt.count + resultCount;
        freeContainer(newt);
        newt.tuples = merged; newt.count = total;
        return;
    }
    if (!newt.tuples || newt.count == 0) {
        loadContainer(ctx, newt, resultPairs, resultCount, false, false);
        return;
    }
    GRelContainer tmp{};
    loadContainer(ctx, tmp, resultPairs, resultCount, false, false);
    if (tmp.count == 0) { freeContainer(tmp); return; }
    PackedResult u = setUnionPacked(ctx, newt.tuples, newt.count, tmp.tuples, tmp.count);
    freeContainer(tmp);
    freeContainer(newt);
    newt.tuples = u.pairs; newt.count = u.count;
}

struct RelationalJoin {
    Relation* innerRel; Ver innerVer;
    Relation* outerRel; Ver outerVer;
    Relation* outputRel;
    std::string proj;

    void execute(Ctx& ctx) {
        Gpu& g = *ctx.g;
        GRelContainer& inner = resolve(*innerRel, innerVer);
        GRelContainer& outer = resolve(*outerRel, outerVer);
        if (!outer.tuples || outer.count == 0) return;
        if (!inner.tuples || inner.count == 0) return;
        if (!inner.mapKey) { fprintf(stderr, "join inner %s has no index\n", innerRel->name.c_str()); exit(1); }

        WGPUBuffer counts = u32Buf(g, "join counts", outer.count);
        WGPUBuffer params = uniformU32s(g, "join params", { outer.count, inner.count, inner.mapSize });
        std::vector<WGPUBuffer> scratch;
        for (uint32_t s = 0; s < outer.count; s += TDR_SLICE) {
            WGPUBuffer sliceU = uniformU32s(g, "join slice", { s });
            WGPUCommandEncoder enc = newEncoder(g);
            dispatchPass(g, enc, ctx.joinCountP,
                { {0,outer.tuples},{1,inner.tuples},{2,inner.mapKey},{3,inner.mapVal},
                  {4,counts},{5,params},{6,sliceU} },
                std::min(TDR_SLICE, outer.count - s));
            submitAndWait(g, enc);
            releaseBuf(sliceU);
        }

        WGPUBuffer offsets = u32Buf(g, "join offsets", outer.count);
        {
            WGPUCommandEncoder enc = newEncoder(g);
            copyB2B(enc, counts, 0, offsets, 0, (uint64_t)outer.count * 4);
            std::vector<WGPUBuffer> ss;
            ctx.scan.recordLevel(enc, offsets, outer.count, ss);
            submitAndWait(g, enc);
            for (auto b : ss) releaseBuf(b);
        }
        uint32_t lastOffset = readU32s(g, offsets, 1, (uint64_t)(outer.count - 1) * 4)[0];
        uint32_t lastCount = readU32s(g, counts, 1, (uint64_t)(outer.count - 1) * 4)[0];
        uint64_t total = (uint64_t)lastOffset + lastCount;
        if (total == 0) { releaseBuf(counts); releaseBuf(offsets); releaseBuf(params); return; }

        auto offsetAt = [&](uint32_t i) -> uint64_t {
            return i >= outer.count ? total : readU32s(g, offsets, 1, (uint64_t)i * 4)[0];
        };
        uint32_t lo = 0; uint64_t baseOffset = 0;
        while (lo < outer.count) {
            uint32_t hi = outer.count;
            if (total - baseOffset > CHUNK_ROWS) {
                uint32_t a = lo + 1, b = outer.count;
                while (a < b) {
                    uint32_t mid = (a + b + 1) >> 1;
                    uint64_t v = offsetAt(mid);
                    if (v - baseOffset <= CHUNK_ROWS) a = mid; else b = mid - 1;
                }
                hi = a > lo + 1 ? a : lo + 1;
            }
            uint64_t chunkEnd = offsetAt(hi);
            uint32_t rows = (uint32_t)(chunkEnd - baseOffset);
            if (rows > 0) {
                WGPUBuffer result = pairsBuf(g, "join result chunk", rows);
                for (uint32_t s = lo; s < hi; s += TDR_SLICE) {
                    WGPUBuffer chunkU = uniformU32s(g, "join chunk", { s, (uint32_t)baseOffset, hi });
                    WGPUCommandEncoder enc = newEncoder(g);
                    dispatchPass(g, enc, ctx.joinResultP[proj],
                        { {0,outer.tuples},{1,inner.tuples},{2,inner.mapKey},{3,inner.mapVal},
                          {4,counts},{5,offsets},{6,result},{7,params},{8,chunkU} },
                        std::min(TDR_SLICE, hi - s));
                    submitAndWait(g, enc);
                    releaseBuf(chunkU);
                }
                mergeIntoNewt(ctx, *outputRel, result, rows);
            }
            lo = hi;
            baseOffset = chunkEnd;
        }
        releaseBuf(counts); releaseBuf(offsets); releaseBuf(params);
        (void)scratch;
    }
};

struct RelationalCopy {
    Relation* srcRel; Ver srcVer;
    Relation* destRel;
    std::string proj;
    bool copied = false;

    void execute(Ctx& ctx) {
        Gpu& g = *ctx.g;
        GRelContainer& src = resolve(*srcRel, srcVer);
        if (!src.tuples || src.count == 0) return;
        WGPUBuffer out = pairsBuf(g, "copy result", src.count);
        WGPUBuffer cnt = uniformU32s(g, "copy count", { src.count });
        WGPUCommandEncoder enc = newEncoder(g);
        dispatchPass(g, enc, ctx.copyProjectP[proj], { {0,src.tuples},{1,out},{2,cnt} }, src.count);
        submitAndWait(g, enc);
        releaseBuf(cnt);
        mergeIntoNewt(ctx, *destRel, out, src.count);
    }
};

struct RelationalACopy {
    Relation* srcRel;
    Relation* destRel;
    std::string proj;

    void execute(Ctx& ctx) {
        Gpu& g = *ctx.g;
        GRelContainer& src = srcRel->newt;
        if (!src.tuples || src.count == 0) { freeContainer(destRel->newt); return; }
        WGPUBuffer out = pairsBuf(g, "acopy result", src.count);
        WGPUBuffer cnt = uniformU32s(g, "acopy count", { src.count });
        WGPUCommandEncoder enc = newEncoder(g);
        dispatchPass(g, enc, ctx.copyProjectP[proj], { {0,src.tuples},{1,out},{2,cnt} }, src.count);
        submitAndWait(g, enc);
        releaseBuf(cnt);
        loadContainer(ctx, destRel->newt, out, src.count, false, true);
    }
};

// ---- LIE (lie.ts) ----------------------------------------------------------

struct RaOp {
    enum class Kind { Join, Copy, ACopy } kind;
    RelationalJoin join;
    RelationalCopy copy;
    RelationalACopy acopy;
};

struct LIE {
    std::vector<Relation*> updateRelations, tmpRelations;
    std::vector<RaOp> raOps;

    int fixpointLoop(Ctx& ctx) {
        Gpu& g = *ctx.g;
        for (auto* rel : updateRelations) copyContainer(ctx, rel->delta, rel->full);

        // CSPA_ITER_LOG=1: per-iteration wall + delta sizes (mirrors the
        // browser LIE_DEBUG record; used by the protocol-tax figure).
        const bool iterLog = getenv("CSPA_ITER_LOG") != nullptr;
        auto iterT0 = std::chrono::high_resolution_clock::now();
        int iteration = 0;
        while (true) {
            for (auto& op : raOps) {
                if (op.kind == RaOp::Kind::Copy && op.copy.srcVer == Ver::FULL) {
                    if (!op.copy.copied) { op.copy.execute(ctx); op.copy.copied = true; }
                } else if (op.kind == RaOp::Kind::Copy) {
                    op.copy.execute(ctx);
                } else if (op.kind == RaOp::Kind::Join) {
                    op.join.execute(ctx);
                } else {
                    op.acopy.execute(ctx);
                }
            }
            for (auto* rel : tmpRelations) freeContainer(rel->newt);

            bool fixpoint = true;
            for (auto* rel : updateRelations) {
                if (!rel->newt.tuples || rel->newt.count == 0) {
                    freeContainer(rel->delta);
                    continue;
                }
                PackedResult diff;
                if (!rel->full.tuples || rel->full.count == 0) {
                    diff = { rel->newt.tuples, rel->newt.count };
                    rel->newt.tuples = nullptr; rel->newt.count = 0;
                } else {
                    diff = setDifferencePacked(ctx, rel->newt.tuples, rel->newt.count,
                                               rel->full.tuples, rel->full.count);
                }
                if (diff.count > 0) fixpoint = false;
                freeContainer(rel->newt);

                loadContainer(ctx, rel->delta, diff.pairs, diff.count, true, true);

                if (rel->delta.count > 0) {
                    if (!rel->full.tuples || rel->full.count == 0) {
                        WGPUBuffer merged = pairsBuf(g, "full seed", rel->delta.count);
                        WGPUCommandEncoder enc = newEncoder(g);
                        copyB2B(enc, rel->delta.tuples, 0, merged, 0, (uint64_t)rel->delta.count * 8);
                        submitAndWait(g, enc);
                        releaseBuf(rel->full.tuples);
                        rel->full.tuples = merged; rel->full.count = rel->delta.count;
                    } else {
                        PackedResult m = mergeDisjointPacked(ctx, rel->full.tuples, rel->full.count,
                                                             rel->delta.tuples, rel->delta.count);
                        releaseBuf(rel->full.tuples);
                        rel->full.tuples = m.pairs; rel->full.count = m.count;
                    }
                    if (rel->indexFlag) {
                        std::vector<WGPUBuffer> scratch;
                        WGPUCommandEncoder enc = newEncoder(g);
                        recordBuildIndex(ctx, enc, rel->full, scratch);
                        submitAndWait(g, enc);
                        for (auto b : scratch) releaseBuf(b);
                    }
                }
            }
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
