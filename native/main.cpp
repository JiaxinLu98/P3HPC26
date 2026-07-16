// V0 faithful CSPA, native end-to-end (wgpu-native / switchable to Dawn).
// Purpose: validate the browser-tax model prediction (V0-native ≈ GPU time
// + waits × native sync cost) with a real measurement. Mirrors app.ts +
// cspa.ts exactly; correctness gated on the known ground-truth counts
// (toy: CPU-reference values; linux: Souffle).
//
// Usage: cspa_native <toy|linux|httpd|postgresql> [dataDir=../public/data/cspa]
#include "engine.hpp"
#include <chrono>

static std::vector<uint32_t> readPairsBin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    auto n = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint32_t> v(n / 4);
    f.read((char*)v.data(), n);
    return v;
}

static void makeToy(std::vector<uint32_t>& assign, std::vector<uint32_t>& deref) {
    uint32_t seed = 0x12345678u;
    auto next = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    for (int i = 0; i < 40; i++) { assign.push_back(next() % 24); assign.push_back(next() % 24); }
    for (int i = 0; i < 40; i++) { deref.push_back(next() % 24); deref.push_back(next() % 24); }
}

static std::vector<uint32_t> reversePairs(const std::vector<uint32_t>& d) {
    std::vector<uint32_t> out(d.size());
    for (size_t i = 0; i < d.size() / 2; i++) { out[i*2] = d[i*2+1]; out[i*2+1] = d[i*2]; }
    return out;
}

static void loadRelation(Ctx& ctx, Relation& rel, const std::vector<uint32_t>& hostPairs) {
    uint32_t rows = (uint32_t)(hostPairs.size() / 2);
    if (rows == 0) return;
    Gpu& g = *ctx.g;
    WGPUBuffer pairs = pairsBuf(g, "full raw", rows);
    wgpuQueueWriteBuffer(g.queue, pairs, 0, hostPairs.data(), (uint64_t)rows * 8);
    loadContainer(ctx, rel.full, pairs, rows, false, true);
}

int main(int argc, char** argv) {
    std::string dataset = argc > 1 ? argv[1] : "toy";
    std::string dataDir = argc > 2 ? argv[2] : "../public/data/cspa";
    std::string wgslDir = "wgsl"; // copied next to the binary by CMake
    if (!std::ifstream(wgslDir + "/kernels/join_count.wgsl").good()) wgslDir = "../wgsl";

    printf("code: measure-v1 native V0 (frozen kernels)\n");
    printf("dataset: %s\n", dataset.c_str());
    Gpu g = bootGpu();
    Ctx ctx;
    ctx.init(g, 1ull << 29, wgslDir);
    printf("pipelines ready\n---\n");

    std::vector<uint32_t> assign, deref;
    if (dataset == "toy") makeToy(assign, deref);
    else {
        assign = readPairsBin(dataDir + "/" + dataset + "/assign.bin");
        deref = readPairsBin(dataDir + "/" + dataset + "/dereference.bin");
    }
    printf("Input assign rows: %zu\nInput dereference rows: %zu\n", assign.size() / 2, deref.size() / 2);

    auto revAssign = reversePairs(assign);
    auto revDeref = reversePairs(deref);

    // ---- relations (cspa.ts, identical registration order) ----
    Relation assign_2__2_1{ "assign_2__2_1" };
    Relation dereference_2__1_2{ "dereference_2__1_2" };
    Relation dereference_2__2_1{ "dereference_2__2_1" };
    loadRelation(ctx, assign_2__2_1, revAssign);
    loadRelation(ctx, dereference_2__1_2, deref);
    loadRelation(ctx, dereference_2__2_1, revDeref);

    Relation value_flow_2__1_2{ "value_flow_2__1_2" };
    Relation value_flow_2__2_1{ "value_flow_2__2_1" };
    Relation memory_alias_2__1_2{ "memory_alias_2__1_2" };
    Relation memory_alias_2__2_1{ "memory_alias_2__2_1" };

    auto t0 = std::chrono::high_resolution_clock::now();
    LIE init;
    init.updateRelations = { &value_flow_2__1_2, &value_flow_2__2_1, &memory_alias_2__1_2, &memory_alias_2__2_1 };
    auto mkCopy = [](Relation* s, Ver v, Relation* d, const char* p) {
        RaOp op{}; op.kind = RaOp::Kind::Copy; op.copy = { s, v, d, p }; return op;
    };
    auto mkJoin = [](Relation* ir, Ver iv, Relation* orr, Ver ov, Relation* out, const char* p) {
        RaOp op{}; op.kind = RaOp::Kind::Join; op.join = { ir, iv, orr, ov, out, p }; return op;
    };
    auto mkACopy = [](Relation* s, Relation* d, const char* p) {
        RaOp op{}; op.kind = RaOp::Kind::ACopy; op.acopy = { s, d, p }; return op;
    };
    init.raOps = {
        mkCopy(&assign_2__2_1, Ver::FULL, &value_flow_2__1_2, "cp_1"),
        mkCopy(&assign_2__2_1, Ver::FULL, &value_flow_2__1_2, "cp_2"),
        mkCopy(&assign_2__2_1, Ver::FULL, &value_flow_2__1_2, "cp_1_2"),
        mkCopy(&assign_2__2_1, Ver::FULL, &memory_alias_2__1_2, "cp_1"),
        mkCopy(&assign_2__2_1, Ver::FULL, &memory_alias_2__1_2, "cp_2"),
        mkCopy(&value_flow_2__1_2, Ver::DELTA, &value_flow_2__2_1, "cp_1_2"),
        mkCopy(&memory_alias_2__1_2, Ver::DELTA, &memory_alias_2__2_1, "cp_1_2"),
    };
    int initIters = init.fixpointLoop(ctx);
    double initMs = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    printf("fixpoint reached after %d iterations\ninit scc time: %.1f ms\n", initIters, initMs);

    Relation value_alias_2__1_2{ "value_alias_2__1_2" }; value_alias_2__1_2.indexFlag = false;
    Relation tmp_rel_def{ "tmp_rel_def" }; tmp_rel_def.indexFlag = false; tmp_rel_def.tmpFlag = true;
    Relation tmp_rel_ma1{ "tmp_rel_ma1" }; tmp_rel_ma1.indexFlag = false; tmp_rel_ma1.tmpFlag = true;
    Relation tmp_rel_ma2{ "tmp_rel_ma2" }; tmp_rel_ma2.indexFlag = false; tmp_rel_ma2.tmpFlag = true;

    auto t1 = std::chrono::high_resolution_clock::now();
    LIE ana;
    ana.updateRelations = { &value_flow_2__1_2, &value_flow_2__2_1, &memory_alias_2__1_2,
                            &memory_alias_2__2_1, &value_alias_2__1_2 };
    ana.tmpRelations = { &tmp_rel_def, &tmp_rel_ma1, &tmp_rel_ma2 };
    ana.raOps = {
        mkJoin(&value_flow_2__1_2, Ver::FULL, &value_flow_2__2_1, Ver::DELTA, &value_flow_2__1_2, "join_10_11"),
        mkJoin(&value_flow_2__2_1, Ver::FULL, &value_flow_2__1_2, Ver::DELTA, &value_flow_2__1_2, "join_01_11"),
        mkJoin(&value_flow_2__1_2, Ver::FULL, &value_flow_2__1_2, Ver::DELTA, &value_alias_2__1_2, "join_01_11"),
        mkJoin(&value_flow_2__1_2, Ver::FULL, &value_flow_2__1_2, Ver::DELTA, &value_alias_2__1_2, "join_10_11"),
        mkJoin(&assign_2__2_1, Ver::FULL, &memory_alias_2__1_2, Ver::DELTA, &value_flow_2__1_2, "join_01_11"),
        mkJoin(&dereference_2__1_2, Ver::FULL, &value_alias_2__1_2, Ver::DELTA, &tmp_rel_def, "join_10_11"),
        mkJoin(&dereference_2__1_2, Ver::FULL, &tmp_rel_def, Ver::NEWT, &memory_alias_2__1_2, "join_10_11"),
        mkJoin(&memory_alias_2__1_2, Ver::FULL, &value_flow_2__1_2, Ver::DELTA, &tmp_rel_ma1, "join_01_11"),
        mkJoin(&value_flow_2__1_2, Ver::FULL, &memory_alias_2__1_2, Ver::DELTA, &tmp_rel_ma1, "join_10_11"),
        mkJoin(&value_flow_2__1_2, Ver::FULL, &tmp_rel_ma1, Ver::NEWT, &value_alias_2__1_2, "join_10_11"),
        mkJoin(&memory_alias_2__2_1, Ver::FULL, &value_flow_2__1_2, Ver::DELTA, &tmp_rel_ma2, "join_01_11"),
        mkJoin(&value_flow_2__1_2, Ver::FULL, &tmp_rel_ma2, Ver::NEWT, &value_alias_2__1_2, "join_01_11"),
        mkACopy(&value_flow_2__1_2, &value_flow_2__2_1, "cp_1_2"),
        mkACopy(&memory_alias_2__1_2, &memory_alias_2__2_1, "cp_1_2"),
    };
    int anaIters = ana.fixpointLoop(ctx);
    double anaMs = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t1).count();
    printf("fixpoint reached after %d iterations\nanalysis scc time: %.1f ms\n", anaIters, anaMs);

    printf("---\n");
    Relation* rels[] = { &assign_2__2_1, &dereference_2__1_2, &value_flow_2__1_2, &value_flow_2__2_1,
                         &memory_alias_2__1_2, &memory_alias_2__2_1, &value_alias_2__1_2 };
    for (auto* r : rels) printf("%s full size: %u\n", r->name.c_str(), r->full.count);
    printf("end-to-end time: %.1f ms\n", initMs + anaMs);
    printf("host-device protocol: submits=%llu waits=%llu readbacks=%llu\n",
        (unsigned long long)g.submits, (unsigned long long)g.waits, (unsigned long long)g.readbacks);

    // ---- correctness gate against known ground truth ----
    struct Expect { const char* ds; uint32_t vf, va, ma; };
    const Expect table[] = {
        { "toy", 57, 114, 42 },                         // CPU reference (app.ts)
        { "linux", 5509641, 30938106, 13777625 },       // Souffle
        { "httpd", 1365306, 234237608, 88905342 },      // Souffle
        { "postgresql", 3712452, 223793861, 89475479 }, // Souffle
    };
    for (auto& e : table) {
        if (dataset == e.ds) {
            bool ok = value_flow_2__1_2.full.count == e.vf &&
                      value_alias_2__1_2.full.count == e.va &&
                      memory_alias_2__1_2.full.count == e.ma;
            printf("CORRECTNESS: %s\n", ok ? "PASS" : "FAIL");
            return ok ? 0 : 1;
        }
    }
    return 0;
}
