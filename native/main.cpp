// Native CSPA, three protocol variants (wgpu-native / Dawn switchable):
//   v0 — faithful (submit+wait per stage), hash join, 32-bit sort
//   v1 — indirect dispatch (browser V1 defaults: hash join, 32-bit sort)
//   v2 — batched readback CHAMPION config (bs join + fused merge + sortbits
//        auto + calibrated capacity policy), mirrors the browser 2.996 s run
// Mirrors app.ts + cspa.ts; correctness gated on known ground-truth counts.
//
// Usage: cspa_native <toy|linux|httpd|postgresql> [dataDir] [v0|v1|v2]
// Env:   CSPA_POOL=<rows>       V2 join-pool rows (default: linux champion 27262976)
//        CSPA_ITER_LOG=1        per-iteration wall + delta log
//        CSPA_SUBGROUP_SIZE=N   override assumed subgroup width (default 32)
#include "engine_v2.hpp"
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

// ---- shared program spec (cspa.ts registration order) ----------------------
struct OpSpec {
    char kind; // 'C' copy, 'J' join, 'A' acopy
    Relation* a{}; Ver av{};   // copy src / join inner / acopy src
    Relation* b{}; Ver bv{};   // join outer
    Relation* out{};           // dest / output
    const char* proj{};
};

template <typename Op, typename FC, typename FJ, typename FA>
static std::vector<Op> buildOps(const std::vector<OpSpec>& spec, FC fc, FJ fj, FA fa) {
    std::vector<Op> ops;
    for (auto& s : spec) {
        if (s.kind == 'C') ops.push_back(fc(s));
        else if (s.kind == 'J') ops.push_back(fj(s));
        else ops.push_back(fa(s));
    }
    return ops;
}

/** Protocol-primitive unit-price microbench (dataset arg "rtbench"):
 *  decomposes runtime×platform submit/wait/readback/alloc costs — the
 *  instrument behind the wgpu-vs-Dawn and consumer-vs-HPC gaps. */
static int runRtBench(Gpu& g) {
    auto med = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto nowMs = [] {
        return std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
    };
    WGPUBuffer a = pairsBuf(g, "rt a", 1), b = pairsBuf(g, "rt b", 1);

    // Warm up the queue path.
    for (int i = 0; i < 20; i++) { WGPUCommandEncoder e = newEncoder(g); submitAndWait(g, e); }

    // 1) fire-and-forget submit, amortised over 1000 (one trailing wait).
    {
        double t0 = nowMs();
        for (int i = 0; i < 1000; i++) { WGPUCommandEncoder e = newEncoder(g); submitEncoder(g, e); }
        gpuBlock(g);
        printf("rt: submit-nowait amortised    %.4f ms\n", (nowMs() - t0) / 1000.0);
    }
    // 2) empty submit + wait.
    {
        std::vector<double> s;
        for (int i = 0; i < 200; i++) {
            double t0 = nowMs();
            WGPUCommandEncoder e = newEncoder(g);
            submitAndWait(g, e);
            s.push_back(nowMs() - t0);
        }
        printf("rt: submit+wait median         %.4f ms\n", med(s));
    }
    // 3) submit(copy 8B)+wait.
    {
        std::vector<double> s;
        for (int i = 0; i < 200; i++) {
            double t0 = nowMs();
            WGPUCommandEncoder e = newEncoder(g);
            copyB2B(e, a, 0, b, 0, 8);
            submitAndWait(g, e);
            s.push_back(nowMs() - t0);
        }
        printf("rt: submit(copy)+wait median   %.4f ms\n", med(s));
    }
    // 4) 4-byte readback (decision point).
    {
        std::vector<double> s;
        for (int i = 0; i < 200; i++) {
            double t0 = nowMs();
            readU32s(g, a, 1);
            s.push_back(nowMs() - t0);
        }
        printf("rt: readback 4B median         %.4f ms\n", med(s));
    }
    // 5) 256MB buffer create + first-use (zero-init) + release.
    {
        std::vector<double> s;
        for (int i = 0; i < 20; i++) {
            double t0 = nowMs();
            WGPUBuffer big = makeBuf(g, "rt big", 256ull << 20, USAGE_SCM);
            WGPUCommandEncoder e = newEncoder(g);
            copyB2B(e, big, 0, b, 0, 8); // forces residency + zero-init
            submitAndWait(g, e);
            releaseBuf(big);
            s.push_back(nowMs() - t0);
        }
        printf("rt: 256MB alloc+init median    %.4f ms\n", med(s));
    }
    // 6) per-object churn (the V2 recording path allocates small size/args
    //    buffers + bind groups per op): 4KB buffer create+release x1000.
    {
        double t0 = nowMs();
        for (int i = 0; i < 1000; i++) {
            WGPUBuffer s = makeBuf(g, "rt small", 4096, USAGE_SCM);
            releaseBuf(s);
        }
        printf("rt: 4KB create+release amort   %.4f ms\n", (nowMs() - t0) / 1000.0);
    }
    // 7) bind group create+release x1000 (single storage entry).
    {
        WGPUBindGroupLayout bgl = makeBGL(g, { {0,'s'} });
        double t0 = nowMs();
        for (int i = 0; i < 1000; i++) {
            WGPUBindGroup bg = makeBindGroup(g, bgl, { {0, a} });
            wgpuBindGroupRelease(bg);
        }
        printf("rt: bindgroup create amort     %.4f ms\n", (nowMs() - t0) / 1000.0);
        wgpuBindGroupLayoutRelease(bgl);
    }
    releaseBuf(a); releaseBuf(b);
    printf("rt: done (submits=%llu waits=%llu readbacks=%llu)\n",
        (unsigned long long)g.submits, (unsigned long long)g.waits, (unsigned long long)g.readbacks);
    return 0;
}

int main(int argc, char** argv) {
    std::string dataset = argc > 1 ? argv[1] : "toy";
    std::string dataDir = argc > 2 ? argv[2] : "../public/data/cspa";
    std::string variant = argc > 3 ? argv[3] : "v0";
    std::string wgslDir = "wgsl";
    if (!std::ifstream(wgslDir + "/kernels/join_count.wgsl").good()) wgslDir = "../wgsl";

    printf("code: measure-v1 native %s (frozen kernels)\n", variant.c_str());
    printf("dataset: %s\n", dataset.c_str());

    if (dataset == "rtbench") {
        Gpu gb = bootGpu();
        return runRtBench(gb);
    }

    std::vector<uint32_t> assign, deref;
    if (dataset == "toy") makeToy(assign, deref);
    else {
        assign = readPairsBin(dataDir + "/" + dataset + "/assign.bin");
        deref = readPairsBin(dataDir + "/" + dataset + "/dereference.bin");
    }
    uint32_t maxId = 0;
    for (auto v : assign) maxId = std::max(maxId, v);
    for (auto v : deref) maxId = std::max(maxId, v);

    Gpu g = bootGpu();
    probeSubgroupWidth(g);
    // Probe cost is boot-phase; reset counters so run stats stay comparable
    // with the archived measurements (submits=3675 etc. for linux V0).
    g.submits = g.waits = g.readbacks = 0;

    // Engine setup per variant.
    int numPasses = 4;
    if (variant == "v2") {
        int bits = maxId < (1u << 16) ? 16 : maxId < (1u << 24) ? 24 : 32;
        numPasses = bits / 8;
        printf("sortBits: %d (dataset max id %u)\n", bits, maxId);
    }
    // Per-dataset pool defaults: max join total ×~1.1 (linux from RTX
    // calibration; httpd/postgresql from A100 e4cal LIE_DEBUG 2026-07-16).
    uint32_t poolRows = dataset == "toy"        ? (1u << 22)
                      : dataset == "httpd"      ? 94371840u
                      : dataset == "postgresql" ? 44040192u
                      :                           27262976u;
    if (const char* env = getenv("CSPA_POOL")) poolRows = (uint32_t)strtoul(env, nullptr, 10);

    Ctx ctxV0;
    CtxV1 ctx1;
    CtxV2 ctx2;
    Ctx* ctx = nullptr;
    if (variant == "v0") { ctxV0.init(g, 1ull << 29, wgslDir); ctx = &ctxV0; }
    else if (variant == "v1") { ctx1.initV1(g, 1ull << 29, wgslDir); ctx = &ctx1; }
    else if (variant == "v2") {
        if (dataset == "linux") {
            // Calibrated policy (browser app.ts, linux N-value logs ×~1.1).
            ctx2.newtCapInit = {
                { "value_flow_2__1_2", 5800000u }, { "value_flow_2__2_1", 5800000u },
                { "memory_alias_2__1_2", 7400000u }, { "memory_alias_2__2_1", 7400000u },
                { "value_alias_2__1_2", 12800000u },
                { "tmp_rel_def", 1u << 24 }, { "tmp_rel_ma1", 1u << 24 }, { "tmp_rel_ma2", 1u << 24 },
            };
        } else if (dataset == "httpd") {
            // A100 e4cal LIE_DEBUG peaks ×~1.1 (same source as app.ts):
            // VA 46.54M, MA 18.73M, VF 0.90M; tmp join totals ≤29.5M → 2^25.
            ctx2.newtCapInit = {
                { "value_flow_2__1_2", 1000000u }, { "value_flow_2__2_1", 1000000u },
                { "memory_alias_2__1_2", 20700000u }, { "memory_alias_2__2_1", 20700000u },
                { "value_alias_2__1_2", 51200000u },
                { "tmp_rel_def", 1u << 25 }, { "tmp_rel_ma1", 1u << 25 }, { "tmp_rel_ma2", 1u << 25 },
            };
        } else if (dataset == "postgresql") {
            // A100 e4cal: VA 30.06M, MA 9.14M, VF 2.97M ×~1.1; tmp ≤16.3M
            // → 2^25 (2^24 leaves <3% headroom).
            ctx2.newtCapInit = {
                { "value_flow_2__1_2", 3300000u }, { "value_flow_2__2_1", 3300000u },
                { "memory_alias_2__1_2", 10100000u }, { "memory_alias_2__2_1", 10100000u },
                { "value_alias_2__1_2", 33100000u },
                { "tmp_rel_def", 1u << 25 }, { "tmp_rel_ma1", 1u << 25 }, { "tmp_rel_ma2", 1u << 25 },
            };
        } else if (dataset == "toy") {
            for (const char* nm : { "value_flow_2__1_2", "value_flow_2__2_1",
                                    "memory_alias_2__1_2", "memory_alias_2__2_1",
                                    "value_alias_2__1_2", "tmp_rel_def", "tmp_rel_ma1", "tmp_rel_ma2" })
                ctx2.newtCapInit[nm] = 1u << 20;
        }
        printf("pool: %u rows\n", poolRows);
        ctx2.initV2(g, 1ull << 29, wgslDir, poolRows, numPasses);
        ctx = &ctx2;
    } else {
        fprintf(stderr, "unknown variant %s\n", variant.c_str());
        return 1;
    }
    printf("pipelines ready\n---\n");
    printf("Input assign rows: %zu\nInput dereference rows: %zu\n", assign.size() / 2, deref.size() / 2);

    auto revAssign = reversePairs(assign);
    auto revDeref = reversePairs(deref);

    Relation assign_2__2_1{ "assign_2__2_1" };
    Relation dereference_2__1_2{ "dereference_2__1_2" };
    Relation dereference_2__2_1{ "dereference_2__2_1" };
    loadRelation(*ctx, assign_2__2_1, revAssign);
    loadRelation(*ctx, dereference_2__1_2, deref);
    loadRelation(*ctx, dereference_2__2_1, revDeref);

    Relation value_flow_2__1_2{ "value_flow_2__1_2" };
    Relation value_flow_2__2_1{ "value_flow_2__2_1" };
    Relation memory_alias_2__1_2{ "memory_alias_2__1_2" };
    Relation memory_alias_2__2_1{ "memory_alias_2__2_1" };
    Relation value_alias_2__1_2{ "value_alias_2__1_2" }; value_alias_2__1_2.indexFlag = false;
    Relation tmp_rel_def{ "tmp_rel_def" }; tmp_rel_def.indexFlag = false; tmp_rel_def.tmpFlag = true;
    Relation tmp_rel_ma1{ "tmp_rel_ma1" }; tmp_rel_ma1.indexFlag = false; tmp_rel_ma1.tmpFlag = true;
    Relation tmp_rel_ma2{ "tmp_rel_ma2" }; tmp_rel_ma2.indexFlag = false; tmp_rel_ma2.tmpFlag = true;

    const std::vector<OpSpec> initSpec = {
        { 'C', &assign_2__2_1, Ver::FULL, nullptr, Ver::FULL, &value_flow_2__1_2, "cp_1" },
        { 'C', &assign_2__2_1, Ver::FULL, nullptr, Ver::FULL, &value_flow_2__1_2, "cp_2" },
        { 'C', &assign_2__2_1, Ver::FULL, nullptr, Ver::FULL, &value_flow_2__1_2, "cp_1_2" },
        { 'C', &assign_2__2_1, Ver::FULL, nullptr, Ver::FULL, &memory_alias_2__1_2, "cp_1" },
        { 'C', &assign_2__2_1, Ver::FULL, nullptr, Ver::FULL, &memory_alias_2__1_2, "cp_2" },
        { 'C', &value_flow_2__1_2, Ver::DELTA, nullptr, Ver::FULL, &value_flow_2__2_1, "cp_1_2" },
        { 'C', &memory_alias_2__1_2, Ver::DELTA, nullptr, Ver::FULL, &memory_alias_2__2_1, "cp_1_2" },
    };
    const std::vector<Relation*> initUpdate = {
        &value_flow_2__1_2, &value_flow_2__2_1, &memory_alias_2__1_2, &memory_alias_2__2_1 };

    const std::vector<OpSpec> anaSpec = {
        { 'J', &value_flow_2__1_2, Ver::FULL, &value_flow_2__2_1, Ver::DELTA, &value_flow_2__1_2, "join_10_11" },
        { 'J', &value_flow_2__2_1, Ver::FULL, &value_flow_2__1_2, Ver::DELTA, &value_flow_2__1_2, "join_01_11" },
        { 'J', &value_flow_2__1_2, Ver::FULL, &value_flow_2__1_2, Ver::DELTA, &value_alias_2__1_2, "join_01_11" },
        { 'J', &value_flow_2__1_2, Ver::FULL, &value_flow_2__1_2, Ver::DELTA, &value_alias_2__1_2, "join_10_11" },
        { 'J', &assign_2__2_1, Ver::FULL, &memory_alias_2__1_2, Ver::DELTA, &value_flow_2__1_2, "join_01_11" },
        { 'J', &dereference_2__1_2, Ver::FULL, &value_alias_2__1_2, Ver::DELTA, &tmp_rel_def, "join_10_11" },
        { 'J', &dereference_2__1_2, Ver::FULL, &tmp_rel_def, Ver::NEWT, &memory_alias_2__1_2, "join_10_11" },
        { 'J', &memory_alias_2__1_2, Ver::FULL, &value_flow_2__1_2, Ver::DELTA, &tmp_rel_ma1, "join_01_11" },
        { 'J', &value_flow_2__1_2, Ver::FULL, &memory_alias_2__1_2, Ver::DELTA, &tmp_rel_ma1, "join_10_11" },
        { 'J', &value_flow_2__1_2, Ver::FULL, &tmp_rel_ma1, Ver::NEWT, &value_alias_2__1_2, "join_10_11" },
        { 'J', &memory_alias_2__2_1, Ver::FULL, &value_flow_2__1_2, Ver::DELTA, &tmp_rel_ma2, "join_01_11" },
        { 'J', &value_flow_2__1_2, Ver::FULL, &tmp_rel_ma2, Ver::NEWT, &value_alias_2__1_2, "join_01_11" },
        { 'A', &value_flow_2__1_2, Ver::NEWT, nullptr, Ver::FULL, &value_flow_2__2_1, "cp_1_2" },
        { 'A', &memory_alias_2__1_2, Ver::NEWT, nullptr, Ver::FULL, &memory_alias_2__2_1, "cp_1_2" },
    };
    const std::vector<Relation*> anaUpdate = {
        &value_flow_2__1_2, &value_flow_2__2_1, &memory_alias_2__1_2,
        &memory_alias_2__2_1, &value_alias_2__1_2 };
    const std::vector<Relation*> anaTmp = { &tmp_rel_def, &tmp_rel_ma1, &tmp_rel_ma2 };

    int initIters = 0, anaIters = 0;
    double initMs = 0, anaMs = 0;
    auto ms = [](auto t0) {
        return std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t0).count();
    };

    if (variant == "v0") {
        auto mk = [](const OpSpec& s) {
            RaOp op{};
            if (s.kind == 'C') { op.kind = RaOp::Kind::Copy; op.copy = { s.a, s.av, s.out, s.proj }; }
            else if (s.kind == 'J') { op.kind = RaOp::Kind::Join; op.join = { s.a, s.av, s.b, s.bv, s.out, s.proj }; }
            else { op.kind = RaOp::Kind::ACopy; op.acopy = { s.a, s.out, s.proj }; }
            return op;
        };
        auto t0 = std::chrono::high_resolution_clock::now();
        LIE init;
        init.updateRelations = initUpdate;
        for (auto& s : initSpec) init.raOps.push_back(mk(s));
        initIters = init.fixpointLoop(ctxV0);
        initMs = ms(t0);
        auto t1 = std::chrono::high_resolution_clock::now();
        LIE ana;
        ana.updateRelations = anaUpdate;
        ana.tmpRelations = anaTmp;
        for (auto& s : anaSpec) ana.raOps.push_back(mk(s));
        anaIters = ana.fixpointLoop(ctxV0);
        anaMs = ms(t1);
    } else if (variant == "v1") {
        auto mk = [](const OpSpec& s) {
            RaOpV1 op{};
            if (s.kind == 'C') { op.kind = RaOpV1::Kind::Copy; op.copy = { s.a, s.av, s.out, s.proj }; }
            else if (s.kind == 'J') { op.kind = RaOpV1::Kind::Join; op.join = { s.a, s.av, s.b, s.bv, s.out, s.proj }; }
            else { op.kind = RaOpV1::Kind::ACopy; op.acopy = { s.a, s.out, s.proj }; }
            return op;
        };
        auto t0 = std::chrono::high_resolution_clock::now();
        LIEV1 init;
        init.updateRelations = initUpdate;
        for (auto& s : initSpec) init.raOps.push_back(mk(s));
        initIters = init.fixpointLoop(ctx1);
        initMs = ms(t0);
        auto t1 = std::chrono::high_resolution_clock::now();
        LIEV1 ana;
        ana.updateRelations = anaUpdate;
        ana.tmpRelations = anaTmp;
        for (auto& s : anaSpec) ana.raOps.push_back(mk(s));
        anaIters = ana.fixpointLoop(ctx1);
        anaMs = ms(t1);
    } else {
        auto mk = [](const OpSpec& s) {
            RaOpV2 op{};
            if (s.kind == 'C') { op.kind = RaOpV2::Kind::Copy; op.copy = { s.a, s.av, s.out, s.proj }; }
            else if (s.kind == 'J') { op.kind = RaOpV2::Kind::Join; op.join = { s.a, s.av, s.b, s.bv, s.out, s.proj }; }
            else { op.kind = RaOpV2::Kind::ACopy; op.acopy = { s.a, s.out, s.proj }; }
            return op;
        };
        auto t0 = std::chrono::high_resolution_clock::now();
        LIEV2 init;
        init.updateRelations = initUpdate;
        for (auto& s : initSpec) init.raOps.push_back(mk(s));
        initIters = init.fixpointLoop(ctx2);
        initMs = ms(t0);
        auto t1 = std::chrono::high_resolution_clock::now();
        LIEV2 ana;
        ana.updateRelations = anaUpdate;
        ana.tmpRelations = anaTmp;
        for (auto& s : anaSpec) ana.raOps.push_back(mk(s));
        anaIters = ana.fixpointLoop(ctx2);
        anaMs = ms(t1);
    }
    printf("fixpoint reached after %d iterations\ninit scc time: %.1f ms\n", initIters, initMs);
    printf("fixpoint reached after %d iterations\nanalysis scc time: %.1f ms\n", anaIters, anaMs);

    printf("---\n");
    Relation* rels[] = { &assign_2__2_1, &dereference_2__1_2, &value_flow_2__1_2, &value_flow_2__2_1,
                         &memory_alias_2__1_2, &memory_alias_2__2_1, &value_alias_2__1_2 };
    for (auto* r : rels) printf("%s full size: %u\n", r->name.c_str(), r->full.count);
    printf("end-to-end time: %.1f ms\n", initMs + anaMs);
    printf("host-device protocol: submits=%llu waits=%llu readbacks=%llu\n",
        (unsigned long long)g.submits, (unsigned long long)g.waits, (unsigned long long)g.readbacks);

    struct Expect { const char* ds; uint32_t vf, va, ma; };
    const Expect table[] = {
        { "toy", 57, 114, 42 },
        { "linux", 5509641, 30938106, 13777625 },
        { "httpd", 1365306, 234237608, 88905342 },
        { "postgresql", 3712452, 223793861, 89475479 },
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
