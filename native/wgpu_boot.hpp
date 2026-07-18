// Native bootstrap for the V0 faithful port (wgpu-native v24 C API).
// Idioms cribbed from the Polaris-validated eclat_cpp harness:
// callback-info + ProcessEvents for async setup, wgpuDevicePoll(wait=true)
// as the blocking fence, WGPUNativeFeature_Subgroup for the DPI kernel.
#pragma once
#include <webgpu/webgpu.h>
#ifdef WEBGPU_BACKEND_WGPU
#include <webgpu/wgpu.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static WGPUStringView sv(const char* s) { return { s, s ? strlen(s) : 0 }; }

struct Gpu {
    WGPUInstance instance = nullptr;
    WGPUAdapter adapter = nullptr;
    WGPUDevice device = nullptr;
    WGPUQueue queue = nullptr;
    uint32_t subgroupSize = 32;
    // Granted device limits (queried post-creation): single-binding ceiling
    // governs the largest relation container V2 can merge without splitting.
    uint64_t maxStorageBinding = 1ull << 31;
    // Host-device protocol counters (same semantics as the browser Ctx.stats).
    uint64_t submits = 0, waits = 0, readbacks = 0;
};

namespace boot_detail {
inline bool done = false;
inline WGPUAdapter adp = nullptr;
inline WGPUDevice dev = nullptr;
inline void onAdapter(WGPURequestAdapterStatus s, WGPUAdapter a, WGPUStringView m, void*, void*) {
    if (s != WGPURequestAdapterStatus_Success) { fprintf(stderr, "adapter: %.*s\n", (int)m.length, m.data); exit(1); }
    adp = a; done = true;
}
inline void onDevice(WGPURequestDeviceStatus s, WGPUDevice d, WGPUStringView m, void*, void*) {
    if (s != WGPURequestDeviceStatus_Success) { fprintf(stderr, "device: %.*s\n", (int)m.length, m.data); exit(1); }
    dev = d; done = true;
}
inline void onError(WGPUDevice const*, WGPUErrorType t, WGPUStringView m, void*, void*) {
    fprintf(stderr, "[WebGPU error %u] %.*s\n", (unsigned)t, (int)m.length, m.data);
    // Fail fast: any uncaptured device error (validation / OOM) invalidates
    // the measurement — a silent cascade produces garbage counts that only
    // the correctness gate would catch (seen: Dawn OOM on 6GB → counts 0).
    fprintf(stderr, "FATAL: uncaptured device error — aborting run\n");
    fflush(stderr);
    exit(1);
}
inline bool mapDone = false;
inline void onMap(WGPUMapAsyncStatus s, WGPUStringView m, void*, void*) {
    if (s != WGPUMapAsyncStatus_Success) { fprintf(stderr, "map: %.*s\n", (int)m.length, m.data); exit(1); }
    mapDone = true;
}
inline bool workDone = false;
inline void onWorkDone(WGPUQueueWorkDoneStatus, void*, void*) { workDone = true; }
} // namespace boot_detail

// Backend-split blocking fence. wgpu-native has wgpuDevicePoll(wait=true);
// Dawn's C API has no poll — the equivalent is OnSubmittedWorkDone +
// ProcessEvents, which is also exactly what the browser V0 does.
inline void gpuBlock(Gpu& g) {
#ifdef WEBGPU_BACKEND_WGPU
    wgpuDevicePoll(g.device, true, nullptr);
#else
    using namespace boot_detail;
    workDone = false;
    WGPUQueueWorkDoneCallbackInfo wi{};
    wi.mode = WGPUCallbackMode_AllowProcessEvents;
    wi.callback = onWorkDone;
    wgpuQueueOnSubmittedWorkDone(g.queue, wi);
    while (!workDone) wgpuInstanceProcessEvents(g.instance);
#endif
}

inline Gpu bootGpu() {
    using namespace boot_detail;
    Gpu g;
    WGPUInstanceDescriptor id{};
    g.instance = wgpuCreateInstance(&id);

    WGPURequestAdapterOptions ao{};
    ao.powerPreference = WGPUPowerPreference_HighPerformance;
    done = false;
    WGPURequestAdapterCallbackInfo ac{};
    ac.mode = WGPUCallbackMode_AllowProcessEvents;
    ac.callback = onAdapter;
    wgpuInstanceRequestAdapter(g.instance, &ao, ac);
    while (!done) wgpuInstanceProcessEvents(g.instance);
    g.adapter = adp;

    // Environment archive (P3 methodology; mirrors app.ts).
    WGPUAdapterInfo ai{};
    wgpuAdapterGetInfo(g.adapter, &ai);
    printf("backendType: %d (1=Null 2=WebGPU 3=D3D11 4=D3D12 5=Metal 6=Vulkan 7=GL)\n", (int)ai.backendType);
    printf("adapter: %.*s | %.*s\n",
        (int)ai.device.length, ai.device.data ? ai.device.data : "?",
        (int)ai.description.length, ai.description.data ? ai.description.data : "?");
    // wgpu-native v24's C header has no subgroup-size query (the JS
    // adapter.info.subgroupMinSize/MaxSize fields are absent) — API-surface
    // divergence from the browser. Default 32 (NVIDIA/Apple/AMD-wave32);
    // override with CSPA_SUBGROUP_SIZE for other hardware.
    if (const char* env = getenv("CSPA_SUBGROUP_SIZE")) g.subgroupSize = (uint32_t)atoi(env);
    printf("subgroup size (assumed, no v24 C-API query): %u\n", g.subgroupSize);

    WGPULimits lim{};
    wgpuAdapterGetLimits(g.adapter, &lim);
    // Sentinel trap: u64::MAX in an adapter *report* means "unlimited", but
    // the same value in a device *request* is WGPU_LIMIT_U64_UNDEFINED =
    // "use spec default" (256MB maxBufferSize) — which crashed httpd on
    // Polaris. Clamp to concrete values.
    //
    // Ceiling choice (2026-07-16): the browser column lives under a hard
    // 2GB cap, which makes httpd's V2 shape structurally infeasible there
    // (VA full 234.2M rows + newt capacity > 268.4M-row/2GB buffer). The
    // NATIVE deployment is not bound by the browser's ceiling — take the
    // adapter's true limits up to 4GB-4 (the u32-indexing ceiling). The
    // ceiling belongs to the host, not to WGSL. CSPA_MAX_BUFFER overrides
    // for platform experiments (e.g. reproducing the 2GB browser cap).
    uint64_t CAP = 0xFFFFFFFCull; // 4GB - 4
    if (const char* env = getenv("CSPA_MAX_BUFFER")) CAP = strtoull(env, nullptr, 10);
    const uint64_t BIND_CAP = CAP > 0xFFFFFFFCull ? 0xFFFFFFFCull : CAP;
    if (lim.maxBufferSize > CAP) lim.maxBufferSize = CAP;
    if (lim.maxStorageBufferBindingSize > BIND_CAP) lim.maxStorageBufferBindingSize = BIND_CAP;
    printf("maxBufferSize: %llu, maxWorkgroupStorage: %u\n",
        (unsigned long long)lim.maxBufferSize, lim.maxComputeWorkgroupStorageSize);

    // Subgroups: a wgpu-native extension enum vs a core Dawn feature —
    // same capability, two different C identifiers (implementation-axis note).
#ifdef WEBGPU_BACKEND_WGPU
    const WGPUFeatureName SG_FEATURE = (WGPUFeatureName)WGPUNativeFeature_Subgroup;
#else
    const WGPUFeatureName SG_FEATURE = WGPUFeatureName_Subgroups;
#endif
    bool hasTQ = wgpuAdapterHasFeature(g.adapter, WGPUFeatureName_TimestampQuery);
    bool hasSG = wgpuAdapterHasFeature(g.adapter, SG_FEATURE);
    printf("features: timestamp-query=%d subgroups=%d, subgroupSize=%u\n",
        hasTQ ? 1 : 0, hasSG ? 1 : 0, g.subgroupSize);
    if (!hasSG) {
        fprintf(stderr, "FATAL: subgroups unavailable (required by the balanced-path DPI kernel).\n");
        exit(1);
    }
    std::vector<WGPUFeatureName> feats{ SG_FEATURE };

    WGPUDeviceDescriptor dd{};
    dd.label = sv("cspa-native");
    dd.requiredLimits = &lim;              // request adapter maxima, like app.ts
    dd.defaultQueue.label = sv("q");
    dd.uncapturedErrorCallbackInfo.callback = onError;
    dd.requiredFeatureCount = feats.size();
    dd.requiredFeatures = feats.data();
    done = false;
    WGPURequestDeviceCallbackInfo dc{};
    dc.mode = WGPUCallbackMode_AllowProcessEvents;
    dc.callback = onDevice;
    wgpuAdapterRequestDevice(g.adapter, &dd, dc);
    while (!done) wgpuInstanceProcessEvents(g.instance);
    g.device = dev;
    g.queue = wgpuDeviceGetQueue(g.device);
    // Verify the limits actually granted — httpd/postgresql need >256MB
    // buffers; a device silently at spec defaults must be a fatal error,
    // not a mid-run validation crash (seen on Polaris E6b, 2026-07-16).
    WGPULimits dlim{};
    wgpuDeviceGetLimits(g.device, &dlim);
    printf("device limits: maxBufferSize=%llu maxStorageBufferBindingSize=%llu\n",
        (unsigned long long)dlim.maxBufferSize, (unsigned long long)dlim.maxStorageBufferBindingSize);
    fflush(stdout);   // boot prints must survive a later abort (buffered stdout was lost on SIGABRT)
    g.maxStorageBinding = dlim.maxStorageBufferBindingSize;
    if (dlim.maxBufferSize < lim.maxBufferSize) {
        fprintf(stderr, "FATAL: device maxBufferSize %llu < adapter %llu — requiredLimits not honored\n",
            (unsigned long long)dlim.maxBufferSize, (unsigned long long)lim.maxBufferSize);
        exit(1);
    }
    return g;
}

// ---- helpers -------------------------------------------------------------

inline std::string readFileText(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    auto n = f.tellg(); f.seekg(0);
    std::string s((size_t)n, '\0'); f.read(s.data(), n);
    return s;
}

inline std::string replaceAll(std::string s, const std::string& from, const std::string& to) {
    size_t p = 0;
    while ((p = s.find(from, p)) != std::string::npos) { s.replace(p, from.size(), to); p += to.size(); }
    return s;
}

inline WGPUShaderModule makeShader(Gpu& g, const char* label, const std::string& codeIn) {
    std::string code = codeIn;
#ifdef WEBGPU_BACKEND_WGPU
    // Dialect divergence (Tint vs Naga v24): Tint REQUIRES `enable subgroups;`
    // before using subgroup builtins; Naga v24 REJECTS the directive as an
    // unknown enable-extension and accepts the builtins ungated. Strip it here.
    size_t p;
    while ((p = code.find("enable subgroups;")) != std::string::npos)
        code.erase(p, strlen("enable subgroups;"));
#endif
    WGPUShaderSourceWGSL w{};
    w.chain.sType = WGPUSType_ShaderSourceWGSL;
    w.code = { code.c_str(), code.size() };
    WGPUShaderModuleDescriptor d{};
    d.nextInChain = &w.chain;
    d.label = sv(label);
    return wgpuDeviceCreateShaderModule(g.device, &d);
}

/** layout:'auto' compute pipeline, exactly like the TS side. */
inline WGPUComputePipeline makePipeline(Gpu& g, const char* label, WGPUShaderModule sm, const char* entry) {
    WGPUComputePipelineDescriptor cd{};
    cd.label = sv(label);
    cd.layout = nullptr; // auto
    cd.compute.module = sm;
    cd.compute.entryPoint = sv(entry);
    return wgpuDeviceCreateComputePipeline(g.device, &cd);
}

inline WGPUBuffer makeBuf(Gpu& g, const char* label, uint64_t size, WGPUBufferUsage usage) {
    WGPUBufferDescriptor d{};
    d.label = sv(label);
    d.size = size < 4 ? 4 : size;
    d.usage = usage;
    return wgpuDeviceCreateBuffer(g.device, &d);
}

static constexpr WGPUBufferUsage USAGE_SCM =
    (WGPUBufferUsage)(WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);

inline WGPUBuffer pairsBuf(Gpu& g, const char* label, uint64_t count) {
    return makeBuf(g, label, count * 8, USAGE_SCM);
}
inline WGPUBuffer u32Buf(Gpu& g, const char* label, uint64_t count) {
    return makeBuf(g, label, count * 4, USAGE_SCM);
}
inline WGPUBuffer sizeBuf(Gpu& g, const char* label, uint32_t value) {
    WGPUBuffer b = makeBuf(g, label, 4, USAGE_SCM);
    wgpuQueueWriteBuffer(g.queue, b, 0, &value, 4);
    return b;
}
inline WGPUBuffer uniformU32s(Gpu& g, const char* label, const std::vector<uint32_t>& vals) {
    uint64_t size = ((vals.size() * 4 + 15) / 16) * 16;
    if (size < 16) size = 16;
    WGPUBuffer b = makeBuf(g, label, size,
        (WGPUBufferUsage)(WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst));
    wgpuQueueWriteBuffer(g.queue, b, 0, vals.data(), vals.size() * 4);
    return b;
}

inline void submitEncoder(Gpu& g, WGPUCommandEncoder enc) {
    WGPUCommandBufferDescriptor cbd{};
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, &cbd);
    wgpuQueueSubmit(g.queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuCommandEncoderRelease(enc);
    g.submits++;
}

/** The faithful-port synchronisation point (browser: onSubmittedWorkDone). */
inline void submitAndWait(Gpu& g, WGPUCommandEncoder enc) {
    submitEncoder(g, enc);
    g.waits++;
    gpuBlock(g);
}

/** Host readback of numWords u32s (browser: Ctx.readU32s). */
inline std::vector<uint32_t> readU32s(Gpu& g, WGPUBuffer src, uint32_t numWords, uint64_t byteOffset = 0) {
    using namespace boot_detail;
    WGPUBuffer staging = makeBuf(g, "readback staging", (uint64_t)numWords * 4,
        (WGPUBufferUsage)(WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead));
    WGPUCommandEncoderDescriptor ed{};
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g.device, &ed);
    wgpuCommandEncoderCopyBufferToBuffer(enc, src, byteOffset, staging, 0, (uint64_t)numWords * 4);
    submitEncoder(g, enc);
    g.waits++; g.readbacks++;
    mapDone = false;
    WGPUBufferMapCallbackInfo mi{};
    mi.mode = WGPUCallbackMode_AllowProcessEvents;
    mi.callback = onMap;
    wgpuBufferMapAsync(staging, WGPUMapMode_Read, 0, (size_t)numWords * 4, mi);
#ifdef WEBGPU_BACKEND_WGPU
    while (!mapDone) wgpuDevicePoll(g.device, true, nullptr);
#else
    while (!mapDone) wgpuInstanceProcessEvents(g.instance);
#endif
    const uint32_t* p = (const uint32_t*)wgpuBufferGetConstMappedRange(staging, 0, (size_t)numWords * 4);
    std::vector<uint32_t> out(p, p + numWords);
    wgpuBufferUnmap(staging);
    wgpuBufferRelease(staging);
    return out;
}

inline WGPUCommandEncoder newEncoder(Gpu& g) {
    WGPUCommandEncoderDescriptor ed{};
    return wgpuDeviceCreateCommandEncoder(g.device, &ed);
}

// ---- bind groups & dispatch ----------------------------------------------

struct Bind { uint32_t binding; WGPUBuffer buf; };

inline WGPUBindGroup makeBindGroup(Gpu& g, WGPUBindGroupLayout bgl, const std::vector<Bind>& binds) {
    std::vector<WGPUBindGroupEntry> entries;
    for (const auto& b : binds) {
        WGPUBindGroupEntry e{};
        e.binding = b.binding;
        e.buffer = b.buf;
        e.offset = 0;
        e.size = wgpuBufferGetSize(b.buf);
        entries.push_back(e);
    }
    WGPUBindGroupDescriptor bd{};
    bd.layout = bgl;
    bd.entryCount = entries.size();
    bd.entries = entries.data();
    return wgpuDeviceCreateBindGroup(g.device, &bd);
}

/** Explicit compute BGL: (binding, type) with type in {'s','r','u'} =
 *  storage / read-only-storage / uniform (mirrors the TS explicit layouts). */
inline WGPUBindGroupLayout makeBGL(Gpu& g, const std::vector<std::pair<uint32_t, char>>& slots) {
    std::vector<WGPUBindGroupLayoutEntry> es;
    for (auto& [binding, t] : slots) {
        WGPUBindGroupLayoutEntry e{};
        e.binding = binding;
        e.visibility = WGPUShaderStage_Compute;
        e.buffer.type = t == 's' ? WGPUBufferBindingType_Storage
                      : t == 'r' ? WGPUBufferBindingType_ReadOnlyStorage
                                 : WGPUBufferBindingType_Uniform;
        es.push_back(e);
    }
    WGPUBindGroupLayoutDescriptor d{};
    d.entryCount = es.size();
    d.entries = es.data();
    return wgpuDeviceCreateBindGroupLayout(g.device, &d);
}

inline WGPUComputePipeline makePipelineWithLayout(Gpu& g, const char* label,
        WGPUBindGroupLayout bgl, WGPUShaderModule sm, const char* entry) {
    WGPUPipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl;
    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(g.device, &pld);
    WGPUComputePipelineDescriptor cd{};
    cd.label = sv(label);
    cd.layout = pl;
    cd.compute.module = sm;
    cd.compute.entryPoint = sv(entry);
    WGPUComputePipeline p = wgpuDeviceCreateComputePipeline(g.device, &cd);
    wgpuPipelineLayoutRelease(pl);
    return p;
}

enum class DispatchKind { Items, RawWg, Indirect };

inline void recordPass(Gpu& g, WGPUCommandEncoder enc, WGPUComputePipeline pipe,
                       const std::vector<Bind>& binds, DispatchKind kind,
                       uint32_t a /*items|wgX*/, uint32_t b /*wgSize|wgY*/,
                       WGPUBuffer indirectArgs = nullptr,
                       WGPUBindGroupLayout explicitBGL = nullptr) {
    WGPUBindGroupLayout bgl = explicitBGL ? explicitBGL : wgpuComputePipelineGetBindGroupLayout(pipe, 0);
    WGPUBindGroup bg = makeBindGroup(g, bgl, binds);
    WGPUComputePassDescriptor pd{};
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
    wgpuComputePassEncoderSetPipeline(pass, pipe);
    wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
    if (kind == DispatchKind::Items) {
        uint64_t wg = ((uint64_t)a + b - 1) / b;
        if (wg < 1) wg = 1;
        uint32_t x = (uint32_t)(wg < 65535 ? wg : 65535);
        uint32_t y = (uint32_t)((wg + 65534) / 65535);
        wgpuComputePassEncoderDispatchWorkgroups(pass, x, y, 1);
    } else if (kind == DispatchKind::RawWg) {
        wgpuComputePassEncoderDispatchWorkgroups(pass, a, b, 1);
    } else {
        wgpuComputePassEncoderDispatchWorkgroupsIndirect(pass, indirectArgs, 0);
    }
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    wgpuBindGroupRelease(bg);
    if (!explicitBGL) wgpuBindGroupLayoutRelease(bgl);
}

/** Browser Ctx.dispatch equivalent: host ceil-div, 2D-capped. */
inline void dispatchPass(Gpu& g, WGPUCommandEncoder enc, WGPUComputePipeline pipe,
                         const std::vector<Bind>& binds, uint32_t workItems,
                         uint32_t wgSize = 256, WGPUBindGroupLayout bgl = nullptr) {
    recordPass(g, enc, pipe, binds, DispatchKind::Items, workItems, wgSize, nullptr, bgl);
}
inline void dispatchRaw(Gpu& g, WGPUCommandEncoder enc, WGPUComputePipeline pipe,
                        const std::vector<Bind>& binds, uint32_t wgX, uint32_t wgY = 1,
                        WGPUBindGroupLayout bgl = nullptr) {
    recordPass(g, enc, pipe, binds, DispatchKind::RawWg, wgX, wgY, nullptr, bgl);
}
inline void dispatchIndirect(Gpu& g, WGPUCommandEncoder enc, WGPUComputePipeline pipe,
                             const std::vector<Bind>& binds, WGPUBuffer args,
                             WGPUBindGroupLayout bgl = nullptr) {
    recordPass(g, enc, pipe, binds, DispatchKind::Indirect, 0, 0, args, bgl);
}

inline void copyB2B(WGPUCommandEncoder enc, WGPUBuffer src, uint64_t so, WGPUBuffer dst, uint64_t dofs, uint64_t bytes) {
    wgpuCommandEncoderCopyBufferToBuffer(enc, src, so, dst, dofs, bytes);
}
inline void clearBuf(WGPUCommandEncoder enc, WGPUBuffer b, uint64_t offset, uint64_t bytes) {
    wgpuCommandEncoderClearBuffer(enc, b, offset, bytes);
}
inline void releaseBuf(WGPUBuffer b) { if (b) { wgpuBufferDestroy(b); wgpuBufferRelease(b); } }

/** Measures the executed subgroup width with a probe shader (subgroup_size
 *  builtin). Works on both backends — and closes the wgpu v24 C-API gap
 *  (no host-side subgroup query exists there). CSPA_SUBGROUP_SIZE still
 *  overrides for experiments. Call right after bootGpu(); the caller may
 *  reset the protocol counters afterwards to keep run stats comparable. */
inline void probeSubgroupWidth(Gpu& g) {
    if (getenv("CSPA_SUBGROUP_SIZE")) return; // explicit override wins
    const char* src =
        "enable subgroups;\n"
        "@group(0) @binding(0) var<storage, read_write> probe: array<u32>;\n"
        "@compute @workgroup_size(64)\n"
        "fn main(@builtin(subgroup_size) sg: u32, @builtin(local_invocation_index) li: u32) {\n"
        "  if (li == 0u) { probe[0] = sg; }\n"
        "}\n";
    WGPUComputePipeline p = makePipeline(g, "subgroup probe",
        makeShader(g, "subgroup probe", src), "main");
    WGPUBuffer buf = u32Buf(g, "subgroup probe", 1);
    WGPUCommandEncoder enc = newEncoder(g);
    dispatchRaw(g, enc, p, { {0, buf} }, 1, 1);
    submitAndWait(g, enc);
    uint32_t v = readU32s(g, buf, 1)[0];
    releaseBuf(buf);
    wgpuComputePipelineRelease(p);
    if (v >= 4 && v <= 128) {
        g.subgroupSize = v;
        printf("subgroup size (probed): %u\n", v);
    } else {
        printf("subgroup probe returned %u, keeping assumed %u\n", v, g.subgroupSize);
    }
}
