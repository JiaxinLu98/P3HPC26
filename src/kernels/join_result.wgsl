// Faithful port of gdlog get_join_result (relation.cu:290).
// Phase 2 of the two-phase hash join: re-probe, and write projected output
// tuples at the exclusive-scan offsets computed from phase 1.
//
// gdlog passes the projection as a __device__ function pointer
// (tuple_generator_hook). WGSL has no function pointers, so the projection is
// specialised at pipeline-creation time: the TS side replaces the
// __PROJECT__ marker below with one of the CSPA generator bodies
// (join_10_11 / join_01_11, cspa.cu:84-96). This mirrors the SYCL-migration
// "functor specialisation" approach and is a documented migration deviation.

const EMPTY: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read> outer_tuples: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> inner_tuples: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> map_key: array<u32>;
@group(0) @binding(3) var<storage, read> map_val: array<u32>;
@group(0) @binding(4) var<storage, read> counts: array<u32>;
@group(0) @binding(5) var<storage, read> offsets: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_tuples: array<vec2<u32>>;
// (outer_count, inner_count, map_size)
@group(0) @binding(7) var<uniform> params: vec3<u32>;
// (outer_start, base_offset, outer_end) — chunked materialisation: WebGPU's
// 2 GB buffer ceiling forces splitting large join outputs into chunks over
// outer-tuple ranges, where CUDA gdlog cudaMallocs the full result (6 GB
// observed on httpd). Documented migration deviation. outer_end guards the
// workgroup-granularity overshoot of the final slice (offsets beyond the
// chunk are relative to a different base).
@group(0) @binding(8) var<uniform> chunk: vec3<u32>;

fn prefix_hash(key: u32) -> u32 {
    var hash: u32 = 2166136261u;
    let prime: u32 = 16777619u;
    var chunk: u32 = key;
    hash ^= (chunk & 255u); hash *= prime;
    for (var j: u32 = 0u; j < 3u; j++) {
        chunk = chunk >> 8u;
        hash ^= (chunk & 255u); hash *= prime;
    }
    return hash;
}

fn project(inner_t: vec2<u32>, outer_t: vec2<u32>) -> vec2<u32> {
    return __PROJECT__;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_index) local_idx: u32) {
    // 2D-linearized dispatch: WebGPU caps each dimension at 65535 workgroups
    // (CUDA grids reach 2^31-1) -- documented migration deviation.
    let i = (wg_id.y * num_wg.x + wg_id.x) * 256u + local_idx + chunk.x;
    let outer_count = params.x;
    let inner_count = params.y;
    let map_size = params.z;
    if (i >= outer_count || i >= chunk.z) {
        return;
    }
    if (counts[i] == 0u) {
        return;
    }
    let outer_t = outer_tuples[i];
    let key = outer_t.x;

    var pos = prefix_hash(key) % map_size;
    var found = false;
    loop {
        let k = map_key[pos];
        if (k == key) {
            found = true;
            break;
        }
        if (k == EMPTY) {
            break;
        }
        pos = (pos + 1u) % map_size;
    }
    if (!found) {
        return;
    }

    var p = map_val[pos];
    var n: u32 = 0u;
    let base = offsets[i] - chunk.y;
    let limit = counts[i];
    loop {
        let inner_t = inner_tuples[p];
        if (inner_t.x != key) {
            break;
        }
        out_tuples[base + n] = project(inner_t, outer_t);
        n += 1u;
        if (n >= limit) {
            break;
        }
        p += 1u;
        if (p >= inner_count) {
            break;
        }
    }
}
