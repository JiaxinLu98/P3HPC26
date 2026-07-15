// V2 (batched-readback variant) of join_result.wgsl: materialises into a
// PREALLOCATED result pool instead of an exact-sized cudaMalloc-equivalent.
// chunk = (slice_start, out_cap, outer_end). Writes beyond out_cap are
// dropped (the total_from_scan kernel has already flagged the overflow; the
// run aborts at the iteration sync point) — the guard keeps the recorded
// command stream memory-safe without a host readback.
// Projection specialisation via __PROJECT__ as in join_result.wgsl.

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
// (slice_start, out_cap, outer_end)
@group(0) @binding(8) var<uniform> chunk: vec3<u32>;

fn prefix_hash(key: u32) -> u32 {
    var hash: u32 = 2166136261u;
    let prime: u32 = 16777619u;
    var chunk_v: u32 = key;
    hash ^= (chunk_v & 255u); hash *= prime;
    for (var j: u32 = 0u; j < 3u; j++) {
        chunk_v = chunk_v >> 8u;
        hash ^= (chunk_v & 255u); hash *= prime;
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
    let i = (wg_id.y * num_wg.x + wg_id.x) * 256u + local_idx + chunk.x;
    let outer_count = params.x;
    let inner_count = params.y;
    let map_size = params.z;
    let out_cap = chunk.y;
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
    let base = offsets[i];
    let limit = counts[i];
    loop {
        let inner_t = inner_tuples[p];
        if (inner_t.x != key) {
            break;
        }
        let w = base + n;
        if (w >= out_cap) {
            break; // pool overflow — already flagged by total_from_scan
        }
        out_tuples[w] = project(inner_t, outer_t);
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
