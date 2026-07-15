// V2 × kernel-variant composition (?join=bs on the v2 engine): pool-guarded
// materialisation (join_result_cap.wgsl) with the hash probe replaced by a
// lower_bound on the lex-sorted inner (join_result_bs.wgsl) — no index maps
// anywhere. chunk = (slice_start, out_cap, outer_end); writes beyond out_cap
// are dropped (overflow already flagged by total_from_scan).
// Projection specialised via __PROJECT__.

@group(0) @binding(0) var<storage, read> outer_tuples: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> inner_tuples: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> counts: array<u32>;
@group(0) @binding(3) var<storage, read> offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_tuples: array<vec2<u32>>;
// (outer_count, inner_count)
@group(0) @binding(5) var<uniform> params: vec2<u32>;
// (slice_start, out_cap, outer_end)
@group(0) @binding(6) var<uniform> chunk: vec3<u32>;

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
    let out_cap = chunk.y;
    if (i >= outer_count || i >= chunk.z) {
        return;
    }
    let limit = counts[i];
    if (limit == 0u) {
        return;
    }
    let outer_t = outer_tuples[i];
    let key = outer_t.x;

    var lo = 0u;
    var hi = inner_count;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = (lo + hi) >> 1u;
        if (inner_tuples[mid].x < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }

    var p = lo;
    var n: u32 = 0u;
    let base = offsets[i];
    loop {
        if (p >= inner_count) {
            break;
        }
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
    }
}
