// Kernel-variant (?join=bs) of join_count.wgsl: binary-search join, phase 1.
//
// The inner relation is lex-sorted by invariant, so all tuples sharing a
// join key form one contiguous run. Instead of probing the open-addressing
// index (gdlog's design), each thread lower-bounds the key in the sorted
// array (<= ceil(log2 n) steps) and walks the run — no index map at all.
// This removes the per-iteration index (re)build stages and the map memory,
// and is skew-resistant: hub keys cost O(log n + d) with a contiguous walk
// instead of a collision-cluster probe chain.

@group(0) @binding(0) var<storage, read> outer_tuples: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> inner_tuples: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> counts: array<u32>;
// (outer_count, inner_count)
@group(0) @binding(3) var<uniform> params: vec2<u32>;
// Slice start (TDR slicing, as in join_count.wgsl).
@group(0) @binding(4) var<uniform> slice_start: u32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_index) local_idx: u32) {
    let i = (wg_id.y * num_wg.x + wg_id.x) * 256u + local_idx + slice_start;
    let outer_count = params.x;
    let inner_count = params.y;
    if (i >= outer_count) {
        return;
    }
    let key = outer_tuples[i].x;
    counts[i] = 0u;

    // lower_bound: first index whose first column is >= key.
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
    var cnt: u32 = 0u;
    loop {
        if (p >= inner_count) {
            break;
        }
        if (inner_tuples[p].x != key) {
            break;
        }
        cnt += 1u;
        p += 1u;
    }
    counts[i] = cnt;
}
