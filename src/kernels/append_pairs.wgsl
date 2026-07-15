// V2 (batched-readback variant): GPU-side append for tmp-relation newts
// (gdlog's raw concat, join.cu tmp branch) when neither the source count
// nor the destination base is host-known.
//   dst[dst_count + i] = src[i]   for i < src_count, dst_count + i < dst_cap
// Dispatched indirectly over src_count. bump_count.wgsl advances dst_count
// afterwards (separate pass — the copy must complete first).

@group(0) @binding(0) var<storage, read>       src:       array<vec2<u32>>;
@group(0) @binding(1) var<storage, read>       src_count: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst:       array<vec2<u32>>;
@group(0) @binding(3) var<storage, read>       dst_count: array<u32>;
@group(0) @binding(4) var<uniform>             dst_cap:   u32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_index) local_idx: u32) {
    let i = (wg_id.y * num_wg.x + wg_id.x) * 256u + local_idx;
    if (i >= src_count[0]) {
        return;
    }
    let w = dst_count[0] + i;
    if (w >= dst_cap) {
        return; // overflow — flagged by bump_count
    }
    dst[w] = src[i];
}
