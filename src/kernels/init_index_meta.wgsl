// V1 (indirect-dispatch variant) of init_index.wgsl: map_size comes from the
// GPU-resident idx_meta buffer written by index_meta.wgsl instead of a host
// uniform, so the pass chain (dedup -> idx_meta -> init -> build) records into a
// single command encoder with no intermediate readback.

const EMPTY: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read_write> map_key: array<u32>;
@group(0) @binding(1) var<storage, read_write> map_val: array<u32>;
@group(0) @binding(2) var<storage, read>       idx_meta:    array<u32>; // [count, map_size]

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_index) local_idx: u32) {
    let i = (wg_id.y * num_wg.x + wg_id.x) * 256u + local_idx;
    let map_size = idx_meta[1];
    if (i >= map_size) {
        return;
    }
    map_key[i] = EMPTY;
    map_val[i] = EMPTY;
}
