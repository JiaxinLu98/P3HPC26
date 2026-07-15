// Faithful port of gdlog init_index_map (relation.cu:124).
// Fills the open-addressing index map with EMPTY_HASH_ENTRY sentinels.
// gdlog uses a single MEntity{key,value} array; WGSL atomics force two
// parallel u32 arrays (documented migration deviation, semantics identical).

const EMPTY: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read_write> map_key: array<u32>;
@group(0) @binding(1) var<storage, read_write> map_val: array<u32>;
@group(0) @binding(2) var<uniform> map_size: u32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_index) local_idx: u32) {
    // 2D-linearized dispatch: WebGPU caps each dimension at 65535 workgroups
    // (CUDA grids reach 2^31-1) -- documented migration deviation.
    let i = (wg_id.y * num_wg.x + wg_id.x) * 256u + local_idx;
    if (i >= map_size) {
        return;
    }
    map_key[i] = EMPTY;
    map_val[i] = EMPTY;
}
