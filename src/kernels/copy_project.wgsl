// Faithful port of gdlog get_copy_result (relation.cu:390).
// Applies a tuple_copy_hook projection to every source tuple.
// The __PROJECT__ marker is specialised per hook (cp_2_1__1 / cp_2_1__2 /
// cp_2_1__1_2 / cp_2_1__2_1, cspa.cu:62-82) at pipeline-creation time —
// see join_result.wgsl for the rationale (WGSL has no function pointers).

@group(0) @binding(0) var<storage, read> src_tuples: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> dst_tuples: array<vec2<u32>>;
@group(0) @binding(2) var<uniform> count: u32;

fn project(t: vec2<u32>) -> vec2<u32> {
    return __PROJECT__;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_index) local_idx: u32) {
    // 2D-linearized dispatch: WebGPU caps each dimension at 65535 workgroups
    // (CUDA grids reach 2^31-1) -- documented migration deviation.
    let i = (wg_id.y * num_wg.x + wg_id.x) * 256u + local_idx;
    if (i >= count) {
        return;
    }
    dst_tuples[i] = project(src_tuples[i]);
}
