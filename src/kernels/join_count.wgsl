// Faithful port of gdlog get_join_result_size (relation.cu:221).
// Phase 1 of the two-phase hash join: for every outer tuple, probe the inner
// relation's index map, walk the contiguous run of matching inner tuples in
// the lex-sorted array, and record the match count.
//
// CSPA uses no tuple_predicate (tp_pred == nullptr in cspa.cu), so the
// predicate branch of the CUDA kernel is omitted.
// Probe compares the raw u32 key stored in the slot (see build_index.wgsl
// deviation note); probe start & linear stride match gdlog exactly.

const EMPTY: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read> outer_tuples: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> inner_tuples: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> map_key: array<u32>;
@group(0) @binding(3) var<storage, read> map_val: array<u32>;
@group(0) @binding(4) var<storage, read_write> counts: array<u32>;
// (outer_count, inner_count, map_size)
@group(0) @binding(5) var<uniform> params: vec3<u32>;
// Slice start: work is submitted in bounded slices so a single GPU packet
// stays under the Windows TDR watchdog (~2s on display GPUs) — a WebGPU
// constraint CUDA compute GPUs do not have. Documented migration deviation.
@group(0) @binding(6) var<uniform> slice_start: u32;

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

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_index) local_idx: u32) {
    // 2D-linearized dispatch: WebGPU caps each dimension at 65535 workgroups
    // (CUDA grids reach 2^31-1) -- documented migration deviation.
    let i = (wg_id.y * num_wg.x + wg_id.x) * 256u + local_idx + slice_start;
    let outer_count = params.x;
    let inner_count = params.y;
    let map_size = params.z;
    if (i >= outer_count) {
        return;
    }
    let key = outer_tuples[i].x;
    counts[i] = 0u;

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

    // Walk the contiguous run of inner tuples with this key.
    var p = map_val[pos];
    var cnt: u32 = 0u;
    loop {
        if (inner_tuples[p].x != key) {
            break;
        }
        cnt += 1u;
        p += 1u;
        if (p >= inner_count) {
            break;
        }
    }
    counts[i] = cnt;
}
