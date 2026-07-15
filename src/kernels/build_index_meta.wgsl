// V1 (indirect-dispatch variant) of build_index.wgsl: (tuple_count, map_size)
// come from the GPU-resident idx_meta buffer written by index_meta.wgsl instead
// of a host uniform. Insertion semantics identical to build_index.wgsl
// (run-start-only insert into the open-addressing map).

const EMPTY: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read> tuples: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> map_key: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> map_val: array<u32>;
@group(0) @binding(3) var<storage, read> idx_meta: array<u32>; // [count, map_size]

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
    let i = (wg_id.y * num_wg.x + wg_id.x) * 256u + local_idx;
    let tuple_count = idx_meta[0];
    let map_size = idx_meta[1];
    if (i >= tuple_count) {
        return;
    }
    let key = tuples[i].x;
    if (i > 0u && tuples[i - 1u].x == key) {
        return;
    }
    var pos = prefix_hash(key) % map_size;
    loop {
        let r = atomicCompareExchangeWeak(&map_key[pos], EMPTY, key);
        if (r.exchanged) {
            map_val[pos] = i;
            return;
        }
        if (r.old_value == EMPTY) {
            continue;
        }
        if (r.old_value == key) {
            return;
        }
        pos = (pos + 1u) % map_size;
    }
}
