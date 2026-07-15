// Faithful port of gdlog calculate_index_hash (relation.cu:12).
//
// gdlog semantics: for the lex-sorted tuple array, the index map ends up
// mapping each distinct join-key (first column) to the SMALLEST tuple index
// with that key, i.e. the start of the key's contiguous run. gdlog achieves
// this by inserting every tuple and CAS-min-swapping the value slot.
//
// Migration deviations (documented for the paper):
//  1. Only run-start tuples insert (tuples[i].x != tuples[i-1].x). Since the
//     array is lex-sorted this produces the identical final map without the
//     value min-swap loop, and avoids a cross-workgroup spin that WGSL's
//     forward-progress rules cannot guarantee.
//  2. The slot key stores the raw u32 column value (injective) instead of
//     gdlog's FNV-1a hash + tuple re-comparison. The probe START position
//     still uses the same FNV-1a hash as gdlog, so probe distribution and
//     clustering behaviour are preserved. Requires column value != 0xffffffff
//     (asserted at data load).
//
// Tuple layout: packed vec2<u32>, matching gdlog's flat raw_data.

const EMPTY: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read> tuples: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> map_key: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> map_val: array<u32>;
@group(0) @binding(3) var<uniform> params: vec2<u32>; // (tuple_count, map_size)

// FNV-1a over one u32 column, byte by byte — exact port of gdlog prefix_hash
// (tuple.cuh:74) with prefix_len = 1.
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
    let i = (wg_id.y * num_wg.x + wg_id.x) * 256u + local_idx;
    let tuple_count = params.x;
    let map_size = params.y;
    if (i >= tuple_count) {
        return;
    }
    let key = tuples[i].x;
    // Only the first tuple of each key-run inserts.
    if (i > 0u && tuples[i - 1u].x == key) {
        return;
    }
    var pos = prefix_hash(key) % map_size;
    loop {
        let r = atomicCompareExchangeWeak(&map_key[pos], EMPTY, key);
        if (r.exchanged) {
            // We claimed this slot; we are the only inserter for `key`.
            map_val[pos] = i;
            return;
        }
        if (r.old_value == EMPTY) {
            // Spurious weak-CAS failure: retry the same slot.
            continue;
        }
        if (r.old_value == key) {
            // Cannot happen (one inserter per key) but keep gdlog's guard.
            return;
        }
        // Slot owned by a different key: linear probe (gdlog relation.cu:77).
        pos = (pos + 1u) % map_size;
    }
}
