/*
 *   hash_table.wgsl
 *
 *   This file implements WGSL for building and managing a hash table
 *   for entity key-value pair. It includes functions for computing hash positions,
 *   handling collisions with linear probing, and safely inserting elements using atomic operations.
 */

struct Entity {
    key: atomic<u32>,
    value: u32
};

const EMPTY_KEY: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read_write> newGraph: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> newGraphSize: atomic<u32>;
@group(0) @binding(2) var<storage, read_write> r: array<Entity>;
@group(0) @binding(3) var<storage, read> r_size: u32;

fn get_position(key: u32, r_size: u32) -> u32 {
    var mixed: u32 = key;
    mixed = mixed ^ (mixed >> 16);
    mixed = mixed * 0x85ebca6b;
    mixed = mixed ^ (mixed >> 13);
    mixed = mixed * 0xc2b2ae35;
    mixed = mixed ^ (mixed >> 16);
    return mixed & (r_size - 1u);
}

@compute @workgroup_size(256)
fn build_hash_table(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(num_workgroups) n_wgs: vec3<u32>) {
    let index = global_id.x;
    let newGraph_size = atomicLoad(&newGraphSize);
    if(index >= newGraph_size) {
        return;
    }

    let wg_size: u32 = 256u;
    let stride = n_wgs.x * wg_size;

    for(var i = index; i < newGraph_size; i = i + stride) {
        let key = newGraph[i].x;
        let value = newGraph[i].y;

        var position = get_position(key, r_size);

        loop {
            let result = atomicCompareExchangeWeak(&r[position].key, EMPTY_KEY, key);
            if(result.exchanged) {
                // We won the slot — safe to write value. CAS actually swapped.
                r[position].value = value;
                break;
            }
            // exchanged=false means either (a) another thread won this slot
            // (old_value != EMPTY_KEY → advance probe) or (b) spurious weak-CAS
            // failure even though old_value was EMPTY_KEY (→ retry same slot).
            // The previous code checked `old_value == EMPTY_KEY` and treated
            // that as success — which wrongly broke out on spurious failure,
            // leaving the slot empty with value pre-written. Lookups would then
            // terminate early at that slot and miss all subsequent entries for
            // this key. For dense graphs (e.g. data_88234's hub vertex with
            // out-degree 1043 clustering at one hash position) the spurious
            // rate is high enough to silently drop many R entries, which made
            // the fixpoint terminate after ~4 iterations instead of 17.
            if(result.old_value != EMPTY_KEY) {
                position = (position + 1) & (r_size - 1);
            }
        }
    }
}