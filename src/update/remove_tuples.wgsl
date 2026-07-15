/*
 *   remove_tuples.wgsl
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

@group(0) @binding(0) var<storage, read_write> delta: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> delta_size: atomic<u32>;
@group(0) @binding(2) var<storage, read_write> full: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> full_size: atomic<u32>;
@group(0) @binding(4) var<storage, read_write> hash_table_full: array<Entity>;
@group(0) @binding(5) var<storage, read_write> hash_table_full_size: u32;
@group(0) @binding(6) var<storage, read_write> new_delta: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> new_delta_size: atomic<u32>;

fn get_position(key: u32, hash_table_full_size: u32) -> u32 {
    var mixed: u32 = key;
    mixed = mixed ^ (mixed >> 16);
    mixed = mixed * 0x85ebca6b;
    mixed = mixed ^ (mixed >> 13);
    mixed = mixed * 0xc2b2ae35;
    mixed = mixed ^ (mixed >> 16);
    return mixed & (hash_table_full_size - 1u);
}

@compute @workgroup_size(16, 16)
fn build_hash_table(@builtin(global_invocation_id) global_id: vec3<u32>, 
                    @builtin(num_workgroups) n_wgs: vec3<u32>,
                    @builtin(local_invocation_id) local_id: vec3<u32>,
                    @builtin(workgroup_id) wg: vec3<u32>) {

    let wg_size_x = 16u;
    let wg_size_y = 16u;
    let local_flat = local_id.y * wg_size_x + local_id.x;

    let group_flat = wg.y * n_wgs.x + wg.x;
    let threads_per_group = wg_size_x * wg_size_y;

    let start = group_flat * threads_per_group + local_flat;

    let strideGrid = n_wgs.x * n_wgs.y * threads_per_group;

    let fullSize = atomicLoad(&full_size);
    if(start >= fullSize) {
        return;
    }

    for(var i = start; i < fullSize; i = i + strideGrid) {
        let key = full[i].x;
        let value = full[i].y;

        var position = get_position(key, hash_table_full_size);

        loop {
            let existing_key = atomicCompareExchangeWeak(&hash_table_full[position].key, EMPTY_KEY, key);
            if(existing_key.old_value == EMPTY_KEY) {
                hash_table_full[position].value = value;
                break;
            }
            position = (position + 1) & (hash_table_full_size - 1);
        }
    }
}

@compute @workgroup_size(16, 16)
fn remove_tuples(@builtin(global_invocation_id) global_id: vec3<u32>, 
                 @builtin(num_workgroups) n_wgs: vec3<u32>,
                 @builtin(local_invocation_id) local_id: vec3<u32>,
                 @builtin(workgroup_id) wg: vec3<u32>) {

    let wg_size_x = 16u;
    let wg_size_y = 16u;
    let local_flat = local_id.y * wg_size_x + local_id.x;

    let group_flat = wg.y * n_wgs.x + wg.x;
    let threads_per_group = wg_size_x * wg_size_y;

    let start = group_flat * threads_per_group + local_flat;

    let strideGrid = n_wgs.x * n_wgs.y * threads_per_group;

    let deltaSize = atomicLoad(&delta_size);
    if(start >= deltaSize) {
        return;
    }

    for(var i = start; i < deltaSize; i = i + strideGrid) {
        let key = delta[i].x;
        let value = delta[i].y;
        var position = get_position(key, hash_table_full_size);

        var found = false;
        loop {
            let existing_key = atomicLoad(&hash_table_full[position].key);

            if(existing_key == EMPTY_KEY) {
                break;
            }

            if(existing_key == key && hash_table_full[position].value == value) {
                found = true;
                break;
            }

            position = (position + 1u) & (hash_table_full_size - 1u);
        }

        if(!found) {
            let write_index = atomicAdd(&new_delta_size, 1u);
            new_delta[write_index] = vec2<u32>(key, value);
        }
    }
}