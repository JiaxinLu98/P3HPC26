// Insert a batch of (key, value) pairs into an existing open-addressing hash table.
// Used for incremental maintenance of the `full` hash table in Phase 5:
// instead of rebuilding the entire hash table from `bufferFull` every iteration,
// we start from the table that already represents `full` and insert only the
// newly-added tuples (bufferNewDelta) after each `remove`.

struct Entity {
    key: atomic<u32>,
    value: u32,
};

const EMPTY_KEY: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read>       source:          array<vec2<u32>>;
@group(0) @binding(1) var<storage, read>       source_size:     u32;
@group(0) @binding(2) var<storage, read_write> hash_table:      array<Entity>;
@group(0) @binding(3) var<storage, read>       hash_table_size: u32;

fn get_position(key: u32, table_size: u32) -> u32 {
    var mixed: u32 = key;
    mixed = mixed ^ (mixed >> 16);
    mixed = mixed * 0x85ebca6b;
    mixed = mixed ^ (mixed >> 13);
    mixed = mixed * 0xc2b2ae35;
    mixed = mixed ^ (mixed >> 16);
    return mixed & (table_size - 1u);
}

@compute @workgroup_size(16, 16)
fn insert_hash(@builtin(global_invocation_id) global_id: vec3<u32>,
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

    if (start >= source_size) {
        return;
    }

    for (var i = start; i < source_size; i = i + strideGrid) {
        let key = source[i].x;
        let value = source[i].y;

        var position = get_position(key, hash_table_size);
        loop {
            let result = atomicCompareExchangeWeak(&hash_table[position].key, EMPTY_KEY, key);
            if (result.exchanged) {
                // We won the slot — safe to write value. CAS actually swapped.
                hash_table[position].value = value;
                break;
            }
            // exchanged=false may mean spurious weak-CAS failure (old_value
            // still EMPTY_KEY). Only advance probe if the slot is genuinely
            // occupied by a different key; otherwise retry the same slot.
            // See hash_table.wgsl for the detailed rationale — the old check
            // (`old_value == EMPTY_KEY`) could silently drop insertions under
            // heavy contention on the same hash cluster.
            if (result.old_value != EMPTY_KEY) {
                position = (position + 1u) & (hash_table_size - 1u);
            }
        }
    }
}
