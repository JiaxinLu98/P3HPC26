@group(0) @binding(0) var<storage, read_write> delta: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> delta_size: atomic<u32>;
@group(0) @binding(2) var<storage, read_write> newT: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> newT_size: atomic<u32>;
@group(0) @binding(4) var<storage, read_write> valid_flags: array<u32>;

// Mark valid elements in newT.
@compute @workgroup_size(16, 16)
fn mark_valid_elements(@builtin(global_invocation_id) global_id: vec3<u32>, 
                       @builtin(num_workgroups) n_wgs: vec3<u32>,
                       @builtin(local_invocation_id) local_id: vec3<u32>,
                       @builtin(workgroup_id) wg: vec3<u32>) {

    // The local displacement of each thread in a workgroup
    let wg_size_x = 16u;
    let wg_size_y = 16u;
    let local_flat = local_id.y * wg_size_x + local_id.x;

    // Flatten the two-dimensional (group_id.x, group_id.y) into a flat group index
    let group_flat = wg.y * n_wgs.x + wg.x;
    let threads_per_group = wg_size_x * wg_size_y;

    // Calculate the starting index of the current thread globally
    let start = group_flat * threads_per_group + local_flat;

    // Calculate the total stride of the entire grid
    let strideGrid = n_wgs.x * n_wgs.y * threads_per_group;

    let totalSize = atomicLoad(&newT_size);
    // Initialize valid_flags array to 0
    for(var i = start; i < totalSize; i = i + strideGrid) {
        valid_flags[i] = 0u;
    }
    workgroupBarrier();
    
    for(var i = start; i < totalSize; i = i + strideGrid) {
        let newTIndex = i;
        let newTTuple = newT[newTIndex];

        // Deduplicate within newT using adjacent comparison
        // Because newT is sorted, if the current element equals the previous element, it is a duplicate
        var duplicate = false;
        if(i > 0u) {
            let prevTuple = newT[i - 1u];
            if(newTTuple.x == prevTuple.x && newTTuple.y == prevTuple.y){
                duplicate = true;
            }
        }

        // 1 indicates valid, 0 indicates duplicate.
        if(!duplicate) {
            valid_flags[newTIndex] = 1u;
        }
    }   
}

// Write the valid elements in sequence using prefix sums
@compute @workgroup_size(16, 16)
fn write_valid_elements(@builtin(global_invocation_id) global_id: vec3<u32>, 
                        @builtin(num_workgroups) n_wgs: vec3<u32>,
                        @builtin(local_invocation_id) local_id: vec3<u32>,
                        @builtin(workgroup_id) wg: vec3<u32>) {
    
    // The local displacement of each thread in a workgroup
    let wg_size_x = 16u;
    let wg_size_y = 16u;
    let local_flat = local_id.y * wg_size_x + local_id.x;

    // Flatten the two-dimensional (group_id.x, group_id.y) into a flat group index
    let group_flat = wg.y * n_wgs.x + wg.x;
    let threads_per_group = wg_size_x * wg_size_y;

    // Calculate the starting index of the current thread globally
    let start = group_flat * threads_per_group + local_flat;

    // Calculate the total stride of the entire grid
    let strideGrid = n_wgs.x * n_wgs.y * threads_per_group;

    let totalSize = atomicLoad(&newT_size);
    if(start >= totalSize) {
        return;
    }

    for(var i = start; i < totalSize; i = i + strideGrid) {
        if(valid_flags[i] == 1u) {
            let write_index = atomicAdd(&delta_size, 1u);
            delta[write_index] = newT[i];
        }
    }
}