@group(0) @binding(9) var<storage, read_write> newT_size: atomic<u32>;  // The size of valid flags buffer
@group(0) @binding(12) var<storage, read_write> valid_flags: array<u32>;
@group(0) @binding(17) var<storage, read_write> blockSums: array<u32>;  // The sum of all block_sums elements within each workgroup

var<workgroup> temp: array<u32, 2 * 256>;   // 2 items are processed per thread

// Perform an exclusive prefix sum (Blelloch Scan) on the block_sums array, 
// and extract the "block sum" of each workgroup and write it into blockSums
@compute @workgroup_size(256)
fn reduce_downsweep(@builtin(num_workgroups) num_groups: vec3<u32>,
                    @builtin(local_invocation_index) TID: u32,
                    @builtin(workgroup_id) w_id: vec3<u32>) {
    // 2D-linearized dispatch (65535-per-dimension WebGPU limit).
    let wg_lin = w_id.y * num_groups.x + w_id.x;
    let GID = wg_lin * 256u + TID;
    let element_tid = TID * 2; // Element pair local ID
    let element_gid = GID * 2; // Element pair global ID

    // Load input to shared memory
    let workgroup_size = 256u;
    var block_size = atomicLoad(&newT_size);
    temp[element_tid] = select(0u, valid_flags[element_gid], element_gid < block_size);
    temp[element_tid + 1] = select(0u, valid_flags[element_gid + 1], element_gid + 1 < block_size);

    var offset: u32 = 1;

    // Up-sweep (reduce) phase: Build the sum tree
    let ITEMS_PER_WORKGROUP = 2 * workgroup_size;
    for(var d: u32 = ITEMS_PER_WORKGROUP >> 1; d > 0; d >>= 1) {
        workgroupBarrier();

        if(TID < d) {
            var ai: u32 = offset * (element_tid + 1) - 1;
            var bi: u32 = offset * (element_tid + 2) - 1;
            temp[bi] += temp[ai];
        }
        offset *= 2;
    }

    // Save workgroup sum and clear last element
    let workgroupId = wg_lin;
    if(TID == 0) {
        let last_offsfet = ITEMS_PER_WORKGROUP - 1;
        blockSums[workgroupId] = temp[last_offsfet];
        temp[last_offsfet] = 0; // For exclusive 
    }

    // Down-sweep phase: Traverse the sum tree and build the prefix sum
    for(var d: u32 = 1; d < ITEMS_PER_WORKGROUP; d *= 2) {
        offset >>= 1;
        workgroupBarrier();

        if(TID < d) {
            var ai: u32 = offset * (element_tid + 1) - 1;
            var bi: u32 = offset * (element_tid + 2) - 1;

            let t: u32 = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }
    workgroupBarrier();

    // Copy result from shared memory to global memory
    if(element_gid >= block_size) {
        return;
    }
    valid_flags[element_gid] = temp[element_tid];

    if(element_gid + 1 >= block_size) {
        return;
    }
    valid_flags[element_gid + 1] = temp[element_tid + 1];
}

@compute @workgroup_size(256)
fn add_block_sums(@builtin(local_invocation_index) TID: u32,
                  @builtin(workgroup_id) w_id: vec3<u32>,
                  @builtin(num_workgroups) num_groups: vec3<u32>) {

    // 2D-linearized dispatch (65535-per-dimension WebGPU limit).
    let workgroupId = w_id.y * num_groups.x + w_id.x;
    let GID = workgroupId * 256u + TID;

    // If there is only one block, return directly and retain the global prefix result of the first reduce_downsweep
    if(num_groups.x * num_groups.y <= 1) {
        return;
    }

    let element_id = GID * 2;

    var block_size = atomicLoad(&newT_size);
    if(element_id >= block_size) {
        return;
    }

    let blockSum = blockSums[workgroupId];

    valid_flags[element_id] += blockSum;

    if(element_id + 1 >= block_size) {
        return;
    }

    valid_flags[element_id + 1] += blockSum;
}