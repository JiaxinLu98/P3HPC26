// Tier-4: compute sort / split / pack indirect-dispatch args from a GPU-resident count.
// Also stamps the sort uniform buffer (num_keys + padded_size).
// Constants must match radix_sort/sort.ts:
//   SCATTER_BLOCK_KVS = HISTOGRAM_WG_SIZE * RS_SCATTER_BLOCK_ROWS = 256 * 15 = 3840
//   HISTO_BLOCK_KVS   = HISTOGRAM_WG_SIZE * RS_HISTOGRAM_BLOCK_ROWS = 256 * 15 = 3840
//
// split_args is 2D (wgX, wgY) because @workgroup_size(16,16) = 256 threads/WG
// means 1D caps at 256 * 65535 = 16.7M elements — and data_88234 iter 3 hits a
// joinResultSize of ~17M, just over the threshold. All split/pack/dedup/probe/
// insertHash consumer kernels flatten via `group_flat = wg.y * n_wgs.x + wg.x`,
// so arbitrary (wgX, wgY) is safe.
// scatter/histo remain 1D because their kernels (in radix_sort.wgsl) use wg.x
// directly as the block index; we never approach the 65535 cap there (count
// would need to exceed 3840*65535 ≈ 251M, far beyond our datasets).

const SCATTER_BLOCK_KVS: u32 = 3840u;
const HISTO_BLOCK_KVS:   u32 = 3840u;
const MAX_DIM:           u32 = 65535u;

@group(0) @binding(0) var<storage, read>       count_src:    array<u32>;
@group(0) @binding(1) var<storage, read_write> split_args:   array<u32, 3>;
@group(0) @binding(2) var<storage, read_write> histo_args:   array<u32, 3>;
@group(0) @binding(3) var<storage, read_write> scatter_args: array<u32, 3>;
@group(0) @binding(4) var<storage, read_write> sort_uniform: array<u32>;

@compute @workgroup_size(1)
fn write_sort_args() {
    let count = count_src[0];
    // Dispatching 0 workgroups is legal but some drivers complain; guard at 1.
    let nonzero = max(count, 1u);

    // split_pairs / pack_pairs / dedup / probe / insertHash all use @workgroup_size(16,16) = 256 threads.
    let total_split_wg = (nonzero + 255u) / 256u;
    let split_wgX = min(total_split_wg, MAX_DIM);
    let split_wgY = (total_split_wg + split_wgX - 1u) / split_wgX;
    split_args[0] = split_wgX;
    split_args[1] = split_wgY;
    split_args[2] = 1u;

    // scatter: scatterBlocksRu = ceil(count / SCATTER_BLOCK_KVS)
    let scatter_blocks = (nonzero + SCATTER_BLOCK_KVS - 1u) / SCATTER_BLOCK_KVS;
    scatter_args[0] = scatter_blocks;
    scatter_args[1] = 1u;
    scatter_args[2] = 1u;

    // histogram: same as scatter_blocks because SCATTER_BLOCK_KVS == HISTO_BLOCK_KVS.
    histo_args[0] = scatter_blocks;
    histo_args[1] = 1u;
    histo_args[2] = 1u;

    // Stamp sort uniform: [num_keys, padded_size, even_pass (unchanged), odd_pass (unchanged)].
    sort_uniform[0] = count;
    sort_uniform[1] = scatter_blocks * HISTO_BLOCK_KVS;
    // sort_uniform[2] and [3] are even_pass / odd_pass; leave them as whatever initial state
    // createSortBuffers wrote (0, 0).
}
