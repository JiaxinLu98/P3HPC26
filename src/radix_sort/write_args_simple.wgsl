// Tier-4: simple helper that reads a u32 count from a source buffer and writes
// (wgX, wgY, 1) into a caller-supplied args buffer, covering ceil(count/256)
// total workgroups. Used to prepare indirect-dispatch args for
// dedup/probe/insertHash passes when the count is only known on GPU.
//
// Splits into 2D grid because a single dispatchWorkgroups call is capped at
// maxComputeWorkgroupsPerDimension = 65535 per dim. At 256 threads/WG, 1D
// caps at ~16.7M elements — and data_88234 iter 3 hits a joinResultSize of
// ~17M, just over the threshold. All consumer kernels (split_pairs, pack_pairs,
// mark_valid/write_valid, remove_tuples, insert_hash) already flatten via
// `group_flat = wg.y * n_wgs.x + wg.x`, so arbitrary (wgX, wgY) is safe.

const MAX_DIM: u32 = 65535u;

@group(0) @binding(0) var<storage, read>       count_src: array<u32>;
@group(0) @binding(1) var<storage, read_write> args_dst:  array<u32, 3>;

@compute @workgroup_size(1)
fn write_args_simple() {
    let count = count_src[0];
    let nonzero = max(count, 1u);
    let total_wg = (nonzero + 255u) / 256u;
    let wgX = min(total_wg, MAX_DIM);
    let wgY = (total_wg + wgX - 1u) / wgX;
    args_dst[0] = wgX;
    args_dst[1] = wgY;
    args_dst[2] = 1u;
}
