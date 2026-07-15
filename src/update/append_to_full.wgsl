// Tier-6 GPU append kernel.
//
// Appends `src[0..src_size]` to `dst` starting at offset `dst_base`, then
// atomically updates `dst_size += src_size`. This replaces the former
// CPU-driven copyBufferToBuffer + CPU fullSize bookkeeping so that multiple
// fixpoint iterations can be batched into one submit without CPU-side
// readbacks between them.
//
// Bindings:
//   0: src         — bufferNewDelta (read)
//   1: src_size    — bufferNewDeltaSize (read)
//   2: dst         — bufferFull (read_write)
//   3: dst_size    — bufferFullSize (atomic read_write)
//   4: dst_base    — captured pre-append value of dst_size (read). Captured
//                    by encoder.copyBufferToBuffer(bufferFullSize → dst_base)
//                    just before this dispatch.
//
// Dispatch args: computed by write_args_simple on src_size → ceil(n/256)
// workgroups laid out 2D to avoid the 65535 per-dim cap.

struct SizeWrap { s: atomic<u32> };

@group(0) @binding(0) var<storage, read>       src:      array<vec2<u32>>;
@group(0) @binding(1) var<storage, read>       src_size: u32;
@group(0) @binding(2) var<storage, read_write> dst:      array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> dst_size: SizeWrap;
@group(0) @binding(4) var<storage, read>       dst_base: u32;

@compute @workgroup_size(16, 16)
fn append(
    @builtin(num_workgroups)       n_wgs:    vec3<u32>,
    @builtin(workgroup_id)         wg:       vec3<u32>,
    @builtin(local_invocation_id)  local_id: vec3<u32>,
) {
    let wg_size_x: u32 = 16u;
    let wg_size_y: u32 = 16u;
    let local_flat = local_id.y * wg_size_x + local_id.x;
    let group_flat = wg.y * n_wgs.x + wg.x;
    let threads_per_group = wg_size_x * wg_size_y;
    let start = group_flat * threads_per_group + local_flat;
    let strideGrid = n_wgs.x * n_wgs.y * threads_per_group;

    let n    = src_size;
    let base = dst_base;

    // Copy src → dst[base + i]. If src_size == 0, no iterations run.
    for (var i = start; i < n; i = i + strideGrid) {
        dst[base + i] = src[i];
    }

    // One thread updates the running total dst_size. atomicAdd(_, 0) is a no-op
    // when src_size == 0, so this is safe even on the terminating iteration.
    if (start == 0u) {
        atomicAdd(&dst_size.s, n);
    }
}
