// Tiny indirect-dispatch arg writer for `update_delta_ordered.wgsl`.
// Reads count from `count_src[0]`, writes (wgX, wgY, 1) covering
// ceil(count / NV=3072) workgroups. 2D grid because a single dispatch axis
// caps at MAX_DIM=65535 — at NV=3072, 1D would saturate at 200M elements
// which is plenty in theory, but the 2D split keeps us symmetric with
// every other indirect-args helper in the project.
//
// Single-thread, single-workgroup compute — ~1 µs per call.

const NV:      u32 = 3072u;
const MAX_DIM: u32 = 65535u;

@group(0) @binding(0) var<storage, read>       count_src: array<u32>;
@group(0) @binding(1) var<storage, read_write> args:      array<u32, 3>;

@compute @workgroup_size(1)
fn write_dedup_ordered_args() {
    let count = count_src[0];
    // Always dispatch ≥ 1 WG (the kernel's empty-block fast-path posts a
    // STATUS_INCLUSIVE state so any followers that exist would unblock).
    let nonzero = max(count, 1u);
    let wgs = (nonzero + NV - 1u) / NV;
    let wgX = min(wgs, MAX_DIM);
    let wgY = (wgs + wgX - 1u) / wgX;
    args[0] = wgX;
    args[1] = wgY;
    args[2] = 1u;
}
