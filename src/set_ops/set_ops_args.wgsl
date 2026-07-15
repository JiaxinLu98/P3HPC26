// ============================================================================
// Set-ops args writer — GPU-resident indirect dispatch helper.
//
// Reads aSize + bSize (u32 storage buffers), computes:
//   - num_wg = max(ceil((aLen + bLen) / NV), 1)
//   - DPI dispatch args (wgX, wgY, 1) covering ceil(num_wg / SUBGROUPS_PER_WG) blocks
//   - Lookback dispatch args (wgX, wgY, 1) covering num_wg workgroups
//
// SUBGROUPS_PER_WG = DPI_WG_SIZE(256) / subgroupSize. The ctor bakes it in
// via string substitution so the args kernel doesn't need a uniform for it.
// MAX_DIM caps a single dispatch axis (WebGPU limit 65535), the lookback
// kernel flattens via `wg.x + wg.y * gridDim.x`.
//
// 1-thread, 1-workgroup compute pass — ~1 µs per call.
// ============================================================================

const NV: u32 = 3072u;                       // matches set_availability_...by_key.wgsl
const SUBGROUPS_PER_WG: u32 = 8u;            // overridden by setSubgroupsPerWg() in TS
const MAX_DIM: u32 = 65535u;

@group(0) @binding(0) var<storage, read>       a_size_src:    array<u32>;
@group(0) @binding(1) var<storage, read>       b_size_src:    array<u32>;
@group(0) @binding(2) var<storage, read_write> num_wg_out:    array<u32, 1>;
@group(0) @binding(3) var<storage, read_write> dpi_args:      array<u32, 3>;
@group(0) @binding(4) var<storage, read_write> lookback_args: array<u32, 3>;

@compute @workgroup_size(1)
fn write_setops_args() {
    let aLen = a_size_src[0];
    let bLen = b_size_src[0];
    let total = aLen + bLen;

    // Clamp to ≥ 1 so the lookback kernel still dispatches one workgroup when
    // inputs are empty (that WG writes total_count = 0 and exits cleanly).
    let wgs = max((total + NV - 1u) / NV, 1u);
    num_wg_out[0] = wgs;

    // Lookback dispatch: one workgroup per merge-path partition.
    let lb_x = min(wgs, MAX_DIM);
    let lb_y = (wgs + lb_x - 1u) / lb_x;
    lookback_args[0] = lb_x;
    lookback_args[1] = lb_y;
    lookback_args[2] = 1u;

    // DPI dispatch: each DPI workgroup handles SUBGROUPS_PER_WG diagonals in
    // parallel via warp shuffles, so we need ceil(num_wg / SUBGROUPS_PER_WG)
    // workgroups total.
    let dpi_blocks = (wgs + SUBGROUPS_PER_WG - 1u) / SUBGROUPS_PER_WG;
    let dpi_x = min(dpi_blocks, MAX_DIM);
    let dpi_y = (dpi_blocks + dpi_x - 1u) / dpi_x;
    dpi_args[0] = dpi_x;
    dpi_args[1] = dpi_y;
    dpi_args[2] = 1u;
}
