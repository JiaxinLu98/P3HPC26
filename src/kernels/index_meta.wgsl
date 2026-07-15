// V1 (indirect-dispatch variant): GPU-side index-build metadata writer.
//
// Reads a GPU-resident tuple count, adds an optional host addend, and derives
// everything the index-build pass chain needs without a host readback:
//   idx_meta[0] = count       (tuples to insert)
//   idx_meta[1] = map_size    (open-addressing map slots)
//   init_args / build_args = 2D-linearized indirect dispatch args
//
// map_size uses the INTEGER form of gdlog's load factor 0.8:
//   ceil(count / 0.8) == ceil(count * 5 / 4) == (count * 5 + 3) / 4
// The host mirror (mapSizeV1 in relation_v1.ts) uses the identical integer
// formula so host-side join params always match the GPU-built map. (The
// float form Math.ceil(count / 0.8) can differ by 1 due to rounding.)

const MAX_DIM: u32 = 65535u;

@group(0) @binding(0) var<storage, read>       count_src:  array<u32>;
@group(0) @binding(1) var<uniform>             addend:     u32;
@group(0) @binding(2) var<storage, read_write> idx_meta:       array<u32>; // [count, map_size]
@group(0) @binding(3) var<storage, read_write> init_args:  array<u32, 3>;
@group(0) @binding(4) var<storage, read_write> build_args: array<u32, 3>;

@compute @workgroup_size(1)
fn main() {
    let count = count_src[0] + addend;
    var map_size = 0u;
    if (count > 0u) {
        map_size = (count * 5u + 3u) / 4u;
    }
    idx_meta[0] = count;
    idx_meta[1] = map_size;

    // init_index covers map_size items, build_index covers count items;
    // both kernels flatten (wg.y * num_wg.x + wg.x) * 256 + local.
    let w1 = (max(map_size, 1u) + 255u) / 256u;
    let x1 = min(w1, MAX_DIM);
    init_args[0] = x1;
    init_args[1] = (w1 + x1 - 1u) / x1;
    init_args[2] = 1u;

    let w2 = (max(count, 1u) + 255u) / 256u;
    let x2 = min(w2, MAX_DIM);
    build_args[0] = x2;
    build_args[1] = (w2 + x2 - 1u) / x2;
    build_args[2] = 1u;
}
