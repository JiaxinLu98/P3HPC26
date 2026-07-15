// V2 (batched-readback variant): derive the join result total on GPU.
//   total = offsets[n-1] + counts[n-1]   (exclusive scan + last count)
// Writes min(total, pool_cap) into total_out[0] (memory-safe downstream
// sort/dedup sizing) and sets flags[0] |= 1 on overflow — the host checks
// the flag in the per-iteration counters readback and aborts the run
// (documented pool-sizing policy trade-off vs gdlog's exact cudaMalloc).

@group(0) @binding(0) var<storage, read>       offsets:   array<u32>;
@group(0) @binding(1) var<storage, read>       counts:    array<u32>;
// (n, pool_cap)
@group(0) @binding(2) var<uniform>             params:    vec2<u32>;
@group(0) @binding(3) var<storage, read_write> total_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> flags:     array<atomic<u32>>;

@compute @workgroup_size(1)
fn main() {
    let n = params.x;
    let pool_cap = params.y;
    let total = offsets[n - 1u] + counts[n - 1u];
    if (total > pool_cap) {
        atomicOr(&flags[0], 1u);
        total_out[0] = pool_cap;
    } else {
        total_out[0] = total;
    }
}
