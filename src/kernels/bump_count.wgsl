// V2 (batched-readback variant): dst_count += src_count after append_pairs,
// clamped to dst_cap with the overflow flag raised (checked at the
// iteration sync point).

@group(0) @binding(0) var<storage, read>       src_count: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst_count: array<u32>;
@group(0) @binding(2) var<uniform>             dst_cap:   u32;
@group(0) @binding(3) var<storage, read_write> flags:     array<atomic<u32>>;

@compute @workgroup_size(1)
fn main() {
    let total = dst_count[0] + src_count[0];
    if (total > dst_cap) {
        atomicOr(&flags[0], 4u);
        dst_count[0] = dst_cap;
    } else {
        dst_count[0] = total;
    }
}
