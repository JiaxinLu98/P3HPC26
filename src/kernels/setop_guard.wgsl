// V2 (batched-readback variant): pre-set-op capacity guard.
// The union output buffer is a preallocated double buffer of capacity
// `cap`; a + b can exceed it only in the overflow case, which aborts the
// run at the iteration sync point. This kernel writes CLAMPED copies of the
// operand sizes (so the recorded merge-path passes never write out of
// bounds) and raises the overflow flag when clamping occurred.

@group(0) @binding(0) var<storage, read>       a_size:   array<u32>;
@group(0) @binding(1) var<storage, read>       b_size:   array<u32>;
@group(0) @binding(2) var<uniform>             cap:      u32;
@group(0) @binding(3) var<storage, read_write> a_clamped: array<u32>;
@group(0) @binding(4) var<storage, read_write> b_clamped: array<u32>;
@group(0) @binding(5) var<storage, read_write> flags:    array<atomic<u32>>;

@compute @workgroup_size(1)
fn main() {
    let a = a_size[0];
    let b = b_size[0];
    let a2 = min(a, cap);
    let b2 = min(b, cap - a2);
    if (a2 != a || b2 != b) {
        atomicOr(&flags[0], 2u);
    }
    a_clamped[0] = a2;
    b_clamped[0] = b2;
}
