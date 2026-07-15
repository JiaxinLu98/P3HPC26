// V1 (indirect-dispatch variant): GPU-side chunk-boundary computation for the
// chunked join materialisation (maxBufferSize forces splitting large join
// outputs — see ra.ts). V0 finds each boundary with a host binary search over
// the GPU-resident offsets array (log2(n) readbacks per chunk); this kernel
// runs the identical binary searches in a single thread and the host reads
// ALL boundaries back in one readback.
//
// bounds[k*2]   = hi_k        (exclusive outer-tuple end of chunk k)
// bounds[k*2+1] = offset(hi_k) (exclusive row end of chunk k)
// The host walks pairs until hi_k == outer_count.
//
// Chunk-count bound: every chunk except those holding a single oversized
// outer tuple is "maximal" (adding the next tuple would exceed chunk_rows),
// so #chunks <= 2*ceil(total/chunk_rows) + 1; params.w is sized accordingly.

@group(0) @binding(0) var<storage, read>       offsets: array<u32>;
// (outer_count, chunk_rows, total, max_chunks)
@group(0) @binding(1) var<uniform>             params:  vec4<u32>;
@group(0) @binding(2) var<storage, read_write> bounds:  array<u32>;

fn offset_at(i: u32, n: u32, total: u32) -> u32 {
    if (i >= n) {
        return total;
    }
    return offsets[i];
}

@compute @workgroup_size(1)
fn main() {
    let n = params.x;
    let chunk_rows = params.y;
    let total = params.z;
    let max_chunks = params.w;

    var lo = 0u;
    var base = 0u;
    var k = 0u;
    loop {
        if (lo >= n || k >= max_chunks) {
            break;
        }
        var hi = n;
        if (total - base > chunk_rows) {
            // Largest hi with offsets[hi] - base <= chunk_rows (identical to
            // the host binary search in the V0 join).
            var a = lo + 1u;
            var b = n;
            loop {
                if (a >= b) {
                    break;
                }
                let mid = (a + b + 1u) >> 1u;
                if (offset_at(mid, n, total) - base <= chunk_rows) {
                    a = mid;
                } else {
                    b = mid - 1u;
                }
            }
            hi = max(a, lo + 1u); // a single outer tuple may overflow the target
        }
        let chunk_end = offset_at(hi, n, total);
        bounds[k * 2u] = hi;
        bounds[k * 2u + 1u] = chunk_end;
        k++;
        lo = hi;
        base = chunk_end;
    }
}
