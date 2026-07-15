// Tiny helper: outSize = aSize + bSize. Used by GPUMergeDisjointByKey to
// stamp the output-size buffer (since the disjoint merge kernel doesn't
// emit a `total_count` — output is known to be a + b for disjoint inputs).

@group(0) @binding(0) var<storage, read>       a_size:   array<u32>;
@group(0) @binding(1) var<storage, read>       b_size:   array<u32>;
@group(0) @binding(2) var<storage, read_write> out_size: array<u32, 1>;

@compute @workgroup_size(1)
fn add_sizes() {
    out_size[0] = a_size[0] + b_size[0];
}
