/*
    deduplicateInGraph.wgsl
    O(N) adjacent-pair dedup. Caller (utils.ts:sortGraph) sorts the pairs
    lexicographically before uploading, so equal pairs are guaranteed to be
    contiguous — each thread only needs to compare Graph[i] against Graph[i-1].
    For a run of K identical tuples, the first is kept (i-1 differs) and
    K-1 are dropped (i-1 matches). Total comparisons = N.
*/

@group(0) @binding(0) var<storage, read>       Graph:        array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> newGraph:     array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> newGraphSize: atomic<u32>;

@compute @workgroup_size(256)
fn deduplicate(@builtin(global_invocation_id) global_id: vec3u, @builtin(num_workgroups) n_wgs: vec3<u32>) {
    let totalSize = arrayLength(&Graph);
    let wg_size: u32 = 256u;
    let stride = n_wgs.x * wg_size;

    for (var i = global_id.x; i < totalSize; i = i + stride) {
        let tuple = Graph[i];

        // Since Graph is pre-sorted, duplicates are always adjacent.
        var duplicate = false;
        if (i > 0u) {
            let prev = Graph[i - 1u];
            if (prev.x == tuple.x && prev.y == tuple.y) {
                duplicate = true;
            }
        }

        if (!duplicate) {
            let outIndex = atomicAdd(&newGraphSize, 1u);
            newGraph[outIndex] = tuple;
        }
    }
}
