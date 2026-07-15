/**
 * The CSPA tuple projections, specialised into WGSL expressions.
 *
 * gdlog passes these as __device__ function pointers (tuple_copy_hook /
 * tuple_generator_hook, cspa.cu:62-96) fetched via cudaMemcpyFromSymbol.
 * WGSL has no function pointers, so each hook becomes a specialised compute
 * pipeline: the TS side substitutes the `__PROJECT__` marker in
 * copy_project.wgsl / join_result.wgsl with the expressions below.
 * This is the WebGPU analogue of the SYCL functor-specialisation tooling.
 */

/** tuple_copy_hook bodies: (t: vec2<u32>) -> vec2<u32>. */
export const COPY_PROJECTIONS = {
    // cp_2_1__1: out = (in[0], in[0])
    cp_1: 'vec2<u32>(t.x, t.x)',
    // cp_2_1__2: out = (in[1], in[1])
    cp_2: 'vec2<u32>(t.y, t.y)',
    // cp_2_1__1_2: out = (in[1], in[0])
    cp_1_2: 'vec2<u32>(t.y, t.x)',
    // cp_2_1__2_1: out = (in[0], in[1])
    cp_2_1: 'vec2<u32>(t.x, t.y)',
} as const;

/** tuple_generator_hook bodies: (inner_t, outer_t) -> vec2<u32>. */
export const JOIN_PROJECTIONS = {
    // join_10_11: output[0] = outer[1]; output[1] = inner[1]
    join_10_11: 'vec2<u32>(outer_t.y, inner_t.y)',
    // join_01_11: output[0] = inner[1]; output[1] = outer[1]
    join_01_11: 'vec2<u32>(inner_t.y, outer_t.y)',
} as const;

export type CopyProjName = keyof typeof COPY_PROJECTIONS;
export type JoinProjName = keyof typeof JOIN_PROJECTIONS;
