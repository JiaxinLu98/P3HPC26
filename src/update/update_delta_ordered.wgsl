// ============================================================================
// Order-preserving dedup with single-pass decoupled lookback.
//
// Same semantics as `update_delta_new.wgsl` (read sorted bufferNewT, output
// unique tuples to bufferDelta + delta_size) but:
//   - Single dispatch (mark + scan + write fused).
//   - Output ORDER MATCHES INPUT ORDER (lex-sorted in, lex-sorted out).
//
// The original two-pass shader compacts via `atomicAdd(&delta_size, 1u)`,
// which gives unique indices but in non-deterministic order. Hash path
// tolerates this; set-ops' merge-path set-diff requires strict lex order.
//
// Algorithm (Merrill/Garland-style decoupled lookback):
//   Each workgroup processes NV = NT * VT = 256 * 12 = 3072 consecutive
//   elements of bufferNewT in BLOCKED layout (thread t handles indices
//   [chunk_start + t*VT, chunk_start + (t+1)*VT)).
//   1. Each thread checks newT[i] != newT[i-1] for VT contiguous elements,
//      stores valid bits + tuples in registers.
//   2. Workgroup-level inclusive scan of per-thread valid counts → each
//      thread's local output offset within the WG.
//   3. Workgroup total → atomic state[wg] with PARTIAL flag → walk
//      predecessor states until INCLUSIVE found, accumulating their counts
//      into wg_offset → atomic state[wg] with INCLUSIVE flag.
//   4. Each thread scatters its valid tuples to delta[wg_offset + local_offset
//      + within-thread cumulative offset]. Order preserved because BLOCKED
//      layout means tid-ordered output positions match input-index order.
//
// Required pre-conditions:
//   - bufferNewT must be lex-sorted (caller's responsibility).
//   - state buffer cleared to 0 before dispatch (caller responsibility).
//   - delta_size buffer cleared to 0 before dispatch (only the LAST WG
//     writes it, so stale data would leak through if not cleared).
// ============================================================================

const NT: u32 = 256u;
const VT: u32 = 12u;
const NV: u32 = NT * VT;  // 3072

const STATUS_NOT_READY: u32 = 0u;
const STATUS_PARTIAL:   u32 = 1u;
const STATUS_INCLUSIVE: u32 = 2u;
const STATUS_SHIFT:     u32 = 30u;
const VALUE_MASK:       u32 = 0x3FFFFFFFu;
const MAX_DISPATCH_X:   u32 = 65535u;

@group(0) @binding(0) var<storage, read>           newT:        array<vec2<u32>>;
@group(0) @binding(1) var<uniform>                  newT_size:   u32;
@group(0) @binding(2) var<storage, read_write>     delta:       array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write>     delta_size:  array<atomic<u32>, 1>;
@group(0) @binding(4) var<storage, read_write>     state:       array<atomic<u32>>;

fn pack_state(flag: u32, value: u32) -> u32 {
    return (flag << STATUS_SHIFT) | (value & VALUE_MASK);
}
fn unpack_flag(packed: u32) -> u32  { return packed >> STATUS_SHIFT; }
fn unpack_value(packed: u32) -> u32 { return packed & VALUE_MASK; }

// Workgroup-shared scan buffer + broadcast slot for wg_offset.
var<workgroup> shared_scan:        array<u32, NT>;
var<workgroup> shared_wg_offset:   u32;

@compute @workgroup_size(NT)
fn dedup_ordered(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(num_workgroups) n_wgs: vec3<u32>,
) {
    let tid = local_id.x;
    let block = wg.x + wg.y * n_wgs.x;
    let total = newT_size;
    let chunk_start = block * NV;

    // If this WG's chunk is completely past the end, post a 0-count INCLUSIVE
    // state so successors aren't blocked, then early-return.
    if (chunk_start >= total) {
        if (tid == 0u) {
            atomicStore(&state[block], pack_state(STATUS_INCLUSIVE, 0u));
        }
        return;
    }

    // ---- Step 1: each thread reads VT contiguous elements + checks adjacency ----
    var thread_valid_count: u32 = 0u;
    var local_tuples: array<vec2<u32>, 12>;  // VT=12
    var local_valids: array<u32, 12>;

    let thread_local_start = tid * VT;
    for (var v = 0u; v < VT; v = v + 1u) {
        let local_idx = thread_local_start + v;
        let i = chunk_start + local_idx;
        if (i >= total) {
            local_valids[v] = 0u;
            continue;
        }
        let curr = newT[i];
        local_tuples[v] = curr;
        var is_unique: u32 = 1u;
        if (i > 0u) {
            let prev = newT[i - 1u];
            if (curr.x == prev.x && curr.y == prev.y) {
                is_unique = 0u;
            }
        }
        local_valids[v] = is_unique;
        thread_valid_count = thread_valid_count + is_unique;
    }

    // ---- Step 2: workgroup inclusive scan of per-thread valid counts ----
    shared_scan[tid] = thread_valid_count;
    workgroupBarrier();
    for (var off: u32 = 1u; off < NT; off = off * 2u) {
        var t: u32 = 0u;
        if (tid >= off) { t = shared_scan[tid - off]; }
        workgroupBarrier();
        shared_scan[tid] = shared_scan[tid] + t;
        workgroupBarrier();
    }
    let wg_total = shared_scan[NT - 1u];
    // Convert inclusive→exclusive: thread_offset_in_wg = scan[tid-1] (or 0 for tid=0)
    var thread_offset_in_wg: u32 = 0u;
    if (tid > 0u) { thread_offset_in_wg = shared_scan[tid - 1u]; }

    // ---- Step 3: decoupled lookback to derive global wg_offset ----
    if (tid == 0u) {
        var my_offset: u32 = 0u;
        if (block == 0u) {
            atomicStore(&state[0], pack_state(STATUS_INCLUSIVE, wg_total));
        } else {
            atomicStore(&state[block], pack_state(STATUS_PARTIAL, wg_total));
            var look: i32 = i32(block) - 1;
            var running: u32 = 0u;
            while (look >= 0) {
                var ps: u32;
                loop {
                    ps = atomicLoad(&state[u32(look)]);
                    if (unpack_flag(ps) != STATUS_NOT_READY) { break; }
                }
                let f = unpack_flag(ps);
                let v = unpack_value(ps);
                running = running + v;
                if (f == STATUS_INCLUSIVE) { break; }
                look = look - 1;
            }
            my_offset = running;
            atomicStore(&state[block], pack_state(STATUS_INCLUSIVE, running + wg_total));
        }
        shared_wg_offset = my_offset;
        // Last block (whose chunk ends at or past total) writes the global delta_size.
        if ((block + 1u) * NV >= total) {
            atomicStore(&delta_size[0], my_offset + wg_total);
        }
    }
    workgroupBarrier();
    let wg_offset = shared_wg_offset;

    // ---- Step 4: scatter valid tuples to delta in input order ----
    var write_pos = wg_offset + thread_offset_in_wg;
    for (var v = 0u; v < VT; v = v + 1u) {
        if (local_valids[v] != 0u) {
            delta[write_pos] = local_tuples[v];
            write_pos = write_pos + 1u;
        }
    }
}
