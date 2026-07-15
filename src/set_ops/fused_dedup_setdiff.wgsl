// ============================================================================
// Phase B: Fused dedup + split + setDifference in ONE kernel.
//
// Replaces 3 separate stages of the set-ops pipeline:
//   1. update_delta_ordered.wgsl   (decoupled-lookback dedup of sorted newT)
//   2. split (keyIndex=0)          (packed delta → deltaKeys + deltaValues)
//   3. set_availability_decoupled_lookback_by_key + balanced_path_biased_by_key
//      (merge-path setDifference)
//
// Saves 5 compute passes per fixpoint iteration (the 3 stages above use 7
// passes total; this fusion uses 2: args + this kernel).
//
// Algorithm:
//   Each WG processes a chunk of NV = NT*VT = 3072 newT entries (BLOCKED layout).
//   For each entry t in the chunk:
//     - Adjacent dedup: skip if t == newT[i-1] (input is sorted, dups are adjacent)
//     - Set difference: lex-binary-search Full, skip if t is in Full
//     - Otherwise emit (t.x, t.y) to (outKeys, outValues) at the global offset
//       computed via workgroup-scan + decoupled-lookback prefix sum.
//
// Per-element cost:
//   - 1 read of newT[i] + 1 read of newT[i-1]    (sequential, cache-friendly)
//   - O(log |Full|) reads of fullKeys + fullValues for the lex binary search
//   For TC's typical |Full| ~ a few million, log ~ 22 lookups × 2 reads = 44 mem
//   ops per newT entry. Cheap relative to merge-path setDiff's overhead.
//
// Pre-conditions:
//   - bufferNewT is lex-sorted (caller's responsibility — done by per-iter sort)
//   - state buffer cleared to 0 before dispatch
//   - outSize buffer cleared to 0 (only the LAST WG writes it)
// ============================================================================

const NT: u32 = 256u;
const VT: u32 = 12u;
const NV: u32 = NT * VT;  // 3072

const STATUS_NOT_READY: u32 = 0u;
const STATUS_PARTIAL:   u32 = 1u;
const STATUS_INCLUSIVE: u32 = 2u;
const STATUS_SHIFT:     u32 = 30u;
const VALUE_MASK:       u32 = 0x3FFFFFFFu;

// Phase C: input newT is in split format (parallel u32 arrays for src + dst)
// rather than packed vec2<u32>. The kernel reads newTKeys[i] (src) and
// newTValues[i] (dst) instead of newT[i].x / newT[i].y.
@group(0) @binding(0)  var<storage, read>           newTKeys:    array<u32>;
@group(0) @binding(1)  var<storage, read>           newTValues:  array<u32>;
@group(0) @binding(2)  var<uniform>                  newT_size:   u32;
@group(0) @binding(3)  var<storage, read>           fullKeys:    array<u32>;
@group(0) @binding(4)  var<storage, read>           fullValues:  array<u32>;
@group(0) @binding(5)  var<uniform>                  full_size:   u32;
@group(0) @binding(6)  var<storage, read_write>     outKeys:     array<u32>;
@group(0) @binding(7)  var<storage, read_write>     outValues:   array<u32>;
@group(0) @binding(8)  var<storage, read_write>     outSize:     array<atomic<u32>, 1>;
@group(0) @binding(9)  var<storage, read_write>     state:       array<atomic<u32>>;

fn pack_state(flag: u32, value: u32) -> u32 {
    return (flag << STATUS_SHIFT) | (value & VALUE_MASK);
}
fn unpack_flag(packed: u32) -> u32 { return packed >> STATUS_SHIFT; }
fn unpack_value(packed: u32) -> u32 { return packed & VALUE_MASK; }

// Lex (key, value) compare: -1 if a < b, 0 if eq, 1 if a > b
fn lex_lt(ax: u32, ay: u32, bx: u32, by: u32) -> bool {
    if (ax < bx) { return true; }
    if (ax > bx) { return false; }
    return ay < by;
}

// Lex lower_bound on Full (sorted unique by (key, value)):
// Returns lowest i such that (fullKeys[i], fullValues[i]) >= (tx, ty).
fn lex_lower_bound_full(tx: u32, ty: u32, n: u32) -> u32 {
    var lo: u32 = 0u;
    var hi: u32 = n;
    while (lo < hi) {
        let mid = lo + (hi - lo) / 2u;
        if (lex_lt(fullKeys[mid], fullValues[mid], tx, ty)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

var<workgroup> shared_scan:      array<u32, NT>;
var<workgroup> shared_wg_offset: u32;

@compute @workgroup_size(NT)
fn fused_dedup_setdiff(@builtin(workgroup_id) wg: vec3<u32>,
                        @builtin(local_invocation_id) local_id: vec3<u32>,
                        @builtin(num_workgroups) n_wgs: vec3<u32>) {
    let tid = local_id.x;
    let block = wg.x + wg.y * n_wgs.x;
    let total = newT_size;
    let chunk_start = block * NV;

    // WG entirely past end of newT: post 0-count INCLUSIVE state, early-return.
    if (chunk_start >= total) {
        if (tid == 0u) {
            atomicStore(&state[block], pack_state(STATUS_INCLUSIVE, 0u));
        }
        return;
    }

    // ---- Step 1: each thread reads VT entries, checks dedup + set-diff ----
    var thread_valid_count: u32 = 0u;
    var local_keys:   array<u32, 12>;  // VT
    var local_values: array<u32, 12>;
    var local_valid:  array<u32, 12>;

    let thread_local_start = tid * VT;
    let fs = full_size;
    for (var v = 0u; v < VT; v = v + 1u) {
        let i = chunk_start + thread_local_start + v;
        if (i >= total) {
            local_valid[v] = 0u;
            continue;
        }
        let curr_x = newTKeys[i];
        let curr_y = newTValues[i];
        local_keys[v]   = curr_x;
        local_values[v] = curr_y;

        // (a) Adjacent dedup: skip if same as previous
        var keep: u32 = 1u;
        if (i > 0u) {
            let prev_x = newTKeys[i - 1u];
            let prev_y = newTValues[i - 1u];
            if (curr_x == prev_x && curr_y == prev_y) {
                keep = 0u;
            }
        }

        // (b) Set difference: skip if (curr_x, curr_y) is in Full
        if (keep == 1u && fs > 0u) {
            let lo = lex_lower_bound_full(curr_x, curr_y, fs);
            if (lo < fs && fullKeys[lo] == curr_x && fullValues[lo] == curr_y) {
                keep = 0u;
            }
        }

        local_valid[v] = keep;
        thread_valid_count = thread_valid_count + keep;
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
    var thread_offset_in_wg: u32 = 0u;
    if (tid > 0u) { thread_offset_in_wg = shared_scan[tid - 1u]; }

    // ---- Step 3: decoupled lookback for wg_offset ----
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
        // The block whose chunk reaches end-of-data writes the global outSize.
        if ((block + 1u) * NV >= total) {
            atomicStore(&outSize[0], my_offset + wg_total);
        }
    }
    workgroupBarrier();
    let wg_offset = shared_wg_offset;

    // ---- Step 4: scatter valid tuples to (outKeys, outValues) ----
    var write_pos = wg_offset + thread_offset_in_wg;
    for (var v = 0u; v < VT; v = v + 1u) {
        if (local_valid[v] != 0u) {
            outKeys[write_pos]   = local_keys[v];
            outValues[write_pos] = local_values[v];
            write_pos = write_pos + 1u;
        }
    }
}
