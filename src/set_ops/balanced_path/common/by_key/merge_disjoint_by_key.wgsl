// ============================================================================
// Disjoint sorted-merge by-key kernel.
//
// Inputs:
//   A = (a_keys[i], a_values[i]) for i in [0, a_length), sorted unique by lex (key, value)
//   B = (b_keys[i], b_values[i]) for i in [0, b_length), sorted unique by lex (key, value)
//   GUARANTEE: A ∩ B = ∅ at the (key, value) tuple level.
//
// Output:
//   C = sorted merge of A and B, |C| = a_length + b_length.
//   Caller knows the output size up front (it's a_length + b_length), so this
//   kernel does NOT write a `total_count` and does NOT need decoupled lookback.
//
// This is the disjoint-input specialisation of OP_MODE=2 union from
// `set_availability_decoupled_lookback_by_key.wgsl`. With the disjoint
// guarantee we can drop:
//   - the `state` buffer + decoupled_lookback (output offset is `block * NV`)
//   - the workgroup-level scan (thread offset within WG is statically known
//     from the balanced-path partition: (a_idx + b_idx) - b_start - star + bit0)
//   - the per-iter `commit` bitmask (every iter emits exactly one tuple)
//   - the local result_keys_arr / result_values_arr (we write directly to
//     output_keys / output_values via a per-thread monotonic write_pos)
//
// 2-phase pipeline (DPI shared with set-diff/set-union, see
// `balanced_path_biased_by_key.wgsl`):
//   Phase 1: DPI computes per-WG (a_index, b_index) partition boundaries.
//   Phase 2 (this shader): each WG locally balanced_path's its slice into
//            VT-element thread chunks, then serially merges and writes.
// ============================================================================

@group(0) @binding(0) var<storage, read>            a_keys:        array<u32>;
@group(0) @binding(1) var<storage, read>            a_values:      array<u32>;
@group(0) @binding(2) var<storage, read>            b_keys:        array<u32>;
@group(0) @binding(3) var<storage, read>            b_values:      array<u32>;
@group(0) @binding(4) var<storage, read>            dpi:           array<u32>;
@group(0) @binding(5) var<storage, read_write>      output_keys:   array<u32>;
@group(0) @binding(6) var<storage, read_write>      output_values: array<u32>;
@group(0) @binding(7) var<uniform>                  a_length:      u32;
@group(0) @binding(8) var<uniform>                  b_length:      u32;
@group(0) @binding(9) var<uniform>                  num_wg_total:  u32;

const NT: u32 = 256u;
const VT: u32 = 12u;
const NV: u32 = NT * VT;

const STAR_MASK:      u32 = 0x80000000u;
const INDEX_MASK:     u32 = 0x7FFFFFFFu;
const MAX_DISPATCH_X: u32 = 65535u;

const POS_INF: u32 = 0xFFFFFFFFu;
const NEG_INF: u32 = 0u;

// Shared memory: keys (A then B with sentinels), A values only.
// B values are read from global memory (same compromise as the union shader
// — fits the 32 KB workgroup-storage limit on this adapter).
var<workgroup> keys_shared: array<u32, 3090>;
var<workgroup> a_values_shared: array<u32, 3090>;

var<workgroup> wg_a0: u32;
var<workgroup> wg_a1: u32;
var<workgroup> wg_b0: u32;
var<workgroup> wg_b1: u32;
var<workgroup> wg_a_count: u32;
var<workgroup> wg_b_count: u32;
var<workgroup> wg_b_start: u32;
var<workgroup> wg_extended: bool;
var<workgroup> wg_bit0: u32;

fn get_workgroup_index(wg_id: vec3<u32>) -> u32 {
    return wg_id.x + wg_id.y * MAX_DISPATCH_X;
}

// ============================================================================
// Cooperative load (identical to set_availability_decoupled_lookback_by_key).
// ============================================================================
fn device_load_2_to_shared(
    tid: u32,
    a_global_offset: u32,
    a_load_count: u32,
    b_global_offset: u32,
    b_load_count: u32,
    b_shared_start: u32,
) {
    if (tid == 0u) {
        keys_shared[0] = NEG_INF;
        keys_shared[a_load_count + 1u] = POS_INF;
        keys_shared[b_shared_start] = NEG_INF;
        keys_shared[b_shared_start + b_load_count + 1u] = POS_INF;
    }

    if (tid < a_load_count) {
        keys_shared[tid + 1u] = a_keys[a_global_offset + tid];
        a_values_shared[tid + 1u] = a_values[a_global_offset + tid];
    }
    if (tid + 256u < a_load_count) {
        keys_shared[tid + 257u] = a_keys[a_global_offset + tid + 256u];
        a_values_shared[tid + 257u] = a_values[a_global_offset + tid + 256u];
    }
    if (tid + 512u < a_load_count) {
        keys_shared[tid + 513u] = a_keys[a_global_offset + tid + 512u];
        a_values_shared[tid + 513u] = a_values[a_global_offset + tid + 512u];
    }
    if (tid + 768u < a_load_count) {
        keys_shared[tid + 769u] = a_keys[a_global_offset + tid + 768u];
        a_values_shared[tid + 769u] = a_values[a_global_offset + tid + 768u];
    }
    if (tid + 1024u < a_load_count) {
        keys_shared[tid + 1025u] = a_keys[a_global_offset + tid + 1024u];
        a_values_shared[tid + 1025u] = a_values[a_global_offset + tid + 1024u];
    }
    if (tid + 1280u < a_load_count) {
        keys_shared[tid + 1281u] = a_keys[a_global_offset + tid + 1280u];
        a_values_shared[tid + 1281u] = a_values[a_global_offset + tid + 1280u];
    }
    if (tid + 1536u < a_load_count) {
        keys_shared[tid + 1537u] = a_keys[a_global_offset + tid + 1536u];
        a_values_shared[tid + 1537u] = a_values[a_global_offset + tid + 1536u];
    }
    if (tid + 1792u < a_load_count) {
        keys_shared[tid + 1793u] = a_keys[a_global_offset + tid + 1792u];
        a_values_shared[tid + 1793u] = a_values[a_global_offset + tid + 1792u];
    }
    if (tid + 2048u < a_load_count) {
        keys_shared[tid + 2049u] = a_keys[a_global_offset + tid + 2048u];
        a_values_shared[tid + 2049u] = a_values[a_global_offset + tid + 2048u];
    }
    if (tid + 2304u < a_load_count) {
        keys_shared[tid + 2305u] = a_keys[a_global_offset + tid + 2304u];
        a_values_shared[tid + 2305u] = a_values[a_global_offset + tid + 2304u];
    }
    if (tid + 2560u < a_load_count) {
        keys_shared[tid + 2561u] = a_keys[a_global_offset + tid + 2560u];
        a_values_shared[tid + 2561u] = a_values[a_global_offset + tid + 2560u];
    }
    if (tid + 2816u < a_load_count) {
        keys_shared[tid + 2817u] = a_keys[a_global_offset + tid + 2816u];
        a_values_shared[tid + 2817u] = a_values[a_global_offset + tid + 2816u];
    }

    if (tid < b_load_count) {
        keys_shared[b_shared_start + tid + 1u] = b_keys[b_global_offset + tid];
    }
    if (tid + 256u < b_load_count) {
        keys_shared[b_shared_start + tid + 257u] = b_keys[b_global_offset + tid + 256u];
    }
    if (tid + 512u < b_load_count) {
        keys_shared[b_shared_start + tid + 513u] = b_keys[b_global_offset + tid + 512u];
    }
    if (tid + 768u < b_load_count) {
        keys_shared[b_shared_start + tid + 769u] = b_keys[b_global_offset + tid + 768u];
    }
    if (tid + 1024u < b_load_count) {
        keys_shared[b_shared_start + tid + 1025u] = b_keys[b_global_offset + tid + 1024u];
    }
    if (tid + 1280u < b_load_count) {
        keys_shared[b_shared_start + tid + 1281u] = b_keys[b_global_offset + tid + 1280u];
    }
    if (tid + 1536u < b_load_count) {
        keys_shared[b_shared_start + tid + 1537u] = b_keys[b_global_offset + tid + 1536u];
    }
    if (tid + 1792u < b_load_count) {
        keys_shared[b_shared_start + tid + 1793u] = b_keys[b_global_offset + tid + 1792u];
    }
    if (tid + 2048u < b_load_count) {
        keys_shared[b_shared_start + tid + 2049u] = b_keys[b_global_offset + tid + 2048u];
    }
    if (tid + 2304u < b_load_count) {
        keys_shared[b_shared_start + tid + 2305u] = b_keys[b_global_offset + tid + 2304u];
    }
    if (tid + 2560u < b_load_count) {
        keys_shared[b_shared_start + tid + 2561u] = b_keys[b_global_offset + tid + 2560u];
    }
    if (tid + 2816u < b_load_count) {
        keys_shared[b_shared_start + tid + 2817u] = b_keys[b_global_offset + tid + 2816u];
    }
}

// ============================================================================
// Local balanced-path helpers (lex (key, value), identical to upstream union).
// ============================================================================

fn lower_bound_local_a(end_exclusive: u32, xk: u32, xv: u32) -> u32 {
    var lo: u32 = 0u;
    var hi: u32 = end_exclusive;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let k = keys_shared[mid + 1u];
        let v = a_values_shared[mid + 1u];
        if (k < xk || (k == xk && v < xv)) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

fn lower_bound_local_b(b_start: u32, b_global_offset: u32, end_exclusive: u32, xk: u32, xv: u32) -> u32 {
    var lo: u32 = 0u;
    var hi: u32 = end_exclusive;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let k = keys_shared[b_start + mid + 1u];
        let v = b_values[b_global_offset + mid];
        if (k < xk || (k == xk && v < xv)) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

fn upper_bound_local_b(b_start: u32, b_global_offset: u32, range_begin: u32, range_end: u32, xk: u32, xv: u32) -> u32 {
    var lo: u32 = range_begin;
    var hi: u32 = range_end;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let k = keys_shared[b_start + mid + 1u];
        let v = b_values[b_global_offset + mid];
        if (k < xk || (k == xk && v <= xv)) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

fn merge_path_local(a_count: u32, b_start: u32, b_global_offset: u32, b_count: u32, diag: u32) -> u32 {
    var lo: u32 = select(0u, diag - b_count, diag > b_count);
    var hi: u32 = min(diag, a_count);
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let a_key = keys_shared[mid + 1u];
        let a_val = a_values_shared[mid + 1u];
        let b_key = keys_shared[b_start + diag - mid];
        let b_val = b_values[b_global_offset + diag - mid - 1u];
        if (a_key < b_key || (a_key == b_key && a_val <= b_val)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn balanced_path_local(
    a_count: u32,
    b_start: u32,
    b_global_offset: u32,
    b_count: u32,
    diag: i32,
) -> vec2<u32> {
    let diag_u = u32(max(0, diag));
    if (diag_u == 0u) { return vec2<u32>(0u, 0u); }
    if (diag_u >= a_count + b_count) { return vec2<u32>(a_count, 0u); }

    let p = merge_path_local(a_count, b_start, b_global_offset, b_count, diag_u);
    var a_index = p;
    var b_index = diag_u - p;
    var star: u32 = 0u;

    if (b_index < b_count) {
        let xk = keys_shared[b_start + b_index + 1u];
        let xv = b_values[b_global_offset + b_index];
        let a_start = lower_bound_local_a(a_index, xk, xv);
        let b_start_run = lower_bound_local_b(b_start, b_global_offset, b_index, xk, xv);
        let a_run = a_index - a_start;
        let b_run = b_index - b_start_run;
        let x_count = a_run + b_run;
        var b_advance = max(x_count >> 1u, x_count - a_run);
        var b_end_hint = min(b_count, b_start_run + b_advance + 1u);
        b_end_hint = max(b_end_hint, min(b_count, b_index + 1u));
        let b_run_end = upper_bound_local_b(b_start, b_global_offset, b_index, b_end_hint, xk, xv);
        let actual_b_run = b_run_end - b_start_run;
        b_advance = min(b_advance, actual_b_run);
        let a_advance = x_count - b_advance;
        let round_up = (a_advance == b_advance + 1u) && (b_advance < actual_b_run);
        star = select(0u, 1u, round_up);
        a_index = a_start + a_advance;
    }

    return vec2<u32>(a_index, star);
}

// ============================================================================
// Main kernel: per-WG balanced path + serial pick-smaller merge with
// monotonic per-thread write position. No commit bitmask, no WG scan, no
// decoupled lookback.
// ============================================================================
@compute @workgroup_size(NT)
fn merge_disjoint_by_key_kernel(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let tid = local_id.x;
    let block = get_workgroup_index(wg_id);
    if (block >= num_wg_total) { return; }

    // ---- Step 1: Read DPI partition for this block (thread 0). ----
    if (tid == 0u) {
        let bp0 = dpi[block];
        let bp1 = dpi[block + 1u];
        let a0 = bp0 & INDEX_MASK;
        let a1 = bp1 & INDEX_MASK;
        let bit0 = select(0u, 1u, (bp0 & STAR_MASK) != 0u);
        let bit1 = select(0u, 1u, (bp1 & STAR_MASK) != 0u);
        let b0 = dpi[num_wg_total + 1u + block] + bit0;
        let b1 = dpi[num_wg_total + 1u + block + 1u] + bit1;
        let a_count2 = a1 - a0;
        let b_count2 = b1 - b0;
        let extended = (a1 < a_length) && (b1 < b_length);
        let b_start = a_count2 + 2u + select(0u, 1u, extended);
        wg_a0 = a0; wg_a1 = a1; wg_b0 = b0; wg_b1 = b1;
        wg_a_count = a_count2; wg_b_count = b_count2;
        wg_b_start = b_start; wg_extended = extended; wg_bit0 = bit0;
    }
    workgroupBarrier();

    let a0 = wg_a0;
    let b0 = wg_b0;
    let a_count2 = wg_a_count;
    let b_count2 = wg_b_count;
    let b_start = wg_b_start;
    let extended = wg_extended;
    let bit0 = wg_bit0;

    // ---- Step 2: Cooperative load to shared memory. ----
    let a_load_count = a_count2 + select(0u, 1u, extended);
    let b_load_count = b_count2 + select(0u, 1u, extended);
    device_load_2_to_shared(tid, a0, a_load_count, b0, b_load_count, b_start);
    workgroupBarrier();

    // ---- Step 3: Per-thread balanced path → start (a_idx, b_idx). ----
    let partition_size = a_count2 + b_count2;
    let diag_start = i32(VT * tid) - i32(bit0);
    let diag = min(diag_start, i32(partition_size));
    let bp = balanced_path_local(a_count2, b_start, b0, b_count2, diag);
    let a0tid = bp.x;
    let star = bp.y;
    let b0tid_true = i32(VT * tid) + i32(star) - i32(a0tid) - i32(bit0);
    let b_adjust = u32(max(0, -b0tid_true));
    let b0tid = u32(max(0, b0tid_true));

    // ---- Step 4: Serial pick-smaller merge directly into global output. ----
    var a_idx = a0tid;
    var b_idx = b_start + b0tid;

    var end_diag = i32(a_idx) + i32(b_idx) + i32(VT) - i32(star) - i32(b_adjust);
    if (!extended) {
        end_diag = min(end_diag, i32(a_count2) + i32(b_start + b_count2));
    }
    let min_iters = VT / 2u;

    // Output position. Initial = block * NV + thread's merge-stream offset
    // within WG. Merge-stream offset = (a_idx - 0) + (b_idx - b_start) at the
    // thread's start, equivalently VT*tid - bit0 + star (modulo b_adjust
    // clamping handled by b0tid = max(0, …)).
    var write_pos: u32 = block * NV + (a_idx) + (b_idx - b_start);

    var a_key = keys_shared[a_idx + 1u];
    var b_key = keys_shared[b_idx + 1u];
    var a_val = a_values_shared[a_idx + 1u];
    var b_val = b_values[b0 + (b_idx - b_start)];

    for (var i: u32 = 0u; i < VT; i = i + 1u) {
        var test: bool;
        if (extended) {
            test = (i < min_iters) || (i32(a_idx) + i32(b_idx) < end_diag);
        } else {
            test = (i32(a_idx) + i32(b_idx) < end_diag);
        }
        if (!test) { break; }

        // Disjoint inputs → never see (a_key, a_val) == (b_key, b_val).
        // Pick smaller, emit, advance that side. Equivalent to OP_MODE=2
        // union's logic but with the cross-dup `pA == pB == false` branch
        // dropped (it's unreachable here).
        let a_smaller = (a_key < b_key) || (a_key == b_key && a_val < b_val);

        let out_key = select(b_key, a_key, a_smaller);
        let out_val = select(b_val, a_val, a_smaller);
        output_keys[write_pos] = out_key;
        output_values[write_pos] = out_val;
        write_pos = write_pos + 1u;

        a_idx = a_idx + select(0u, 1u, a_smaller);
        b_idx = b_idx + select(1u, 0u, a_smaller);

        a_key = select(a_key, keys_shared[a_idx + 1u], a_smaller);
        a_val = select(a_val, a_values_shared[a_idx + 1u], a_smaller);
        b_key = select(keys_shared[b_idx + 1u], b_key, a_smaller);
        b_val = select(b_values[b0 + (b_idx - b_start)], b_val, a_smaller);
    }
}
