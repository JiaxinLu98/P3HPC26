// ============================================================================
// Balanced Path with Biased Binary Search — BY-KEY TUPLE-EQUALITY FORK
//
// Fork of balanced_path_biased.wgsl for by-key set operations where the
// comparison is lex on (key, value), not just key. Required so that outer DPI
// partition boundaries align with the inner kernel's tuple-eq merge order —
// mismatched ordering produced subtle "off by one" bugs at WG boundaries (e.g.,
// a tuple with the same key as its neighbor but a different value would land
// in the wrong partition, causing a duplicate or miss in the union output).
//
// Extra bindings (6, 7): a_values, b_values — both read as storage buffers.
// cmp functions take (xk, xv) tuple instead of a single key.
// ============================================================================

enable subgroups;

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> dpi: array<u32>;
@group(0) @binding(3) var<uniform> a_length: u32;
@group(0) @binding(4) var<uniform> b_length: u32;
@group(0) @binding(5) var<uniform> num_wg_uniform: u32;
@group(0) @binding(6) var<storage, read> a_values: array<u32>;
@group(0) @binding(7) var<storage, read> b_values: array<u32>;

const STAR_MASK: u32 = 0x80000000u;
const WORKGROUP_SIZE: u32 = 256u;

const NT: u32 = 256u;
const VT: u32 = 12u;
const NV: u32 = NT * VT;

fn pack_a(a_idx: u32, star: bool) -> u32 {
    return select(a_idx, a_idx | STAR_MASK, star);
}

fn get_biased_search_levels(partition_size: u32) -> u32 {
    if (partition_size >= 512u) { return 4u; }
    if (partition_size >= 128u) { return 3u; }
    if (partition_size >= 32u)  { return 2u; }
    if (partition_size >= 16u)  { return 1u; }
    return 0u;
}

// Lex comparison: (a_key, a_val) <= (b_key, b_val)
fn cmp_lte_lex(a_key: u32, a_val: u32, b_key: u32, b_val: u32) -> bool {
    return a_key < b_key || (a_key == b_key && a_val <= b_val);
}

// ============================================================================
// Biased Binary Search — lex compare on (key, value)
// ============================================================================

fn binary_search_step_a(
    lo_ptr: ptr<function, u32>,
    hi_ptr: ptr<function, u32>,
    xk: u32, xv: u32,
    shift: u32
) {
    let lo = *lo_ptr;
    let hi = *hi_ptr;
    if (lo >= hi) { return; }

    let scale = (1u << shift) - 1u;
    let mid = (lo + scale * hi) >> shift;

    let k = a[mid];
    let v = a_values[mid];
    // lower_bound on (xk, xv): first element >= (xk, xv)
    if (k < xk || (k == xk && v < xv)) {
        *lo_ptr = mid + 1u;
    } else {
        *hi_ptr = mid;
    }
}

fn binary_search_step_b(
    lo_ptr: ptr<function, u32>,
    hi_ptr: ptr<function, u32>,
    xk: u32, xv: u32,
    shift: u32
) {
    let lo = *lo_ptr;
    let hi = *hi_ptr;
    if (lo >= hi) { return; }

    let scale = (1u << shift) - 1u;
    let mid = (lo + scale * hi) >> shift;

    let k = b[mid];
    let v = b_values[mid];
    if (k < xk || (k == xk && v < xv)) {
        *lo_ptr = mid + 1u;
    } else {
        *hi_ptr = mid;
    }
}

fn biased_lower_bound_a(end_exclusive: u32, xk: u32, xv: u32, levels: u32) -> u32 {
    var lo: u32 = 0u;
    var hi: u32 = end_exclusive;

    if (levels >= 4u && lo < hi) { binary_search_step_a(&lo, &hi, xk, xv, 9u); }
    if (levels >= 3u && lo < hi) { binary_search_step_a(&lo, &hi, xk, xv, 7u); }
    if (levels >= 2u && lo < hi) { binary_search_step_a(&lo, &hi, xk, xv, 5u); }
    if (levels >= 1u && lo < hi) { binary_search_step_a(&lo, &hi, xk, xv, 4u); }

    while (lo < hi) {
        binary_search_step_a(&lo, &hi, xk, xv, 1u);
    }

    return lo;
}

fn biased_lower_bound_b(end_exclusive: u32, xk: u32, xv: u32, levels: u32) -> u32 {
    var lo: u32 = 0u;
    var hi: u32 = end_exclusive;

    if (levels >= 4u && lo < hi) { binary_search_step_b(&lo, &hi, xk, xv, 9u); }
    if (levels >= 3u && lo < hi) { binary_search_step_b(&lo, &hi, xk, xv, 7u); }
    if (levels >= 2u && lo < hi) { binary_search_step_b(&lo, &hi, xk, xv, 5u); }
    if (levels >= 1u && lo < hi) { binary_search_step_b(&lo, &hi, xk, xv, 4u); }

    while (lo < hi) {
        binary_search_step_b(&lo, &hi, xk, xv, 1u);
    }

    return lo;
}

// Non-biased upper_bound for B: first position where (B[pos].key, B[pos].val) > (xk, xv)
fn upper_bound_b(range_begin: u32, range_end: u32, xk: u32, xv: u32) -> u32 {
    var lo: u32 = range_begin;
    var hi: u32 = range_end;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let k = b[mid];
        let v = b_values[mid];
        if (k < xk || (k == xk && v <= xv)) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

// ============================================================================
// Balanced Path Adjustment — lex version
// ============================================================================
fn balanced_adjust(a_count: u32, b_count: u32, diag: u32, p_in: u32, partition_size: u32) -> vec2<u32> {
    var p = p_in;
    if (p > diag) { p = diag; }

    var a_index = p;
    var b_index = diag - p;
    var star = false;

    if (b_index < b_count) {
        let xk = b[b_index];
        let xv = b_values[b_index];

        let levels = get_biased_search_levels(partition_size);
        let a_start = biased_lower_bound_a(a_index, xk, xv, levels);
        let b_start = biased_lower_bound_b(b_index, xk, xv, levels);

        let a_run = a_index - a_start;
        let b_run = b_index - b_start;
        let x_count = a_run + b_run;

        var b_advance = max(x_count >> 1u, x_count - a_run);

        var b_end_hint = min(b_count, b_start + b_advance + 1u);
        b_end_hint = max(b_end_hint, min(b_count, b_index + 1u));

        let b_run_end = upper_bound_b(b_index, b_end_hint, xk, xv);
        let actual_b_run = b_run_end - b_start;

        b_advance = min(b_advance, actual_b_run);
        let a_advance = x_count - b_advance;

        let round_up = (a_advance == b_advance + 1u) && (b_advance < actual_b_run);

        a_index = a_start + a_advance;
        b_index = diag - a_index;
        star = round_up;
    }

    return vec2<u32>(pack_a(a_index, star), b_index);
}

// ============================================================================
// Helper: Find first set bit in subgroupBallot result
// ============================================================================
fn ballot_find_first(ballot: vec4<u32>, sg_sz: u32) -> u32 {
    if (ballot.x != 0u) {
        return countTrailingZeros(ballot.x);
    }
    if (sg_sz > 32u && ballot.y != 0u) {
        return 32u + countTrailingZeros(ballot.y);
    }
    if (sg_sz > 64u && ballot.z != 0u) {
        return 64u + countTrailingZeros(ballot.z);
    }
    if (sg_sz > 96u && ballot.w != 0u) {
        return 96u + countTrailingZeros(ballot.w);
    }
    return sg_sz;
}

// ============================================================================
// Subgroup-optimized compute_diagonals with LEX (key, value) comparison.
// Each subgroup handles one diagonal via warp shuffle; no shared memory.
// ============================================================================
@compute @workgroup_size(WORKGROUP_SIZE)
fn compute_diagonals(@builtin(global_invocation_id) global_id: vec3<u32>,
                     @builtin(num_workgroups) n_wgs: vec3<u32>,
                     @builtin(local_invocation_id) local_id: vec3<u32>,
                     @builtin(workgroup_id) wg: vec3<u32>,
                     @builtin(subgroup_invocation_id) sg_lane: u32,
                     @builtin(subgroup_size) sg_size: u32) {

    let local_flat = local_id.x;
    let group_flat = wg.y * n_wgs.x + wg.x;
    let num_wg = num_wg_uniform;

    let subgroup_id = local_flat / sg_size;
    let subgroups_per_wg = WORKGROUP_SIZE / sg_size;
    let k = group_flat * subgroups_per_wg + subgroup_id;

    if (sg_lane == 0u && k == 0u) {
        dpi[0u] = pack_a(0u, false);
        dpi[num_wg + 1u] = 0u;
        dpi[num_wg] = pack_a(a_length, false);
        dpi[num_wg + num_wg + 1u] = b_length;
    }

    let valid_k = (k > 0u && k < num_wg);
    let effective_k = select(1u, k, valid_k);

    let diag_u: u32 = NV * effective_k;

    let combined_index: i32 = i32(diag_u);
    let n_a: i32 = i32(a_length);
    let n_b: i32 = i32(b_length);

    var xt: i32 = min(combined_index, n_a);
    var yt: i32 = max(0, combined_index - n_a);
    var xb: i32 = max(0, combined_index - n_b);
    var yb: i32 = min(combined_index, n_b);

    let half_sg = i32(sg_size >> 1u);
    let thread_offset = i32(sg_lane) - half_sg;

    var fx: u32 = 0u;
    var fy: u32 = 0u;
    var done: bool = false;

    for (var iter: u32 = 0u; iter < 32u; iter++) {
        let current_x = xt - ((xt - xb) >> 1) - thread_offset;
        let current_y = yt + ((yb - yt) >> 1) + thread_offset;

        var r: u32 = 0u;
        if (current_x > n_a || current_y < 0) {
            r = 0u;
        } else if (current_y >= n_b || current_x < 1) {
            r = 1u;
        } else {
            // Lex compare (a.key, a.val) <= (b.key, b.val) at positions cx-1 and cy
            let ak = a[u32(current_x - 1)];
            let av = a_values[u32(current_x - 1)];
            let bk = b[u32(current_y)];
            let bv = b_values[u32(current_y)];
            r = select(0u, 1u, cmp_lte_lex(ak, av, bk, bv));
        }

        let prev_r = subgroupShuffleUp(r, 1u);
        let is_boundary = (sg_lane > 0u) && (r != prev_r);
        let ballot = subgroupBallot(is_boundary);
        let first_bit = ballot_find_first(ballot, sg_size);

        let safe_lane = min(first_bit, sg_size - 1u);
        let found_x = subgroupShuffle(u32(current_x), safe_lane);
        let found_y = subgroupShuffle(u32(current_y), safe_lane);

        let val_last = subgroupShuffle(r, sg_size - 1u);
        let cx_mid = i32(subgroupShuffle(u32(current_x), u32(half_sg)));
        let cy_mid = i32(subgroupShuffle(u32(current_y), u32(half_sg)));

        let found = first_bit < sg_size;
        fx = select(fx, found_x, found && !done);
        fy = select(fy, found_y, found && !done);
        done = done || found;

        let go_top = !done && (val_last == 0u);
        let go_bot = !done && (val_last != 0u);
        xt = select(xt, cx_mid, go_top);
        yt = select(yt, cy_mid, go_top);
        xb = select(xb, cx_mid, go_bot);
        yb = select(yb, cy_mid, go_bot);
    }

    if (sg_lane == 0u && valid_k) {
        let out = balanced_adjust(a_length, b_length, diag_u, fx, NV);
        dpi[k] = out.x;
        dpi[k + num_wg + 1u] = out.y;
    }
}
