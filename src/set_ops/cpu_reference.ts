/**
 * CPU reference implementations of set operations with TUPLE-EQUALITY semantics.
 *
 * Input arrays must be sorted lex by (key, value), with no duplicate tuples
 * within either side. Output preserves the same sorted-unique invariant.
 *
 * This matches the modified by-key shader
 * (set_availability_decoupled_lookback_by_key.wgsl) where pA/pB are lex
 * comparisons on (key, value). Use these as oracles when validating the GPU
 * path.
 */

export interface TupleSetResult {
    resultKeys: Uint32Array;
    resultValues: Uint32Array;
}

/** A ∩ B — tuples present in BOTH A and B (tuple-equality). */
export function setIntersectionTupleEq(
    kA: Uint32Array, vA: Uint32Array,
    kB: Uint32Array, vB: Uint32Array,
): TupleSetResult {
    const rk: number[] = [];
    const rv: number[] = [];
    let i = 0, j = 0;
    while (i < kA.length && j < kB.length) {
        if (kA[i] < kB[j] || (kA[i] === kB[j] && vA[i] < vB[j])) {
            i++;
        } else if (kB[j] < kA[i] || (kB[j] === kA[i] && vB[j] < vA[i])) {
            j++;
        } else {
            rk.push(kA[i]); rv.push(vA[i]);
            i++; j++;
        }
    }
    return { resultKeys: new Uint32Array(rk), resultValues: new Uint32Array(rv) };
}

/** A \ B — tuples in A that are NOT in B (tuple-equality). */
export function setDifferenceTupleEq(
    kA: Uint32Array, vA: Uint32Array,
    kB: Uint32Array, vB: Uint32Array,
): TupleSetResult {
    const rk: number[] = [];
    const rv: number[] = [];
    let i = 0, j = 0;
    while (i < kA.length && j < kB.length) {
        if (kA[i] < kB[j] || (kA[i] === kB[j] && vA[i] < vB[j])) {
            rk.push(kA[i]); rv.push(vA[i]);
            i++;
        } else if (kB[j] < kA[i] || (kB[j] === kA[i] && vB[j] < vA[i])) {
            j++;
        } else {
            i++; j++;
        }
    }
    while (i < kA.length) {
        rk.push(kA[i]); rv.push(vA[i]);
        i++;
    }
    return { resultKeys: new Uint32Array(rk), resultValues: new Uint32Array(rv) };
}

/** A ∪ B — tuples in A OR B, deduplicated (tuple-equality). */
export function setUnionTupleEq(
    kA: Uint32Array, vA: Uint32Array,
    kB: Uint32Array, vB: Uint32Array,
): TupleSetResult {
    const rk: number[] = [];
    const rv: number[] = [];
    let i = 0, j = 0;
    while (i < kA.length && j < kB.length) {
        if (kA[i] < kB[j] || (kA[i] === kB[j] && vA[i] < vB[j])) {
            rk.push(kA[i]); rv.push(vA[i]);
            i++;
        } else if (kB[j] < kA[i] || (kB[j] === kA[i] && vB[j] < vA[i])) {
            rk.push(kB[j]); rv.push(vB[j]);
            j++;
        } else {
            rk.push(kA[i]); rv.push(vA[i]);
            i++; j++;
        }
    }
    while (i < kA.length) { rk.push(kA[i]); rv.push(vA[i]); i++; }
    while (j < kB.length) { rk.push(kB[j]); rv.push(vB[j]); j++; }
    return { resultKeys: new Uint32Array(rk), resultValues: new Uint32Array(rv) };
}

/** Compare two tuple sets for exact equality. */
export function tupleSetEquals(
    a: TupleSetResult, b: TupleSetResult,
): { ok: boolean; reason?: string } {
    if (a.resultKeys.length !== b.resultKeys.length) {
        return { ok: false, reason: `length mismatch: ${a.resultKeys.length} vs ${b.resultKeys.length}` };
    }
    for (let i = 0; i < a.resultKeys.length; i++) {
        if (a.resultKeys[i] !== b.resultKeys[i] || a.resultValues[i] !== b.resultValues[i]) {
            return {
                ok: false,
                reason: `tuple mismatch at i=${i}: (${a.resultKeys[i]},${a.resultValues[i]}) vs (${b.resultKeys[i]},${b.resultValues[i]})`,
            };
        }
    }
    return { ok: true };
}

/** Sort a (keys, values) pair of Uint32Arrays in lex order by (key, value). */
export function sortTuplesLex(keys: Uint32Array, values: Uint32Array): TupleSetResult {
    const n = keys.length;
    if (n !== values.length) {
        throw new Error(`sortTuplesLex: length mismatch ${n} vs ${values.length}`);
    }
    const idx = new Array<number>(n);
    for (let i = 0; i < n; i++) idx[i] = i;
    idx.sort((a, b) => {
        if (keys[a] !== keys[b]) return keys[a] - keys[b];
        return values[a] - values[b];
    });
    const rk = new Uint32Array(n);
    const rv = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
        rk[i] = keys[idx[i]];
        rv[i] = values[idx[i]];
    }
    return { resultKeys: rk, resultValues: rv };
}

/** Remove consecutive duplicate tuples from a lex-sorted (keys, values). */
export function dedupLexSorted(keys: Uint32Array, values: Uint32Array): TupleSetResult {
    const n = keys.length;
    if (n === 0) return { resultKeys: new Uint32Array(0), resultValues: new Uint32Array(0) };
    const rk: number[] = [keys[0]];
    const rv: number[] = [values[0]];
    for (let i = 1; i < n; i++) {
        if (keys[i] !== keys[i - 1] || values[i] !== values[i - 1]) {
            rk.push(keys[i]);
            rv.push(values[i]);
        }
    }
    return { resultKeys: new Uint32Array(rk), resultValues: new Uint32Array(rv) };
}
