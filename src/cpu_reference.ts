/**
 * Naive CPU reference implementation of the CSPA rules, for correctness
 * validation of the GPU engine on small inputs (tuple-count comparison per
 * relation, the same check used against gdlog / Souffle on real datasets).
 */

function key(a: number, b: number): string {
    return a + ',' + b;
}

class Rel {
    set = new Set<string>();
    tuples: [number, number][] = [];

    add(a: number, b: number): boolean {
        const k = key(a, b);
        if (this.set.has(k)) return false;
        this.set.add(k);
        this.tuples.push([a, b]);
        return true;
    }

    get size(): number {
        return this.set.size;
    }
}

export interface CpuCounts {
    value_flow: number;
    value_alias: number;
    memory_alias: number;
}

export function cspaCpuReference(rawAssign: Uint32Array, rawDereference: Uint32Array): CpuCounts {
    const assign: [number, number][] = [];
    for (let i = 0; i < rawAssign.length; i += 2) assign.push([rawAssign[i], rawAssign[i + 1]]);
    const deref: [number, number][] = [];
    for (let i = 0; i < rawDereference.length; i += 2) deref.push([rawDereference[i], rawDereference[i + 1]]);

    const vf = new Rel();
    const va = new Rel();
    const ma = new Rel();

    // Init (cspa.cu init_scc copies).
    for (const [a, b] of assign) {
        vf.add(a, b);
        vf.add(a, a);
        vf.add(b, b);
        ma.add(a, a);
        ma.add(b, b);
    }

    // Naive fixpoint over:
    //  VF(x,y) :- VF(x,z), VF(z,y)
    //  VA(x,y) :- VF(z,x), VF(z,y)
    //  VF(x,y) :- Assign(x,z), MA(z,y)
    //  MA(x,w) :- Deref(y,x), VA(y,z), Deref(z,w)
    //  VA(x,y) :- VF(z,x), MA(z,w), VF(w,y)
    let changed = true;
    while (changed) {
        changed = false;
        const vfByFirst = new Map<number, number[]>();
        for (const [a, b] of vf.tuples) {
            let arr = vfByFirst.get(a);
            if (!arr) { arr = []; vfByFirst.set(a, arr); }
            arr.push(b);
        }
        const maByFirst = new Map<number, number[]>();
        for (const [a, b] of ma.tuples) {
            let arr = maByFirst.get(a);
            if (!arr) { arr = []; maByFirst.set(a, arr); }
            arr.push(b);
        }
        const derefByFirst = new Map<number, number[]>();
        for (const [a, b] of deref) {
            let arr = derefByFirst.get(a);
            if (!arr) { arr = []; derefByFirst.set(a, arr); }
            arr.push(b);
        }
        const vaByFirst = new Map<number, number[]>();
        for (const [a, b] of va.tuples) {
            let arr = vaByFirst.get(a);
            if (!arr) { arr = []; vaByFirst.set(a, arr); }
            arr.push(b);
        }

        const newTuples: { rel: Rel; a: number; b: number }[] = [];

        for (const [x, z] of vf.tuples) {
            for (const y of vfByFirst.get(z) ?? []) newTuples.push({ rel: vf, a: x, b: y });
        }
        for (const [z, x] of vf.tuples) {
            for (const y of vfByFirst.get(z) ?? []) newTuples.push({ rel: va, a: x, b: y });
        }
        for (const [x, z] of assign) {
            for (const y of maByFirst.get(z) ?? []) newTuples.push({ rel: vf, a: x, b: y });
        }
        for (const [y, x] of deref) {
            for (const z of vaByFirst.get(y) ?? []) {
                for (const w of derefByFirst.get(z) ?? []) newTuples.push({ rel: ma, a: x, b: w });
            }
        }
        for (const [z, x] of vf.tuples) {
            for (const w of maByFirst.get(z) ?? []) {
                for (const y of vfByFirst.get(w) ?? []) newTuples.push({ rel: va, a: x, b: y });
            }
        }

        for (const t of newTuples) {
            if (t.rel.add(t.a, t.b)) changed = true;
        }
    }

    return { value_flow: vf.size, value_alias: va.size, memory_alias: ma.size };
}
