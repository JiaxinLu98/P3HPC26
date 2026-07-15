/**
 * CSPA driver — direct mapping of gdlog's test/cspa.cu analysis_bench.
 * Relation names, RA-operation registration order, and the init/analysis
 * SCC split match cspa.cu:100-379 one-to-one (cross-references inline).
 *
 * Datalog program (comments from cspa.cu):
 *   ValueFlow(y,x), ValueFlow(x,x), ValueFlow(y,y) :- Assign(y,x)
 *   MemoryAlias(x,x), MemoryAlias(y,y)             :- Assign(y,x)
 *   ValueFlow(x,y)  :- ValueFlow(x,z),  ValueFlow(z,y)
 *   ValueAlias(x,y) :- ValueFlow(z,x),  ValueFlow(z,y)
 *   ValueFlow(x,y)  :- Assign(x,z),     MemoryAlias(z,y)
 *   MemoryAlias(x,w):- Dereference(y,x), ValueAlias(y,z), Dereference(z,w)
 *   ValueAlias(x,y) :- ValueFlow(z,x), MemoryAlias(z,w), ValueFlow(w,y)
 */

import { Ctx } from './ctx';
import { Relation, loadContainer } from './relation';
import { RelationalJoin, RelationalCopy, RelationalACopy } from './ra';
import { LIE } from './lie';

export interface CspaResult {
    initIterations: number;
    analysisIterations: number;
    counts: Record<string, number>;
    initMs: number;
    analysisMs: number;
}

/**
 * Variant engine: the RA-operator + fixpoint-executor classes to run the
 * (variant-independent) CSPA program with. Defaults to the faithful V0
 * classes; V1/V2 supply drop-in replacements with the same construction
 * signatures, so the Datalog program definition below is shared by all
 * variants (the P3 "code divergence" lives in the engine, not the program).
 */
export interface Engine {
    Join: new (
        innerRel: Relation, innerVer: 'FULL' | 'DELTA' | 'NEWT',
        outerRel: Relation, outerVer: 'FULL' | 'DELTA' | 'NEWT',
        outputRel: Relation, proj: any,
    ) => { execute(ctx: any): Promise<void> };
    Copy: new (
        srcRel: Relation, srcVer: 'FULL' | 'DELTA' | 'NEWT',
        destRel: Relation, proj: any,
    ) => { execute(ctx: any): Promise<void> };
    ACopy: new (
        srcRel: Relation, destRel: Relation, proj: any,
    ) => { execute(ctx: any): Promise<void> };
    LIE: new () => {
        addRelation(rel: Relation, isStatic: boolean): void;
        addTmpRelation(rel: Relation): void;
        addRa(op: any): void;
        fixpointLoop(ctx: any, log?: (msg: string) => void): Promise<number>;
    };
}

const V0_ENGINE: Engine = {
    Join: RelationalJoin,
    Copy: RelationalCopy,
    ACopy: RelationalACopy,
    LIE: LIE,
};

/** Reverses column order host-side (cspa.cu:118-124 / 131-137). */
function reversePairs(data: Uint32Array): Uint32Array {
    const out = new Uint32Array(data.length);
    for (let i = 0; i < data.length / 2; i++) {
        out[i * 2] = data[i * 2 + 1];
        out[i * 2 + 1] = data[i * 2];
    }
    return out;
}

/** load_relation equivalent: upload host tuples into rel.full
 *  (sort + dedup + index). */
async function loadRelation(
    ctx: Ctx,
    rel: Relation,
    hostPairs: Uint32Array | null,
    rows: number,
): Promise<void> {
    if (!hostPairs || rows === 0) {
        return;
    }
    // gdlog EMPTY_HASH_ENTRY sentinel constraint (see build_index.wgsl).
    const pairs = ctx.createPairsBuffer(rows, `${rel.name} full raw`);
    ctx.device.queue.writeBuffer(pairs, 0, hostPairs.buffer as ArrayBuffer, hostPairs.byteOffset, rows * 8);
    // bs join mode never probes an index — skip building them at load too.
    await loadContainer(ctx, rel.full, pairs, rows, false, ctx.joinMode !== 'bs', {
        sort: 'load:sort', dedup: 'load:unique', index: 'load:index',
    });
}

export async function analysisBench(
    ctx: Ctx,
    rawAssign: Uint32Array,
    rawDereference: Uint32Array,
    log: (msg: string) => void = console.log,
    engine: Engine = V0_ENGINE,
): Promise<CspaResult> {
    const assignCounts = rawAssign.length / 2;
    const dereferenceCounts = rawDereference.length / 2;
    log(`Input assign rows: ${assignCounts}`);
    log(`Input dereference rows: ${dereferenceCounts}`);

    const rawReverseAssign = reversePairs(rawAssign);
    const rawReverseDereference = reversePairs(rawDereference);

    // ---- Input relations (cspa.cu:141-152) ----
    const assign_2__2_1 = new Relation('assign_2__2_1');
    await loadRelation(ctx, assign_2__2_1, rawReverseAssign, assignCounts);
    const dereference_2__1_2 = new Relation('dereference_2__1_2');
    await loadRelation(ctx, dereference_2__1_2, rawDereference, dereferenceCounts);
    const dereference_2__2_1 = new Relation('dereference_2__2_1');
    await loadRelation(ctx, dereference_2__2_1, rawReverseDereference, dereferenceCounts);

    // ---- SCC init (cspa.cu:158-215) ----
    const value_flow_2__1_2 = new Relation('value_flow_2__1_2');
    const value_flow_2__2_1 = new Relation('value_flow_2__2_1');
    const memory_alias_2__1_2 = new Relation('memory_alias_2__1_2');
    const memory_alias_2__2_1 = new Relation('memory_alias_2__2_1');

    const initStart = performance.now();
    const initScc = new engine.LIE();
    initScc.addRelation(value_flow_2__1_2, false);
    initScc.addRelation(value_flow_2__2_1, false);
    initScc.addRelation(memory_alias_2__1_2, false);
    initScc.addRelation(memory_alias_2__2_1, false);
    initScc.addRelation(assign_2__2_1, true);

    initScc.addRa(new engine.Copy(assign_2__2_1, 'FULL', value_flow_2__1_2, 'cp_1'));
    initScc.addRa(new engine.Copy(assign_2__2_1, 'FULL', value_flow_2__1_2, 'cp_2'));
    initScc.addRa(new engine.Copy(assign_2__2_1, 'FULL', value_flow_2__1_2, 'cp_1_2'));
    initScc.addRa(new engine.Copy(assign_2__2_1, 'FULL', memory_alias_2__1_2, 'cp_1'));
    initScc.addRa(new engine.Copy(assign_2__2_1, 'FULL', memory_alias_2__1_2, 'cp_2'));
    initScc.addRa(new engine.Copy(value_flow_2__1_2, 'DELTA', value_flow_2__2_1, 'cp_1_2'));
    initScc.addRa(new engine.Copy(memory_alias_2__1_2, 'DELTA', memory_alias_2__2_1, 'cp_1_2'));
    const initIterations = await initScc.fixpointLoop(ctx, log);
    const initMs = performance.now() - initStart;
    log(`init scc time: ${initMs.toFixed(1)} ms`);

    // ---- SCC analysis (cspa.cu:226-361) ----
    // NOTE: cspa.cu also creates value_flow_forward_2__{1_2,2_1} (lines
    // 227-233) but never registers them with the LIE — dead code, omitted.
    const value_alias_2__1_2 = new Relation('value_alias_2__1_2');
    value_alias_2__1_2.indexFlag = false;
    const tmp_rel_def = new Relation('tmp_rel_def');
    tmp_rel_def.indexFlag = false;
    const tmp_rel_ma1 = new Relation('tmp_rel_ma1');
    tmp_rel_ma1.indexFlag = false;
    const tmp_rel_ma2 = new Relation('tmp_rel_ma2');
    tmp_rel_ma2.indexFlag = false;

    const analysisScc = new engine.LIE();
    analysisScc.addRelation(assign_2__2_1, true);
    analysisScc.addRelation(dereference_2__1_2, true);
    analysisScc.addRelation(dereference_2__2_1, true);
    analysisScc.addRelation(value_flow_2__1_2, false);
    analysisScc.addRelation(value_flow_2__2_1, false);
    analysisScc.addRelation(memory_alias_2__1_2, false);
    analysisScc.addRelation(memory_alias_2__2_1, false);
    analysisScc.addRelation(value_alias_2__1_2, false);
    // join order matters for temp! (cspa.cu:265-268)
    analysisScc.addTmpRelation(tmp_rel_def);
    analysisScc.addTmpRelation(tmp_rel_ma1);
    analysisScc.addTmpRelation(tmp_rel_ma2);

    // join_vf_vfvf: ValueFlow(x,y) :- ValueFlow(x,z), ValueFlow(z,y).
    analysisScc.addRa(new engine.Join(value_flow_2__1_2, 'FULL', value_flow_2__2_1, 'DELTA', value_flow_2__1_2, 'join_10_11'));
    analysisScc.addRa(new engine.Join(value_flow_2__2_1, 'FULL', value_flow_2__1_2, 'DELTA', value_flow_2__1_2, 'join_01_11'));
    // join_va_vf_vf: ValueAlias(x,y) :- ValueFlow(z,x), ValueFlow(z,y).
    analysisScc.addRa(new engine.Join(value_flow_2__1_2, 'FULL', value_flow_2__1_2, 'DELTA', value_alias_2__1_2, 'join_01_11'));
    analysisScc.addRa(new engine.Join(value_flow_2__1_2, 'FULL', value_flow_2__1_2, 'DELTA', value_alias_2__1_2, 'join_10_11'));
    // join_vf_am: ValueFlow(x,y) :- Assign(x,z), MemoryAlias(z,y).
    analysisScc.addRa(new engine.Join(assign_2__2_1, 'FULL', memory_alias_2__1_2, 'DELTA', value_flow_2__1_2, 'join_01_11'));
    // tmp_rel_def(z,x) :- Dereference(y,x), ValueAlias(y,z)
    analysisScc.addRa(new engine.Join(dereference_2__1_2, 'FULL', value_alias_2__1_2, 'DELTA', tmp_rel_def, 'join_10_11'));
    // join_ma_d_tmp: MemoryAlias(x,w) :- Dereference(z,w), tmp_rel_def(z,x)
    analysisScc.addRa(new engine.Join(dereference_2__1_2, 'FULL', tmp_rel_def, 'NEWT', memory_alias_2__1_2, 'join_10_11'));
    // ValueAlias(x,y) :- ValueFlow(z,x), MemoryAlias(z,w), ValueFlow(w,y).
    analysisScc.addRa(new engine.Join(memory_alias_2__1_2, 'FULL', value_flow_2__1_2, 'DELTA', tmp_rel_ma1, 'join_01_11'));
    analysisScc.addRa(new engine.Join(value_flow_2__1_2, 'FULL', memory_alias_2__1_2, 'DELTA', tmp_rel_ma1, 'join_10_11'));
    analysisScc.addRa(new engine.Join(value_flow_2__1_2, 'FULL', tmp_rel_ma1, 'NEWT', value_alias_2__1_2, 'join_10_11'));
    analysisScc.addRa(new engine.Join(memory_alias_2__2_1, 'FULL', value_flow_2__1_2, 'DELTA', tmp_rel_ma2, 'join_01_11'));
    analysisScc.addRa(new engine.Join(value_flow_2__1_2, 'FULL', tmp_rel_ma2, 'NEWT', value_alias_2__1_2, 'join_01_11'));
    // Maintain the reversed column-order copies.
    analysisScc.addRa(new engine.ACopy(value_flow_2__1_2, value_flow_2__2_1, 'cp_1_2'));
    analysisScc.addRa(new engine.ACopy(memory_alias_2__1_2, memory_alias_2__2_1, 'cp_1_2'));

    const analysisStart = performance.now();
    const analysisIterations = await analysisScc.fixpointLoop(ctx, log);
    const analysisMs = performance.now() - analysisStart;
    log(`analysis scc time: ${analysisMs.toFixed(1)} ms`);

    const counts: Record<string, number> = {};
    for (const rel of [
        assign_2__2_1, dereference_2__1_2, value_flow_2__1_2, value_flow_2__2_1,
        memory_alias_2__1_2, memory_alias_2__2_1, value_alias_2__1_2,
    ]) {
        counts[rel.name] = rel.full.count;
        log(`${rel.name} full size: ${rel.full.count}`);
    }

    return { initIterations, analysisIterations, counts, initMs, analysisMs };
}
