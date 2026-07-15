/**
 * V2 (batched readback + double buffering) fixpoint executor.
 *
 * The iteration records EVERYTHING — all RA ops (V2 ops have no per-op
 * readbacks except the tmp-consumer outer counts) and the whole merge
 * phase — and synchronises ONCE at the end: a single counters readback
 * with every relation's (delta, full, newt) counts plus the overflow
 * flags. That readback drives termination, host mirrors, and the
 * capacity policy for the next iteration.
 *
 * Double buffering: newt and full live in persistent per-relation
 * ping-pong pairs, delta in a persistent buffer, and all set-ops share
 * one split-form scratch — recording an iteration allocates only
 * uniform-sized objects, so the CPU-ahead window cannot pile up
 * pool-sized transients. Capacities are (re)sized ONLY at iteration
 * boundaries (quiescent after the counters readback); mid-iteration
 * bursts beyond a capacity raise the GPU overflow flags and abort.
 *
 * Semantic note vs V0/lie.cu: relations whose newt is empty still run the
 * merge chain (set_difference of an empty set, disjoint merge with an
 * empty delta, index rebuild over unchanged full) because the host cannot
 * see the emptiness without a sync. Results identical; the cost is
 * convergence-tail GPU work — part of the V2 trade-off story.
 */

import { CtxV2 } from './ctx_v2';
import { Relation, copyContainer } from '../relation';
import { recordBuildIndexMeta, mapSizeV1 } from '../v1/relation_v1';
import { recordSetOpPackedV2 } from './setops_v2';
import { RaOpV2, RelationalCopyV2, RelationalACopyV2 } from './ra_v2';

export class LIEV2 {
    staticRelations: Relation[] = [];
    updateRelations: Relation[] = [];
    tmpRelations: Relation[] = [];
    raOps: RaOpV2[] = [];

    addRelation(rel: Relation, isStatic: boolean): void {
        (isStatic ? this.staticRelations : this.updateRelations).push(rel);
    }

    addTmpRelation(rel: Relation): void {
        rel.tmpFlag = true;
        this.tmpRelations.push(rel);
    }

    addRa(op: RaOpV2): void {
        this.raOps.push(op);
    }

    /** Iteration-boundary capacity management (quiescent GPU). Grows the
     *  policy caps, (re)allocates the persistent double buffers, and sizes
     *  the shared set-op scratch for the worst case of the next iteration. */
    private ensureCapacities(ctx: CtxV2): void {
        // ACopy destinations must fit their source's dedup output.
        for (const op of this.raOps) {
            if (op instanceof RelationalACopyV2) {
                const srcSt = ctx.state(op.srcRel);
                const dstSt = ctx.state(op.destRel);
                dstSt.newtCap = Math.max(dstSt.newtCap, srcSt.newtCap);
            }
        }

        let capMax = 1, fullMax = 1, outMax = 1;
        // Tmp relations share one arena (disjoint lifetimes; queue-ordered).
        const tmpCapMax = this.tmpRelations.length
            ? Math.max(...this.tmpRelations.map(r => ctx.state(r).newtCap))
            : 0;
        if (tmpCapMax > 0) {
            ctx.ensureTmpArena(tmpCapMax);
        }
        for (const rel of [...this.updateRelations, ...this.tmpRelations]) {
            const st = ctx.state(rel);

            if (rel.tmpFlag) {
                st.newtBufs = [ctx.tmpArena];
                st.newtBufCap = ctx.tmpArenaCap;
                capMax = Math.max(capMax, st.newtBufCap);
                continue;
            }
            if (!st.newtBufs || st.newtBufCap < st.newtCap) {
                // Newt content is dead at boundaries — free realloc.
                st.newtBufs?.forEach(b => b.destroy());
                st.newtBufs = [
                    ctx.createPairsBuffer(st.newtCap, `${rel.name} newt[0]`),
                    ctx.createPairsBuffer(st.newtCap, `${rel.name} newt[1]`),
                ];
                st.newtBufCap = st.newtCap;
                st.newtCur = 0;
            }

            // Delta: live content (this iteration's joins read it) — copy on
            // grow / adopt the copyContainer seed (which may exceed the
            // policy cap, e.g. the analysis LIE seeds delta = VF full).
            const seeded = !!rel.delta.tuples && rel.delta.tuples !== st.deltaBuf;
            const deltaNeed = Math.max(st.newtCap, seeded ? rel.delta.count : 0);
            if (!st.deltaBuf || st.deltaBufCap < deltaNeed) {
                const nu = ctx.createPairsBuffer(deltaNeed, `${rel.name} delta`);
                if (rel.delta.tuples && rel.delta.count > 0) {
                    const enc = ctx.device.createCommandEncoder();
                    enc.copyBufferToBuffer(rel.delta.tuples, 0, nu, 0, rel.delta.count * 8);
                    ctx.submitNoWait(enc);
                }
                if (seeded) {
                    ctx.deferDestroy(rel.delta.tuples);
                }
                st.deltaBuf?.destroy();
                st.deltaBuf = nu;
                st.deltaBufCap = deltaNeed;
                rel.delta.tuples = nu;
            } else if (seeded) {
                if (rel.delta.count > 0) {
                    const enc = ctx.device.createCommandEncoder();
                    enc.copyBufferToBuffer(rel.delta.tuples!, 0, st.deltaBuf, 0, rel.delta.count * 8);
                    ctx.submitNoWait(enc);
                }
                ctx.deferDestroy(rel.delta.tuples);
                rel.delta.tuples = st.deltaBuf;
            }

            // Full ping-pong: the merge TARGET (inactive slot) needs
            // full.count + newtCap. Allocate with GROWTH headroom (×1.3) so
            // the realloc — whose create-time zero-fill is real GPU work
            // hidden from the timestamped passes and paid inside the next
            // sync drain — fires every few iterations, not every iteration.
            // (An earlier per-iteration active-slot shrink pass was removed
            // for the same reason: at the calibrated ~4.6 GB working set,
            // alloc+copy churn costs more than the memory it returns.)
            if (!st.fullBufs) {
                st.fullBufs = [
                    ctx.createPairsBuffer(1, `${rel.name} full[0]`),
                    ctx.createPairsBuffer(1, `${rel.name} full[1]`),
                ];
                st.fullBufCaps = [1, 1];
                st.fullCur = 0;
            }
            // Sound headroom: |delta'| <= |newt| <= newtCap. (A tighter
            // 4×last-delta heuristic was tried and burst in growth phases —
            // deltas are NOT smooth across iterations in CSPA.)
            const need = rel.full.count + st.newtCap;
            const inactive = 1 - st.fullCur;
            if (st.fullBufCaps[inactive] < need) {
                st.fullBufs[inactive].destroy();
                const cap = Math.ceil(need * 1.3);
                st.fullBufs[inactive] = ctx.createPairsBuffer(cap, `${rel.name} full[${inactive}]`);
                st.fullBufCaps[inactive] = cap;
            }

            capMax = Math.max(capMax, st.newtBufCap);
            fullMax = Math.max(fullMax, rel.full.count);
            outMax = Math.max(outMax, need);
        }
        // A-side must also cover dedupPool (the union decomposition's
        // set-difference reads it as operand A).
        ctx.ensureSetopScratch(
            Math.max(capMax, fullMax, ctx.poolRows),
            Math.max(ctx.poolRows, capMax),
            Math.max(outMax, capMax, ctx.poolRows),
        );
    }

    async fixpointLoop(ctx: CtxV2, log: (msg: string) => void = console.log): Promise<number> {
        const zero = new Uint32Array([0]);
        for (const rel of [...this.updateRelations, ...this.tmpRelations]) {
            ctx.state(rel); // ensure count buffers exist before recording
        }
        for (const rel of this.updateRelations) {
            // copyContainer frees the destination container — detach our
            // persistent delta buffer first (the seed content is adopted
            // back into it by ensureCapacities).
            const st = ctx.state(rel);
            if (rel.delta.tuples === st.deltaBuf) {
                rel.delta.tuples = null;
            }
            await copyContainer(ctx, rel.delta, rel.full, 'lie:init-delta');
        }

        let iteration = 0;
        while (true) {
            const tEnsure = performance.now();
            this.ensureCapacities(ctx);
            ctx.timer?.addCpuMs('lie:ensure-wall', performance.now() - tEnsure);

            for (const op of this.raOps) {
                if (op instanceof RelationalCopyV2 && op.srcVer === 'FULL') {
                    if (!op.copied) {
                        await op.execute(ctx);
                        op.copied = true;
                    }
                } else {
                    await op.execute(ctx);
                }
            }

            // Tmp cleanup: persistent buffers, so only the container pointer
            // and the GPU count are reset (queue-ordered after the already-
            // submitted consumer work).
            for (const rel of this.tmpRelations) {
                const st = ctx.state(rel);
                rel.newt.tuples = null;
                rel.newt.count = 0;
                ctx.device.queue.writeBuffer(st.newtCountBuf, 0, zero);
            }

            // ---- Merge phase: recorded per relation, zero readbacks ----
            const tWall = performance.now();
            const n = this.updateRelations.length;
            const counters = ctx.createU32Buffer(3 * n + 1, 'merge counters');

            for (let i = 0; i < n; i++) {
                const rel = this.updateRelations[i];
                const st = ctx.state(rel);
                const newtBuf = rel.newt.tuples ?? ctx.emptyPairs;
                const newtCap = rel.newt.tuples ? st.newtBufCap : 1;
                const fullBuf = rel.full.tuples ?? ctx.emptyPairs;
                const fullCount = rel.full.tuples ? rel.full.count : 0;
                const encoder = ctx.device.createCommandEncoder();

                // delta' = newt − full into the persistent delta buffer
                // (safe: |diff| <= |newt| <= newtCap <= deltaBufCap).
                const diff = recordSetOpPackedV2(
                    ctx, encoder, ctx.setDiff,
                    newtBuf, { sizeBuf: st.newtCountBuf, capacity: newtCap },
                    fullBuf, fullCount,
                    st.deltaBuf!, st.deltaBufCap, 'lie:set-diff',
                );
                rel.delta.tuples = st.deltaBuf!;
                rel.delta.count = -1;
                // V2 optimisation (documented deviation): the delta index is
                // never probed in CSPA (every join inner is FULL), so the
                // faithful per-iteration delta index rebuild is dead work —
                // skipping it saves mapSize(newtCap) allocations + kernels.

                // full = full ⊎ delta' into the inactive full buffer
                // (safe: fullCount + newtCap <= inactive capacity).
                const inactive = 1 - st.fullCur;
                // The merge target was sized fullCount + tight delta room at
                // the boundary; the guard clamps + flags a delta burst past
                // it (memory-safe; the run aborts at the sync point).
                const mergeCap = Math.min(st.fullBufCaps[inactive],
                    ctx.setopScratch.outCap);
                const merged = recordSetOpPackedV2(
                    ctx, encoder, ctx.mergeDisjoint,
                    fullBuf, fullCount,
                    st.deltaBuf!, { sizeBuf: diff.outSize, capacity: st.newtCap },
                    st.fullBufs![inactive], mergeCap, 'lie:merge-full',
                    { guardCap: mergeCap },
                );
                st.fullCur = inactive;
                rel.full.tuples = st.fullBufs![inactive];
                rel.full.count = -1;
                if (rel.indexFlag && ctx.joinMode !== 'bs') {
                    recordBuildIndexMeta(ctx, encoder, rel.full, merged.outSize, 0,
                        fullCount + st.newtCap, 'lie:index-full');
                }

                encoder.copyBufferToBuffer(diff.outSize, 0, counters, i * 12, 4);
                encoder.copyBufferToBuffer(merged.outSize, 0, counters, i * 12 + 4, 4);
                encoder.copyBufferToBuffer(st.newtCountBuf, 0, counters, i * 12 + 8, 4);
                ctx.submitNoWait(encoder);

                ctx.deferDestroy(diff.outSize);
                ctx.deferDestroy(merged.outSize);
                // Everything deferred so far has its last use submitted —
                // destroying now lets the implementation release VRAM as the
                // GPU passes each command buffer instead of piling all of an
                // iteration's transients (index maps!) up to the sync point.
                ctx.flushDeferred();
                rel.newt.tuples = null; // persistent buffer, pointer-only reset
            }
            {
                const encoder = ctx.device.createCommandEncoder();
                encoder.copyBufferToBuffer(ctx.flagsBuf, 0, counters, 3 * n * 4, 4);
                ctx.submitNoWait(encoder);
            }

            // ---- The iteration's single synchronisation point ----
            const values = await ctx.readAtSyncPoint(counters, 3 * n + 1);
            counters.destroy();
            const flags = values[3 * n];
            if (flags !== 0) {
                throw new Error(
                    `V2 capacity overflow (flags=${flags}: 1=join pool, 2=newt union, 4=tmp append) ` +
                    `— increase poolRows / newt capacity policy`);
            }
            let fixpoint = true;
            for (let i = 0; i < n; i++) {
                const rel = this.updateRelations[i];
                const st = ctx.state(rel);
                rel.delta.count = values[i * 3];
                st.lastDelta = rel.delta.count;
                rel.delta.mapSize = mapSizeV1(rel.delta.count);
                rel.full.count = values[i * 3 + 1];
                if (rel.indexFlag) {
                    rel.full.mapSize = mapSizeV1(rel.full.count);
                }
                const newtCount = values[i * 3 + 2];
                rel.newt.count = 0;
                if (newtCount > st.newtCap * 0.8) {
                    st.newtCap = Math.ceil(newtCount * 1.25);
                }
                ctx.device.queue.writeBuffer(st.newtCountBuf, 0, zero);
                if (rel.delta.count > 0) fixpoint = false;
            }
            ctx.device.queue.writeBuffer(ctx.flagsBuf, 0, zero);
            ctx.timer?.addCpuMs('lie:merge-wall', performance.now() - tWall);

            iteration++;
            if ((globalThis as any).LIE_DEBUG) {
                const sizes = this.updateRelations
                    .map((r, i) => `${r.name}=Δ${r.delta.count}/F${r.full.count}/N${values[i * 3 + 2]}`)
                    .join(' ');
                log(`iter ${iteration}: ${sizes} | mem=${(ctx.trackedBytes / 1e9).toFixed(2)}GB peak=${(ctx.peakTrackedBytes / 1e9).toFixed(2)}GB`);
            }
            if (fixpoint) {
                break;
            }
        }
        log(`fixpoint reached after ${iteration} iterations`);
        return iteration;
    }
}
