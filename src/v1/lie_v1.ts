/**
 * V1 (indirect-dispatch) fixpoint executor.
 *
 * Same iteration structure as lie.ts (gdlog LIE::fixpoint_loop), but the
 * whole merge phase — per relation: set_difference(newt, full) → rebuild
 * delta (+index) → disjoint-merge into full (+index rebuild) — is recorded
 * with GPU-resident sizes and submitted without waits. Every relation's
 * (delta count, full count) pair is copied into one counters buffer on GPU,
 * and the host performs ONE readback per iteration to update its mirrors
 * and decide termination. V0 performs ~6 waits + 3 readbacks per relation
 * per iteration here.
 */

import { CtxV1 } from './ctx_v1';
import { Relation, copyContainer, recordBuildIndex } from '../relation';
import { recordSetOpPacked, recordFusedDiffPacked } from './setops_v1';
import { recordBuildIndexMeta, mapSizeV1 } from './relation_v1';
import { RaOpV1, RelationalCopyV1 } from './ra_v1';

export class LIEV1 {
    staticRelations: Relation[] = [];
    updateRelations: Relation[] = [];
    tmpRelations: Relation[] = [];
    raOps: RaOpV1[] = [];

    addRelation(rel: Relation, isStatic: boolean): void {
        (isStatic ? this.staticRelations : this.updateRelations).push(rel);
    }

    addTmpRelation(rel: Relation): void {
        rel.tmpFlag = true;
        this.tmpRelations.push(rel);
    }

    addRa(op: RaOpV1): void {
        this.raOps.push(op);
    }

    async fixpointLoop(ctx: CtxV1, log: (msg: string) => void = console.log): Promise<number> {
        for (const rel of this.updateRelations) {
            await copyContainer(ctx, rel.delta, rel.full, 'lie:init-delta');
        }

        let iteration = 0;
        while (true) {
            for (const op of this.raOps) {
                if (op instanceof RelationalCopyV1 && op.srcVer === 'FULL') {
                    if (!op.copied) {
                        await op.execute(ctx);
                        op.copied = true;
                    }
                } else {
                    await op.execute(ctx);
                }
            }

            // Clean tmp relations. Their consumers' readbacks have already
            // completed (every producing/consuming op ends in a sync point),
            // but defer the destroys to the iteration sync point anyway.
            for (const rel of this.tmpRelations) {
                ctx.deferDestroy(rel.newt.tuples);
                rel.newt.tuples = null;
                rel.newt.count = 0;
            }

            // ---- Merge phase: fully recorded, one readback at the end ----
            const tWall = performance.now();
            const n = this.updateRelations.length;
            const counters = ctx.createU32Buffer(2 * n, 'merge counters');
            // Relations whose new delta/full counts must come from `counters`.
            const pending: Array<{ rel: Relation; idx: number }> = [];
            // Host-decided part of the fixpoint predicate.
            let fixpoint = true;

            for (let i = 0; i < n; i++) {
                const rel = this.updateRelations[i];
                const newt = rel.newt;
                if (!newt.tuples || newt.count === 0) {
                    ctx.deferDestroy(rel.delta.tuples);
                    ctx.deferDestroy(rel.delta.mapKey);
                    ctx.deferDestroy(rel.delta.mapVal);
                    rel.delta.tuples = null;
                    rel.delta.mapKey = null;
                    rel.delta.mapVal = null;
                    rel.delta.count = 0;
                    rel.delta.mapSize = 0;
                    continue;
                }

                const encoder = ctx.device.createCommandEncoder();
                if (!rel.full.tuples || rel.full.count === 0) {
                    // diff == newt (host count known): move newt into delta,
                    // seed full with a copy — all sizes host-side.
                    const count = newt.count;
                    ctx.deferDestroy(rel.delta.tuples);
                    rel.delta.tuples = newt.tuples;
                    rel.delta.count = count;
                    newt.tuples = null;
                    newt.count = 0;
                    if (ctx.joinMode !== 'bs') {
                        recordBuildIndex(ctx, encoder, rel.delta, 'lie:rebuild-delta');
                    }

                    const merged = ctx.createPairsBuffer(count, `${rel.name} full`);
                    encoder.copyBufferToBuffer(rel.delta.tuples!, 0, merged, 0, count * 8);
                    ctx.deferDestroy(rel.full.tuples);
                    rel.full.tuples = merged;
                    rel.full.count = count;
                    if (rel.indexFlag && ctx.joinMode !== 'bs') {
                        recordBuildIndex(ctx, encoder, rel.full, 'lie:index-full');
                    }
                    ctx.submitNoWait(encoder);
                    if (count > 0) fixpoint = false;
                    continue;
                }

                // delta' = newt − full; sizes stay on GPU. ?fused=1 swaps
                // the merge-path set difference for the fused
                // dedup+binary-search kernel (see recordFusedDiffPacked).
                const diff = ctx.fusedMode
                    ? recordFusedDiffPacked(
                        ctx, encoder,
                        newt.tuples, newt.count,
                        rel.full.tuples, rel.full.count,
                        'lie:set-diff')
                    : recordSetOpPacked(
                        ctx, encoder, ctx.setDiff,
                        newt.tuples, newt.count,
                        rel.full.tuples, rel.full.count,
                        newt.count, 'lie:set-diff',
                    );
                ctx.deferDestroy(rel.delta.tuples);
                rel.delta.tuples = diff.pairs;
                rel.delta.count = -1;
                if (ctx.joinMode !== 'bs') {
                    recordBuildIndexMeta(ctx, encoder, rel.delta, diff.outSize, 0, newt.count, 'lie:rebuild-delta');
                }

                // full = full ⊎ delta' (disjoint by construction).
                const capacity = rel.full.count + newt.count;
                const merged = recordSetOpPacked(
                    ctx, encoder, ctx.mergeDisjoint,
                    rel.full.tuples, rel.full.count,
                    diff.pairs, { sizeBuf: diff.outSize, capacity: newt.count },
                    capacity, 'lie:merge-full',
                );
                ctx.deferDestroy(rel.full.tuples);
                rel.full.tuples = merged.pairs;
                rel.full.count = -1;
                if (rel.indexFlag && ctx.joinMode !== 'bs') {
                    recordBuildIndexMeta(ctx, encoder, rel.full, merged.outSize, 0, capacity, 'lie:index-full');
                }

                encoder.copyBufferToBuffer(diff.outSize, 0, counters, i * 8, 4);
                encoder.copyBufferToBuffer(merged.outSize, 0, counters, i * 8 + 4, 4);
                ctx.submitNoWait(encoder);
                ctx.deferDestroy(diff.outSize);
                ctx.deferDestroy(merged.outSize);
                ctx.deferDestroy(newt.tuples);
                newt.tuples = null;
                newt.count = 0;
                pending.push({ rel, idx: i });
            }

            // The iteration's single synchronisation point.
            if (pending.length === 0) {
                // No GPU-resident counts to fetch (typically the final,
                // all-converged iteration) — still need one wait so the
                // deferred destroys are safe to run.
                ctx.stats.waits++;
                await ctx.device.queue.onSubmittedWorkDone();
                ctx.flushDeferred();
            }
            if (pending.length > 0) {
                const values = await ctx.readAtSyncPoint(counters, 2 * n);
                for (const { rel, idx } of pending) {
                    rel.delta.count = values[idx * 2];
                    rel.delta.mapSize = mapSizeV1(rel.delta.count);
                    rel.full.count = values[idx * 2 + 1];
                    if (rel.indexFlag) {
                        rel.full.mapSize = mapSizeV1(rel.full.count);
                    }
                    if (rel.delta.count > 0) fixpoint = false;
                }
            }
            counters.destroy();
            ctx.timer?.addCpuMs('lie:merge-wall', performance.now() - tWall);

            iteration++;
            if ((globalThis as any).LIE_DEBUG) {
                const sizes = this.updateRelations
                    .map(r => `${r.name}=Δ${r.delta.count}/F${r.full.count}`)
                    .join(' ');
                log(`iter ${iteration}: ${sizes}`);
            }
            if (fixpoint) {
                break;
            }
        }
        log(`fixpoint reached after ${iteration} iterations`);
        return iteration;
    }
}
