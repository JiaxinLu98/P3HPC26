/**
 * LIE — the fixpoint executor. Faithful port of gdlog's LIE::fixpoint_loop
 * (lie.cu:26-210), including the faithful-version control-flow discipline:
 * per-iteration host readbacks of every relation's delta size (the WebGPU
 * analogue of gdlog's host-side loop control).
 *
 * Per iteration:
 *   1. run all RA ops in registration order (FULL-source copies run once);
 *   2. clear tmp relations' newt;
 *   3. for each updated relation:
 *        delta' = newt − full          (thrust::set_difference)
 *        full   = full ⊎ delta'        (flush_delta: disjoint merge + index)
 *   4. fixpoint reached when every delta' is empty.
 */

import { Ctx } from './ctx';
import { Relation, freeContainer, loadContainer, copyContainer, recordBuildIndex } from './relation';
import { setDifferencePacked, mergeDisjointPacked } from './setops_packed';
import { RaOp, RelationalCopy } from './ra';

export class LIE {
    staticRelations: Relation[] = [];
    updateRelations: Relation[] = [];
    tmpRelations: Relation[] = [];
    raOps: RaOp[] = [];

    addRelation(rel: Relation, isStatic: boolean): void {
        (isStatic ? this.staticRelations : this.updateRelations).push(rel);
    }

    addTmpRelation(rel: Relation): void {
        rel.tmpFlag = true;
        this.tmpRelations.push(rel);
    }

    addRa(op: RaOp): void {
        this.raOps.push(op);
    }

    async fixpointLoop(ctx: Ctx, log: (msg: string) => void = console.log): Promise<number> {
        // Init: delta starts as a copy of full (lie.cu:49-59).
        for (const rel of this.updateRelations) {
            await copyContainer(ctx, rel.delta, rel.full, 'lie:init-delta');
        }

        let iteration = 0;
        while (true) {
            for (const op of this.raOps) {
                if (op instanceof RelationalCopy && op.srcVer === 'FULL') {
                    if (!op.copied) {
                        await op.execute(ctx);
                        op.copied = true;
                    }
                } else {
                    await op.execute(ctx);
                }
            }

            // Clean tmp relations (lie.cu:85-87).
            for (const rel of this.tmpRelations) {
                freeContainer(rel.newt);
            }

            // Merge phase (lie.cu:92-199).
            let fixpoint = true;
            for (const rel of this.updateRelations) {
                if (!rel.newt.tuples || rel.newt.count === 0) {
                    freeContainer(rel.delta);
                    continue;
                }

                // delta' = newt − full (thrust::set_difference, lie.cu:131).
                // newt is sorted+deduped by the RA merge path.
                let diff;
                if (!rel.full.tuples || rel.full.count === 0) {
                    diff = { pairs: rel.newt.tuples, count: rel.newt.count };
                    rel.newt.tuples = null; // ownership moved
                    rel.newt.count = 0;
                } else {
                    diff = await setDifferencePacked(
                        ctx, rel.newt.tuples, rel.newt.count,
                        rel.full.tuples, rel.full.count, 'lie:set-diff',
                    );
                }
                if (diff.count > 0) {
                    fixpoint = false;
                }
                freeContainer(rel.newt);

                // Rebuild delta from the difference (sorted, deduped) and
                // index it (lie.cu:165-174).
                await loadContainer(ctx, rel.delta, diff.pairs, diff.count, true, true, {
                    sort: 'lie:rebuild-delta', dedup: 'lie:rebuild-delta', index: 'lie:rebuild-delta',
                });

                // flush_delta: full = full ⊎ delta (relation.cu:405-521).
                if (rel.delta.count > 0) {
                    if (!rel.full.tuples || rel.full.count === 0) {
                        const tCpu = performance.now();
                        const merged = ctx.createPairsBuffer(rel.delta.count, `${rel.name} full`);
                        const enc = ctx.device.createCommandEncoder();
                        enc.copyBufferToBuffer(rel.delta.tuples!, 0, merged, 0, rel.delta.count * 8);
                        await ctx.submitAndWait(enc);
                        ctx.timer?.addCpuMs('lie:merge-full', performance.now() - tCpu);
                        rel.full.tuples?.destroy();
                        rel.full.tuples = merged;
                        rel.full.count = rel.delta.count;
                    } else {
                        const merged = await mergeDisjointPacked(
                            ctx, rel.full.tuples, rel.full.count,
                            rel.delta.tuples!, rel.delta.count, 'lie:merge-full',
                        );
                        rel.full.tuples.destroy();
                        rel.full.tuples = merged.pairs;
                        rel.full.count = merged.count;
                    }
                    // reload_full_temp: rebuild full's index (relation.cu:516-520).
                    if (rel.indexFlag) {
                        const tCpu = performance.now();
                        const enc = ctx.device.createCommandEncoder();
                        recordBuildIndex(ctx, enc, rel.full, 'lie:index-full');
                        await ctx.submitAndWait(enc);
                        ctx.timer?.addCpuMs('lie:index-full', performance.now() - tCpu);
                    }
                }
            }

            iteration++;
            // Per-iteration debug record (used for the httpd OOM investigation
            // and V0-vs-V1 divergence bisection):
            if ((globalThis as any).LIE_DEBUG) {
                const sizes = this.updateRelations
                    .map(r => `${r.name}=Δ${r.delta.count}/F${r.full.count}`)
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
