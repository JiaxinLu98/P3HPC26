/**
 * PerfTimer — three-layer timing utility for the TC pipeline.
 *
 * Layer 1 (E2E wall time): caller uses performance.now() directly around the whole fixpoint.
 * Layer 2 (per-module CPU wall time): caller brackets each module call:
 *   const t0 = performance.now();
 *   await module.call(...);
 *   timer.addCpuMs('stageName', performance.now() - t0);
 * Layer 3 (per-kernel GPU time): module passes the timer into each compute pass:
 *   const pass = encoder.beginComputePass(timer.beginPass('stageName'));
 *
 * Between runs, call timer.flushGpu() to resolve/read timestamps and accumulate
 * into per-stage totals. Call timer.reset() to discard all accumulators.
 */
export class PerfTimer {
    private device: GPUDevice;
    private supported: boolean;
    private querySet: GPUQuerySet | null = null;
    private resolveBuffer: GPUBuffer | null = null;
    private readBuffer: GPUBuffer | null = null;
    private capacity: number;

    private cursor: number = 0;
    private ledger: Array<{ stage: string; beginIdx: number; endIdx: number }> = [];
    private capacityWarned: boolean = false;

    private cpuMs: Map<string, number> = new Map();
    private gpuMs: Map<string, number> = new Map();
    private cpuCalls: Map<string, number> = new Map();
    private gpuCalls: Map<string, number> = new Map();

    constructor(device: GPUDevice, capacity: number = 4096) {
        this.device = device;
        // WebGPU's `maxQueryCount` is hardware-enforced at 4096 on this adapter
        // (and many others). Clamp to that ceiling. To handle longer runs that
        // would exceed 4096 timestamps, callers should rely on `needsFlush()`
        // between batches — its default budget is sized to leave headroom for
        // one set-ops batch (~600 slots).
        this.capacity = Math.min(capacity, 4096);
        this.supported = device.features.has('timestamp-query');
        if (!this.supported) {
            console.warn('PerfTimer: timestamp-query not supported — GPU kernel times will be 0.');
            return;
        }
        this.querySet = device.createQuerySet({
            label: 'PerfTimer query set',
            type: 'timestamp',
            count: this.capacity,
        });
        this.resolveBuffer = device.createBuffer({
            label: 'PerfTimer resolve buffer',
            size: capacity * 8,
            usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        this.readBuffer = device.createBuffer({
            label: 'PerfTimer read buffer',
            size: capacity * 8,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
    }

    /** Returns a pass descriptor that records begin/end GPU timestamps for `stage`. */
    beginPass(stage: string): GPUComputePassDescriptor {
        if (!this.supported || !this.querySet) return {};
        if (this.cursor + 2 > this.capacity) {
            if (!this.capacityWarned) {
                console.warn(`PerfTimer: capacity ${this.capacity} exhausted; further timestamps dropped for this run.`);
                this.capacityWarned = true;
            }
            return {};
        }
        const beginIdx = this.cursor++;
        const endIdx = this.cursor++;
        this.ledger.push({ stage, beginIdx, endIdx });
        return {
            timestampWrites: {
                querySet: this.querySet,
                beginningOfPassWriteIndex: beginIdx,
                endOfPassWriteIndex: endIdx,
            },
        };
    }

    /** Accumulate `ms` into the CPU total for `stage`. */
    addCpuMs(stage: string, ms: number): void {
        this.cpuMs.set(stage, (this.cpuMs.get(stage) ?? 0) + ms);
        this.cpuCalls.set(stage, (this.cpuCalls.get(stage) ?? 0) + 1);
    }

    /**
     * Resolves + reads back all GPU timestamps recorded since the last flush and
     * accumulates the durations into per-stage GPU totals. Safe to call with an
     * empty ledger (no-op). Must await device work completion internally.
     */
    async flushGpu(): Promise<void> {
        if (!this.supported || !this.querySet || !this.resolveBuffer || !this.readBuffer) {
            this.cursor = 0;
            this.ledger = [];
            this.capacityWarned = false;
            return;
        }
        if (this.cursor === 0) {
            this.capacityWarned = false;
            return;
        }

        const used = this.cursor;
        const ce = this.device.createCommandEncoder({ label: 'PerfTimer flush encoder' });
        ce.resolveQuerySet(this.querySet, 0, used, this.resolveBuffer, 0);
        ce.copyBufferToBuffer(this.resolveBuffer, 0, this.readBuffer, 0, used * 8);
        this.device.queue.submit([ce.finish()]);

        await this.readBuffer.mapAsync(GPUMapMode.READ, 0, used * 8);
        const mapped = this.readBuffer.getMappedRange(0, used * 8);
        const raw = new BigUint64Array(mapped.slice(0));
        this.readBuffer.unmap();

        for (const { stage, beginIdx, endIdx } of this.ledger) {
            const ns = Number(raw[endIdx] - raw[beginIdx]);
            this.gpuMs.set(stage, (this.gpuMs.get(stage) ?? 0) + ns / 1e6);
            this.gpuCalls.set(stage, (this.gpuCalls.get(stage) ?? 0) + 1);
        }

        this.cursor = 0;
        this.ledger = [];
        this.capacityWarned = false;
    }

    /** Clears all CPU/GPU accumulators and the GPU cursor/ledger. */
    reset(): void {
        this.cursor = 0;
        this.ledger = [];
        this.cpuMs.clear();
        this.gpuMs.clear();
        this.cpuCalls.clear();
        this.gpuCalls.clear();
        this.capacityWarned = false;
    }

    /** Divide all accumulated CPU/GPU totals by `divisor` (e.g. average over N runs). */
    scale(divisor: number): void {
        if (divisor === 0) return;
        for (const [k, v] of this.cpuMs) this.cpuMs.set(k, v / divisor);
        for (const [k, v] of this.gpuMs) this.gpuMs.set(k, v / divisor);
    }

    /** Returns true if fewer than `budget` slot pairs remain before capacity.
     *  Default is sized for set-ops batches of 10 (~30 stage-calls/iter ×
     *  2 slots × 10 iters = 600 slots = 300 pairs); pass a larger budget
     *  if you batch more aggressively. */
    needsFlush(budget: number = 400): boolean {
        return this.cursor + budget * 2 > this.capacity;
    }

    /**
     * Snapshot the current cursor / ledger state. Pair with `restore()` to
     * roll back ledger entries added by `beginPass(...)` calls that turn out
     * to be "dead" — e.g. a speculative encoder that was built but never
     * submitted. Without rollback, `flushGpu()` would read unwritten slots
     * and accumulate garbage into the gpu totals.
     */
    snapshot(): { cursor: number; ledgerLen: number } {
        return { cursor: this.cursor, ledgerLen: this.ledger.length };
    }

    restore(snap: { cursor: number; ledgerLen: number }): void {
        this.cursor = snap.cursor;
        this.ledger.length = snap.ledgerLen;
    }

    /** Sum of CPU ms and GPU ms across all recorded stages. */
    totals(): { cpu: number; gpu: number } {
        let cpu = 0, gpu = 0;
        for (const v of this.cpuMs.values()) cpu += v;
        for (const v of this.gpuMs.values()) gpu += v;
        return { cpu, gpu };
    }

    /** Pretty-printed per-stage breakdown sorted by (CPU + GPU) time descending. */
    report(label: string = 'Timing breakdown'): string {
        const keys = new Set<string>([...this.cpuMs.keys(), ...this.gpuMs.keys()]);
        type Row = { stage: string; cpu: number; gpu: number; calls: number; hasCpu: boolean; hasGpu: boolean };
        const rows: Row[] = [];
        for (const stage of keys) {
            const cpu = this.cpuMs.get(stage) ?? 0;
            const gpu = this.gpuMs.get(stage) ?? 0;
            rows.push({
                stage,
                cpu,
                gpu,
                calls: this.cpuCalls.get(stage) ?? this.gpuCalls.get(stage) ?? 0,
                hasCpu: this.cpuMs.has(stage),
                hasGpu: this.gpuMs.has(stage),
            });
        }
        // Sort by total time (cpu + gpu) descending so the biggest stages float to top.
        rows.sort((a, b) => (b.cpu + b.gpu) - (a.cpu + a.gpu));

        const lines: string[] = [];
        lines.push(`=== ${label} ===`);
        lines.push('Stage                           |     CPU ms |     GPU ms |  non-GPU ms |  calls');
        lines.push('--------------------------------+------------+------------+-------------+-------');
        for (const r of rows) {
            // Show "-" when a stage has only GPU timing (e.g. per-kernel passes)
            // or only CPU timing (e.g. the per-batch wrapper) — the non-GPU column
            // is only meaningful when both CPU and GPU are tracked for the stage.
            const cpuStr = r.hasCpu ? r.cpu.toFixed(3) : '—';
            const gpuStr = r.hasGpu ? r.gpu.toFixed(3) : '—';
            const nonGpuStr = (r.hasCpu && r.hasGpu) ? (r.cpu - r.gpu).toFixed(3) : '—';
            lines.push(
                r.stage.padEnd(31) + ' | ' +
                cpuStr.padStart(10) + ' | ' +
                gpuStr.padStart(10) + ' | ' +
                nonGpuStr.padStart(11) + ' | ' +
                String(r.calls).padStart(6)
            );
        }
        return lines.join('\n');
    }

    /** Release GPU resources. Call at program exit. */
    destroy(): void {
        this.resolveBuffer?.destroy();
        this.readBuffer?.destroy();
        this.querySet?.destroy();
    }
}
