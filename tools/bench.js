/**
 * Measurement-protocol runner: 2 discarded warmup runs + 5 measured runs,
 * reports median / min / max of the analysis-phase wall time and archives
 * every run's full log.
 *
 * Protocol (documented in README "Measurement protocol"):
 *   - one browser instance for the whole session (post-warmup runs see warm
 *     Dawn shader caches — steady-state measurement); each run is a fresh
 *     page navigation (clean WebGPU device);
 *   - runs 1-2 are warmup (pipeline compilation / driver JIT / GPU clock
 *     ramp), discarded but logged — run 1 additionally yields the cold-start
 *     data point;
 *   - cooldown pause between runs (laptop thermal throttling control);
 *   - every run's relation counts must be identical (correctness gate).
 *
 * Usage:
 *   HEADED=1 node tools/bench.js <dataset> <variant> [warmup=2] [runs=5] [cooldownSec=60] [timeoutSec=300]
 *   (HEADED=1 → discrete GPU via --force_high_performance_gpu; headless
 *    lands on the iGPU and is only useful for iGPU measurements.)
 * Requires the dev server (npm run serve, port 8080).
 */
const fs = require('fs');
const path = require('path');
const puppeteer = require('puppeteer-core');

// Override per machine: CHROME_PATH=/usr/bin/google-chrome (Linux) or
// /Applications/Google Chrome.app/Contents/MacOS/Google Chrome (macOS).
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const dataset = process.argv[2] ?? 'linux';
const variant = process.argv[3] ?? 'v0';
const warmupRuns = Number(process.argv[4] ?? 2);
const measuredRuns = Number(process.argv[5] ?? 5);
const cooldownSec = Number(process.argv[6] ?? 60);
const timeoutSec = Number(process.argv[7] ?? 300);

function parseRun(text) {
    const num = (re) => {
        const m = text.match(re);
        return m ? Number(m[1]) : null;
    };
    const counts = {};
    for (const m of text.matchAll(/^(\S+) full size: (\d+)$/gm)) {
        counts[m[1]] = Number(m[2]);
    }
    return {
        initMs: num(/init scc time: ([\d.]+) ms/),
        analysisMs: num(/analysis scc time: ([\d.]+) ms/),
        endToEndMs: num(/end-to-end time: ([\d.]+) ms/),
        iterations: text.match(/iterations: (init=\d+ analysis=\d+)/)?.[1] ?? null,
        adapter: text.match(/adapter: (.*)/)?.[1] ?? null,
        counts,
        error: /ERROR|DEVICE LOST|WebGPU error/.test(text),
    };
}

function median(xs) {
    const s = [...xs].sort((a, b) => a - b);
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

(async () => {
    const browser = await puppeteer.launch({
        executablePath: CHROME,
        headless: process.env.HEADED ? false : 'new',
        args: [
            '--enable-unsafe-webgpu',
            '--enable-features=WebGPU',
            '--no-sandbox',
            ...(process.env.HEADED ? ['--force_high_performance_gpu'] : []),
            // Extra per-machine flags, e.g. Linux/NVIDIA headless needs
            // CHROME_FLAGS='--use-angle=vulkan --enable-features=Vulkan,WebGPU'
            ...(process.env.CHROME_FLAGS ? process.env.CHROME_FLAGS.split(' ') : []),
        ],
    });

    const allRuns = [];
    const logs = [];
    const total = warmupRuns + measuredRuns;
    for (let i = 0; i < total; i++) {
        const kind = i < warmupRuns ? `warmup ${i + 1}/${warmupRuns}` : `run ${i - warmupRuns + 1}/${measuredRuns}`;
        const page = await browser.newPage();
        // LIE_DEBUG=1: per-iteration mem/peak lines in the page log (same flag
        // smoke_test.js injects) + live console streaming, for big-dataset
        // memory monitoring (E4). No-op when the env var is unset.
        if (process.env.LIE_DEBUG) {
            await page.evaluateOnNewDocument(() => { window.LIE_DEBUG = true; });
            page.on('console', msg => console.log('[page]', msg.text()));
        }
        await page.goto(
            `http://localhost:8080/?data=${dataset}&variant=${variant}`,
            { waitUntil: 'domcontentloaded' },
        );
        const deadline = Date.now() + timeoutSec * 1000;
        let text = '';
        while (Date.now() < deadline) {
            text = await page.$eval('#log', el => el.textContent);
            if (/end-to-end time:/.test(text) && /timing breakdown|CORRECTNESS/.test(text)) break;
            if (/ERROR|DEVICE LOST/.test(text)) break;
            await new Promise(r => setTimeout(r, 1000));
        }
        await page.close();
        const run = parseRun(text);
        run.kind = kind;
        allRuns.push(run);
        logs.push(`\n===== ${kind} =====\n${text}`);
        console.log(`${kind}: analysis=${run.analysisMs} ms, e2e=${run.endToEndMs} ms${run.error ? '  [ERROR]' : ''}`);

        if (i < total - 1) {
            console.log(`cooldown ${cooldownSec}s ...`);
            await new Promise(r => setTimeout(r, cooldownSec * 1000));
        }
    }
    await browser.close();

    const measured = allRuns.slice(warmupRuns);
    const ok = measured.every(r => !r.error && r.analysisMs !== null);

    // Correctness gate: identical counts across ALL runs.
    const ref = JSON.stringify(allRuns[0].counts);
    const countsStable = allRuns.every(r => JSON.stringify(r.counts) === ref);

    const analysis = measured.map(r => r.analysisMs);
    const e2e = measured.map(r => r.endToEndMs);
    const summary = {
        date: new Date().toISOString(),
        dataset, variant, warmupRuns, measuredRuns, cooldownSec,
        headed: !!process.env.HEADED,
        adapter: allRuns[0].adapter,
        countsStable,
        counts: allRuns[0].counts,
        coldStart: { analysisMs: allRuns[0].analysisMs, endToEndMs: allRuns[0].endToEndMs },
        analysisMs: ok ? { median: median(analysis), min: Math.min(...analysis), max: Math.max(...analysis), runs: analysis } : null,
        endToEndMs: ok ? { median: median(e2e), min: Math.min(...e2e), max: Math.max(...e2e), runs: e2e } : null,
    };

    console.log('\n===== protocol summary =====');
    console.log(JSON.stringify(summary, null, 2));

    const stamp = new Date().toISOString().slice(0, 10);
    const outDir = path.join(__dirname, '..', 'results', 'bench');
    fs.mkdirSync(outDir, { recursive: true });
    // Kernel-variant knobs ride in the dataset arg ("linux&join=bs") —
    // sanitize for the archive filename.
    const label = `${dataset}-${variant}`.replace(/[&=?]/g, '-').replace(/-+/g, '-');
    const base = `${stamp}-${label}${process.env.HEADED ? '' : '-headless'}`;
    fs.writeFileSync(path.join(outDir, `${base}.json`), JSON.stringify(summary, null, 2));
    fs.writeFileSync(path.join(outDir, `${base}.log`), logs.join('\n'));
    console.log(`archived: results/bench/${base}.{json,log}`);

    process.exit(ok && countsStable ? 0 : 1);
})();
