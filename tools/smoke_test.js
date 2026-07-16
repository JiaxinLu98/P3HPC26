/**
 * Headless smoke test: opens the app in Chrome (real GPU, headless=new),
 * waits for the correctness verdict, dumps the run log.
 * Usage: node tools/smoke_test.js [dataset] [timeoutSec] [variant]
 * Requires the dev server to be running (npm run serve, port 8080).
 */
const puppeteer = require('puppeteer-core');

// Override per machine: CHROME_PATH=/usr/bin/google-chrome (Linux) or
// /Applications/Google Chrome.app/Contents/MacOS/Google Chrome (macOS).
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const dataset = process.argv[2] ?? 'toy';
const timeoutSec = Number(process.argv[3] ?? 180);
const variant = process.argv[4] ?? 'v0';

(async () => {
    // HEADED=1: real window → Chrome picks the high-performance adapter
    // (headless ignores powerPreference on Windows, crbug.com/369219127).
    // Use for performance measurement; headless is fine for correctness.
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
    const page = await browser.newPage();
    page.on('console', msg => console.log(`[console +${(performance.now() / 1000).toFixed(3)}s]`, msg.text()));
    page.on('pageerror', err => console.log('[pageerror]', err.message));

    if (process.env.LIE_DEBUG) {
        await page.evaluateOnNewDocument(() => { window.LIE_DEBUG = true; });
    }
    if (process.env.SOA_DEBUG) {
        await page.evaluateOnNewDocument(() => { window.SOA_DEBUG = true; });
    }
    await page.goto(`http://localhost:8080/?data=${dataset}&variant=${variant}`, { waitUntil: 'domcontentloaded' });

    const deadline = Date.now() + timeoutSec * 1000;
    let text = '';
    while (Date.now() < deadline) {
        text = await page.$eval('#log', el => el.textContent);
        if (/CORRECTNESS: (PASS|FAIL)|^ERROR|analysis scc time/m.test(text) &&
            (/CORRECTNESS/.test(text) || /ERROR/.test(text) || dataset !== 'toy' && /end-to-end/.test(text))) {
            break;
        }
        await new Promise(r => setTimeout(r, 1000));
    }
    console.log('===== #log =====');
    console.log(text);
    await browser.close();
    process.exit(/CORRECTNESS: PASS/.test(text) || (dataset !== 'toy' && /end-to-end/.test(text)) ? 0 : 1);
})();
