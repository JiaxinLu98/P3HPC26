const puppeteer = require('puppeteer-core');
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
(async () => {
    const browser = await puppeteer.launch({
        executablePath: CHROME,
        headless: process.env.HEADED ? false : 'new',
        args: ['--enable-unsafe-webgpu', '--enable-features=WebGPU', '--no-sandbox',
               ...(process.env.HEADED ? ['--force_high_performance_gpu'] : [])],
    });
    const page = await browser.newPage();
    await page.goto('http://localhost:8080/roundtrip.html', { waitUntil: 'domcontentloaded' });
    const deadline = Date.now() + 180000;
    let text = '';
    while (Date.now() < deadline) {
        text = await page.$eval('#log', el => el.textContent);
        if (/done|ERROR/.test(text)) break;
        await new Promise(r => setTimeout(r, 500));
    }
    console.log(text);
    await browser.close();
})();
