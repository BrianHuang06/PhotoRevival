import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { access, mkdir, readFile, writeFile } from 'node:fs/promises';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const base = process.env.UI_BASE_URL || 'http://127.0.0.1:5173';
const production = process.env.UI_PRODUCTION_URL || 'http://127.0.0.1:5000';
const output = resolve(root, 'artifacts/ui-review/whitebox');
await mkdir(output, { recursive: true });

// Resolve a project installation, an explicit installation, or the desktop runtime.
let playwright;
for (const location of [process.env.PLAYWRIGHT_MODULE, resolve(root, 'frontend/package.json'), resolve(dirname(process.execPath), '../package.json')].filter(Boolean)) {
  try {
    const require = createRequire(location);
    playwright = location.endsWith('package.json') ? require('playwright') : require(location);
    break;
  } catch { /* Try the next available installation. */ }
}
if (!playwright) throw new Error('Playwright is required. Install it locally or set PLAYWRIGHT_MODULE to its index.js.');
const chrome = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const launch = { headless: true };
try { await access(chrome); launch.executablePath = chrome; } catch { /* Use the Playwright browser. */ }
const browser = await playwright.chromium.launch(launch);
const results = [];
const browserErrors = [];
const browserWarnings = [];
const details = {};
const photo = await readFile(resolve(root, 'frontend/public/examples/landscape.jpg'));
const image = '/api/images/whitebox-original.jpg';
const mask = '/api/images/whitebox-mask.svg';
const goodStatus = { status: 'ok', active_tasks: 0, pipeline_loaded: true, cuda_available: true, capabilities: { enhancement: true, detection: true, restoration: true } };
const task = (id, status = 'completed') => ({ id, filename: `${id}.jpg`, original_url: image, restored_url: status === 'completed' ? '/api/images/whitebox-result.jpg' : undefined, stage1_url: status === 'completed' ? '/api/images/whitebox-stage.jpg' : undefined, mask_url: status === 'completed' ? mask : undefined, status, mode: 'quick', progress: status === 'completed' ? 100 : 25, width: 700, height: 511, created_at: '2026-11-30T04:00:00Z', error: status === 'error' ? '测试任务处理失败' : undefined });

async function check(name, body) {
  const start = Date.now();
  try {
    await body();
    results.push({ name, status: 'passed', duration_ms: Date.now() - start });
    console.log(`PASS ${name}`);
  } catch (cause) {
    results.push({ name, status: 'failed', duration_ms: Date.now() - start, error: cause.stack || String(cause) });
    console.error(`FAIL ${name}: ${cause.message}`);
  }
}
const button = (page, name) => page.getByRole('button', { name, exact: true });
async function visible(locator) { await locator.waitFor({ state: 'visible' }); }
async function enabled(locator, value = true) {
  await locator.waitFor({ state: 'visible' });
  const limit = Date.now() + 8000;
  while (await locator.isEnabled() !== value && Date.now() < limit) await new Promise(r => setTimeout(r, 60));
  assert.equal(await locator.isEnabled(), value);
}
async function routeIs(page, pathname) { await page.waitForURL(url => url.pathname === pathname); }
async function noOverflow(page) {
  const sizes = await page.evaluate(() => ({ width: innerWidth, scroll: document.documentElement.scrollWidth }));
  assert.ok(sizes.scroll <= sizes.width + 1, JSON.stringify(sizes));
}
async function shot(page, filename, fullPage = true) {
  if (fullPage) await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: resolve(output, `${filename}.png`), fullPage });
}
async function newPage(mock = true, width = 1440) {
  const context = await browser.newContext({ viewport: { width, height: width < 600 ? 844 : 1050 }, acceptDownloads: true, reducedMotion: 'reduce' });
  const page = await context.newPage();
  page.setDefaultTimeout(8000);
  page.on('pageerror', error => browserErrors.push(error.message));
  page.on('console', message => {
    if (message.type() === 'error' && !/Failed to load resource|net::ERR_|status of [45]\d\d/.test(message.text())) browserErrors.push(message.text());
    if (message.type() === 'warning') browserWarnings.push(message.text());
  });
  const state = { tasks: [task('completed'), task('idle', 'idle'), task('failed', 'error')], status: structuredClone(goodStatus), statusDelay: 0, statusActive: 0, statusMax: 0, statusCalls: 0, historyFailure: false, taskFailure: 0, restoreFailure: 0, deleteFailure: false, detectFailure: false, imageFailure: false, maskFailure: false, uploadFailure: false, deletes: [], submissions: [], polls: 0, autoComplete: false };
  if (mock) await context.route('**/api/**', async route => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const json = (body, status = 200) => route.fulfill({ status, json: body });
    if (path === '/api/status') {
      state.statusCalls++;
      state.statusActive++;
      state.statusMax = Math.max(state.statusMax, state.statusActive);
      try {
        if (state.statusDelay) await new Promise(r => setTimeout(r, state.statusDelay));
        if (state.status === null) return await json({ error: '测试服务不可用' }, 503);
        return await json(state.status);
      } finally { state.statusActive--; }
    }
    if (path === '/api/history') return state.historyFailure ? json({ error: '测试历史读取失败' }, 503) : json({ tasks: state.tasks });
    if (path.startsWith('/api/history/') && request.method() === 'DELETE') {
      if (state.deleteFailure) return json({ error: '测试删除失败' }, 503);
      const id = decodeURIComponent(path.split('/').pop());
      state.deletes.push(id);
      state.tasks = state.tasks.filter(t => t.id !== id);
      return json({ success: true });
    }
    if (path === '/api/upload') {
      if (state.uploadFailure) return json({ error: '测试上传失败' }, 400);
      const uploaded = task('uploaded', 'idle');
      state.tasks.unshift(uploaded);
      return json(uploaded);
    }
    if (path === '/api/detect') return state.detectFailure ? json({ error: '测试检测失败' }, 503) : json({ mask_url: mask, coverage: 7.25 });
    if (path === '/api/restore') {
      const body = request.postDataJSON();
      state.submissions.push(body);
      if (state.restoreFailure) return json({ error: '测试提交失败' }, state.restoreFailure);
      state.tasks = state.tasks.map(t => t.id === body.task_id ? { ...t, status: 'processing', progress: 50, mode: body.mode, params: body } : t);
      return json({ task_id: body.task_id, status: 'pending' });
    }
    if (path.startsWith('/api/task/')) {
      state.polls++;
      if (state.taskFailure) return json({ error: '测试任务查询失败' }, state.taskFailure);
      const id = path.split('/').pop();
      const found = state.tasks.find(t => t.id === id);
      if (!found) return json({ error: '任务不存在' }, 404);
      if (state.autoComplete) {
        const completed = { ...task(id), mode: found.mode, params: found.params };
        state.tasks = state.tasks.map(t => t.id === id ? completed : t);
        return json(completed);
      }
      return json(found);
    }
    if (path === mask) return state.maskFailure ? json({ error: '测试掩膜不可读' }, 404) : route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="700" height="511"><rect width="700" height="511" fill="black"/><path stroke="white" stroke-width="8" d="M200 0L260 511"/></svg>' });
    if (path.startsWith('/api/images/')) return state.imageFailure ? json({ error: '测试图片不可读' }, 404) : route.fulfill({ contentType: 'image/jpeg', body: photo });
    return json({ error: `Unexpected mock request: ${path}` }, 501);
  });
  return { context, page, state };
}
async function openRecord(page, name = 'completed') {
  await page.goto(`${base}/history`);
  await page.locator('.history-photo-details a').filter({ hasText: `${name}.jpg` }).click();
  await routeIs(page, '/');
  await visible(page.locator('.filename-title').filter({ hasText: `${name}.jpg` }));
}
async function segment(page, text) { await page.locator('.ant-segmented-item').filter({ hasText: new RegExp(`^${text}$`) }).click(); }
async function selectStatus(page, name) {
  await page.getByRole('combobox', { name: '按任务状态筛选' }).click();
  await page.locator('.ant-select-item-option').filter({ hasText: new RegExp(`^${name}$`) }).click();
}

try {
  const { page, context, state } = await newPage();
  for (const [path, heading] of [['/', '照片修复'], ['/history', '历史记录'], ['/history/', '历史记录']]) {
    await check(`direct route and refresh ${path}`, async () => {
      await page.goto(base + path);
      await visible(page.getByRole('heading', { name: heading, exact: true }));
      await page.reload();
      await visible(page.getByRole('heading', { name: heading, exact: true }));
      assert.match(await page.locator('.ant-menu-item-selected').innerText(), path.startsWith('/history') ? /历史记录/ : /修复工作台/);
    });
  }
  await check('unknown route normalizes to workshop', async () => {
    await page.goto(`${base}/missing/subpage?source=whitebox`);
    await routeIs(page, '/');
    assert.equal(new URL(page.url()).search, '');
  });
  await check('history explicit return, brand, menu and browser history', async () => {
    await page.getByRole('menuitem', { name: /历史记录/ }).click();
    await button(page, /返回工作台/).click();
    await routeIs(page, '/');
    await page.goBack();
    await routeIs(page, '/history');
    await page.goForward();
    await routeIs(page, '/');
    await page.getByRole('menuitem', { name: /历史记录/ }).click();
    await page.locator('.app-brand').click();
    await routeIs(page, '/');
    await page.getByRole('menuitem', { name: /历史记录/ }).click();
    await page.getByRole('menuitem', { name: /修复工作台/ }).click();
    await routeIs(page, '/');
  });
  for (const name of ['使用指南', '服务状态']) await check(`${name} return from history`, async () => {
    await page.goto(`${base}/history`);
    await button(page, name).click();
    await visible(page.getByRole('dialog'));
    await button(page.getByRole('dialog'), '返回工作台').click();
    await routeIs(page, '/');
    await page.getByRole('dialog').waitFor({ state: 'hidden' });
  });
  await check('all example previews close to upload', async () => {
    await page.goto(base);
    for (let i = 0; i < 3; i++) {
      await button(page, '查看原图').nth(i).click();
      await visible(page.locator('.canvas-photo'));
      await button(page, /关闭示例/).click();
      await visible(page.locator('.upload-main'));
    }
  });
  await check('example submission and new-photo return', async () => {
    await button(page, '查看原图').nth(2).click();
    await button(page, '使用此示例').click();
    await visible(page.locator('.filename-title').filter({ hasText: 'uploaded.jpg' }));
    await page.getByRole('menuitem', { name: /历史记录/ }).click();
    await button(page, /修复新照片/).click();
    await routeIs(page, '/');
    await visible(page.locator('.upload-main'));
  });
  await check('completed record opens comparison and all image views', async () => {
    await openRecord(page);
    await visible(page.getByRole('slider', { name: '原图与修复结果对比位置' }));
    await segment(page, '原图');
    assert.equal(await page.locator('.canvas-photo').getAttribute('src'), image);
    await segment(page, '修复结果');
    assert.match(await page.locator('.canvas-photo').getAttribute('src'), /result/);
    await segment(page, '增强前图');
    assert.match(await page.locator('.canvas-photo').getAttribute('src'), /stage/);
    await button(page, '返回对比').first().click();
    await visible(page.getByRole('slider', { name: '原图与修复结果对比位置' }));
  });
  await check('comparison keyboard, pointer and coordinate alignment', async () => {
    const slider = page.getByRole('slider', { name: '原图与修复结果对比位置' });
    await slider.focus();
    for (const [key, value] of [['Home', '0'], ['ArrowRight', '2'], ['End', '100'], ['ArrowLeft', '98']]) {
      await slider.press(key);
      assert.equal(await slider.getAttribute('aria-valuenow'), value);
    }
    const bounds = await slider.boundingBox();
    await page.mouse.move(bounds.x + bounds.width * 0.25, bounds.y + bounds.height / 2);
    await page.mouse.down();
    await page.mouse.move(bounds.x + bounds.width * 0.75, bounds.y + bounds.height / 2);
    await page.mouse.up();
    assert.ok(Math.abs(Number(await slider.getAttribute('aria-valuenow')) - 75) <= 1);
    const boxes = await page.locator('.compare-slider img').evaluateAll(nodes => nodes.map(node => { const b = node.getBoundingClientRect(); return [b.x, b.y, b.width, b.height]; }));
    assert.equal(boxes.length, 2);
    boxes[0].forEach((value, i) => assert.ok(Math.abs(value - boxes[1][i]) < 1));
  });
  await check('zoom, native dimensions and fit reset', async () => {
    await button(page, '放大照片').click();
    await visible(button(page, '125%'));
    await button(page, '缩小照片').click();
    await visible(button(page, '适应画布'));
    await button(page, '原尺寸查看').click();
    assert.equal(Math.round((await page.locator('.image-surface').boundingBox()).width), 700);
    await button(page, '原尺寸').click();
    await visible(button(page, '适应画布'));
  });
  await check('mask overlay and local mask modal return/download', async () => {
    await page.getByRole('checkbox', { name: '显示检测选区' }).check();
    await visible(page.locator('.mask-overlay'));
    await button(page, '实际掩膜').click();
    const dialog = page.getByRole('dialog');
    await visible(dialog.getByRole('img', { name: 'completed.jpg的实际掩膜', exact: true }));
    const downloadPromise = page.waitForEvent('download');
    await dialog.getByRole('link', { name: /下载掩膜 PNG/ }).click();
    const download = await downloadPromise;
    assert.match(download.suggestedFilename(), /实际掩膜/);
    await shot(page, 'mask-desktop', false);
    await button(dialog, '返回工作台').click();
    await dialog.waitFor({ state: 'hidden' });
    await page.getByRole('checkbox', { name: '显示检测选区' }).uncheck();
  });
  await check('detection preview success and recoverable error', async () => {
    await openRecord(page, 'idle');
    await button(page, /预览检测区域/).click();
    await visible(page.getByText('候选面积占比：7.25%'));
    await visible(page.locator('.mask-overlay'));
    state.detectFailure = true;
    await button(page, /重新检测区域/).click();
    await visible(page.getByText('测试检测失败', { exact: true }));
    state.detectFailure = false;
    await button(page, /重新检测区域/).click();
    await page.getByText('测试检测失败', { exact: true }).waitFor({ state: 'hidden' });
  });
  await check('custom parameters and restore request', async () => {
    await page.getByRole('radio', { name: /自定义修复/ }).check();
    await page.getByRole('switch', { name: '温和增强' }).uncheck();
    const slider = page.locator('.parameter-panel').getByRole('slider');
    await slider.focus();
    await slider.press('Home');
    await visible(page.getByText('效果比例为 0%，输出与工作副本逐像素一致。'));
    state.autoComplete = true;
    await button(page, /开始修复/).click();
    await visible(page.getByRole('slider', { name: '原图与修复结果对比位置' }));
    const payload = state.submissions.at(-1);
    assert.equal(payload.mode, 'fine');
    assert.equal(payload.mildEnhancement, false);
    assert.equal(payload.blendFactor, 0);
    state.autoComplete = false;
  });
  await check('custom reset and quick-mode defaults', async () => {
    await button(page, /重置/).click();
    assert.equal(await page.getByRole('switch', { name: '温和增强' }).isChecked(), true);
    assert.equal(await page.locator('.parameter-panel').getByRole('slider').getAttribute('aria-valuenow'), '100');
    await page.getByRole('radio', { name: /快速修复/ }).check();
    state.autoComplete = true;
    await button(page, /重新处理/).click();
    await visible(page.getByRole('slider', { name: '原图与修复结果对比位置' }));
    const payload = state.submissions.at(-1);
    assert.equal(payload.mode, 'quick');
    assert.equal(payload.mildEnhancement, true);
    assert.equal(payload.blendFactor, 1);
    state.autoComplete = false;
  });
  await check('history search, no matches and reset', async () => {
    await page.goto(`${base}/history`);
    const search = page.getByRole('searchbox', { name: '按文件名搜索' });
    await search.fill('COMPLETED');
    assert.equal(await page.locator('.history-photo-details a').count(), 1);
    await search.fill('nothing-matches');
    await visible(page.getByText('没有符合条件的记录'));
    await button(page, '查看全部记录').click();
    assert.equal(await search.inputValue(), '');
    assert.equal(await page.locator('.history-photo-details a').count(), state.tasks.length);
  });
  await check('history status filters', async () => {
    for (const [label, status] of [['已完成', 'completed'], ['处理失败', 'error'], ['未处理', 'idle']]) {
      await selectStatus(page, label);
      assert.equal(await page.locator('.history-photo-details a').count(), state.tasks.filter(t => t.status === status).length);
    }
    await selectStatus(page, '全部状态');
  });
  await check('delete and clear dialogs retain and return', async () => {
    const before = state.tasks.length;
    await button(page, '删除 completed.jpg 的记录').click();
    await button(page.getByRole('dialog'), '保留记录').click();
    await page.getByRole('dialog').waitFor({ state: 'hidden' });
    assert.equal(state.tasks.length, before);
    await button(page, /清空当前列表/).click();
    await button(page.getByRole('dialog'), '返回工作台').click();
    await routeIs(page, '/');
    assert.equal(state.deletes.length, 0);
  });
  await check('simulated delete removes selected record only', async () => {
    await page.goto(`${base}/history`);
    await button(page, '删除 failed.jpg 的记录').click();
    await button(page.getByRole('dialog'), '删除记录').click();
    await page.getByRole('dialog').waitFor({ state: 'hidden' });
    await page.locator('.history-photo-details a').filter({ hasText: 'failed.jpg' }).waitFor({ state: 'hidden' });
    assert.deepEqual(state.deletes, ['failed']);
  });
  await check('failed deletion preserves record and allows retry', async () => {
    state.deleteFailure = true;
    await button(page, '删除 completed.jpg 的记录').click();
    await button(page.getByRole('dialog'), '删除记录').click();
    await page.getByRole('dialog').waitFor({ state: 'hidden' });
    await visible(page.getByText('1 条记录无法删除：测试删除失败', { exact: true }));
    await visible(page.locator('.history-photo-details a').filter({ hasText: 'completed.jpg' }));
    state.deleteFailure = false;
  });
  await check('active guard and filtered clear preserve running task', async () => {
    state.tasks = [task('active', 'processing'), task('clear-me')];
    await page.reload();
    await visible(page.locator('.history-photo-details a').filter({ hasText: 'active.jpg' }));
    await enabled(button(page, '删除 active.jpg 的记录'), false);
    await button(page, /清空当前列表/).click();
    await visible(page.getByRole('dialog').getByText('1 个等待或处理中的任务保留。'));
    await button(page.getByRole('dialog'), '删除记录').click();
    await page.getByRole('dialog').waitFor({ state: 'hidden' });
    assert.deepEqual(state.tasks.map(t => t.id), ['active']);
    await selectStatus(page, '进行中');
    assert.equal(await page.locator('.history-photo-details a').count(), 1);
  });
  await check('running task resumes, interrupts query and retries', async () => {
    state.taskFailure = 503;
    await page.locator('.history-photo-details a').click();
    await routeIs(page, '/');
    await visible(page.getByText('任务状态查询中断'));
    await enabled(button(page, /开始修复/), false);
    state.taskFailure = 0;
    state.autoComplete = true;
    await button(page, '重新查询').click();
    await visible(page.getByRole('slider', { name: '原图与修复结果对比位置' }));
    state.autoComplete = false;
  });
  await check('missing running task becomes retryable error', async () => {
    state.tasks = [task('missing', 'pending')];
    state.taskFailure = 404;
    await openRecord(page, 'missing');
    await visible(page.getByText('操作未完成'));
    await enabled(button(page, /重新发起修复/));
    state.taskFailure = 0;
    state.restoreFailure = 503;
    await button(page, /重新发起修复/).click();
    await visible(page.getByText('测试提交失败', { exact: true }));
    state.restoreFailure = 0;
    state.autoComplete = true;
    await button(page, /重新发起修复/).click();
    await visible(page.getByRole('slider', { name: '原图与修复结果对比位置' }));
    state.autoComplete = false;
  });
  await check('HTTP409 submission resumes existing task', async () => {
    state.tasks = [task('conflict', 'idle')];
    await openRecord(page, 'conflict');
    state.restoreFailure = 409;
    state.autoComplete = true;
    await button(page, /开始修复/).click();
    await visible(page.getByRole('slider', { name: '原图与修复结果对比位置' }));
    state.restoreFailure = 0;
    state.autoComplete = false;
  });
  await check('history read failure and retry', async () => {
    state.historyFailure = true;
    await page.goto(`${base}/history`);
    await visible(page.getByText('读取历史记录失败'));
    state.historyFailure = false;
    await button(page, '重新读取').click();
    await page.getByText('读取历史记录失败').waitFor({ state: 'hidden' });
    await visible(page.locator('.history-photo-details a'));
  });
  await check('empty history upload return', async () => {
    state.tasks = [];
    await page.reload();
    await visible(page.getByText('暂无修复记录'));
    await button(page, '上传照片').click();
    await routeIs(page, '/');
    await visible(page.locator('.upload-main'));
  });
  await check('upload validation and API failure', async () => {
    await page.locator('input[type=file]').setInputFiles({ name: 'invalid.txt', mimeType: 'text/plain', buffer: Buffer.from('test') });
    await visible(page.getByText('请选择 JPG、JPEG、PNG 或 BMP 图片。'));
    state.uploadFailure = true;
    await page.locator('input[type=file]').setInputFiles(resolve(root, 'frontend/public/examples/landscape.jpg'));
    await visible(page.getByText('测试上传失败', { exact: true }));
    state.uploadFailure = false;
    await page.locator('input[type=file]').setInputFiles(resolve(root, 'frontend/public/examples/landscape.jpg'));
    await visible(page.locator('.filename-title').filter({ hasText: 'uploaded.jpg' }));
  });
  await check('missing preview image shows readable fallback', async () => {
    state.tasks = [task('image-error')];
    state.imageFailure = true;
    await openRecord(page, 'image-error');
    await visible(page.getByText('图片无法读取，请检查文件或服务连接。'));
    state.imageFailure = false;
  });
  await check('missing mask closes modal and retains workshop', async () => {
    state.tasks = [task('mask-error')];
    state.maskFailure = true;
    await openRecord(page, 'mask-error');
    await button(page, '实际掩膜').click();
    await visible(page.getByText('实际掩膜图片无法读取，请检查服务。'));
    await page.getByRole('dialog').waitFor({ state: 'hidden' });
    await routeIs(page, '/');
    state.maskFailure = false;
  });
  await context.close();

  const service = await newPage();
  await check('unknown legacy capability disables processing', async () => {
    service.state.status = { status: 'ok', cuda_available: true, active_tasks: 0 };
    await openRecord(service.page, 'idle');
    await visible(service.page.getByText('服务能力状态未知', { exact: true }));
    await enabled(button(service.page, /开始修复/), false);
    await enabled(button(service.page, /预览检测区域/), false);
    await service.page.getByRole('radio', { name: /^仅增强/ }).check();
    await enabled(button(service.page, /开始增强/), false);
  });
  await check('reconnect enhancement-only and clear stale capability on disconnect', async () => {
    service.state.status = { ...goodStatus, capabilities: { enhancement: true, detection: false, restoration: false } };
    await button(service.page, /检查连接/).click();
    await enabled(button(service.page, /开始增强/));
    await enabled(button(service.page, /预览检测区域/), false);
    service.state.status = null;
    await button(service.page, /检查连接/).click();
    await visible(service.page.getByText('服务未连接', { exact: true }).first());
    await enabled(button(service.page, /开始增强/), false);
    await enabled(button(service.page, /更换照片/), false);
    service.state.status = structuredClone(goodStatus);
    await button(service.page, /检查连接/).click();
    await enabled(button(service.page, /开始增强/));
  });
  await check('shared status polling has one in-flight request', async () => {
    service.state.statusDelay = 700;
    // Development StrictMode cancels its initial mount probe; measure settled polling.
    service.state.statusMax = service.state.statusActive;
    const before = service.state.statusCalls;
    await button(service.page, '服务状态').click();
    await visible(service.page.getByRole('dialog'));
    await button(service.page.getByRole('dialog'), /检查连接/).click();
    await new Promise(r => setTimeout(r, 900));
    assert.equal(service.state.statusCalls - before, 1);
    assert.equal(service.state.statusMax, 1);
    await button(service.page.getByRole('dialog'), '返回工作台').click();
  });
  await service.context.close();

  for (const width of [320, 390, 768, 1024, 1440]) {
    const responsive = await newPage(true, width);
    const p = responsive.page;
    await check(`responsive workshop/history/dialog ${width}px`, async () => {
      responsive.state.status = { ...goodStatus, capabilities: { enhancement: true, detection: false, restoration: false }, model_issues: ['检测配置缺失：artifacts/evaluations/normal_texture_pilot_20261102/hard/detector.json', '修复权重缺失：models/checkpoints/telea_residual_pilot_20261018/A/final/head.pt'] };
      await p.goto(base);
      await visible(p.getByRole('heading', { name: '照片修复', exact: true }));
      await visible(p.locator('.workshop > .ant-alert').getByText('仅增强可用', { exact: true }));
      await noOverflow(p);
      if (width < 600) {
        const notice = await p.locator('.service-notice').boundingBox();
        assert.ok(notice.height < 300, `Service notice is too tall: ${notice.height}`);
        const text = await p.locator('.service-notice .ant-alert-section').boundingBox();
        assert.ok(text.width > 170, `Service text is squeezed: ${text.width}`);
      }
      if (width === 390 || width === 1440 || width === 320) await shot(p, `workshop-empty-${width}`);
      await openRecord(p);
      await visible(p.getByRole('slider', { name: '原图与修复结果对比位置' }));
      await noOverflow(p);
      if (width === 390 || width === 1440) await shot(p, `workshop-result-${width}`);
      await button(p, '实际掩膜').click();
      await visible(p.getByRole('dialog'));
      await button(p.getByRole('dialog'), '返回工作台').scrollIntoViewIfNeeded();
      await noOverflow(p);
      await button(p.getByRole('dialog'), '返回工作台').click();
      await p.getByRole('menuitem', { name: /历史记录/ }).click();
      await routeIs(p, '/history');
      await visible(p.getByRole('heading', { name: '历史记录', exact: true }));
      await p.waitForFunction(() => window.scrollY === 0);
      await visible(button(p, /返回工作台/));
      await noOverflow(p);
      if (width === 390 || width === 1440) await shot(p, `history-${width}`);
      await button(p, '删除 completed.jpg 的记录').click();
      await noOverflow(p);
      await button(p.getByRole('dialog'), '返回工作台').click();
      await routeIs(p, '/');
      await button(p, '服务状态').click();
      await button(p.getByRole('dialog'), '返回工作台').scrollIntoViewIfNeeded();
      await noOverflow(p);
      if (width === 390) await shot(p, 'status-mobile', false);
      await button(p.getByRole('dialog'), '返回工作台').click();
    });
    await responsive.context.close();
  }

  const live = await newPage(false);
  await check('real upload → enhancement → compare → native PNG download', async () => {
    const p = live.page;
    const status = await (await live.context.request.get(`${base}/api/status`)).json();
    details.real_capabilities = status.capabilities;
    assert.equal(status.capabilities.enhancement, true);
    await p.goto(base);
    await p.locator('input[type=file]').waitFor({ state: 'attached' });
    await visible(p.getByText('仅增强可用', { exact: true }).first());
    const uploadResponse = p.waitForResponse(response => response.url().endsWith('/api/upload') && response.request().method() === 'POST');
    await p.locator('input[type=file]').setInputFiles(resolve(root, 'frontend/public/examples/landscape.jpg'));
    const uploaded = await (await uploadResponse).json();
    details.real_task_id = uploaded.id;
    await visible(p.locator('.filename-title').filter({ hasText: 'landscape.jpg' }));
    await p.getByRole('radio', { name: /^仅增强/ }).check();
    await enabled(button(p, /开始增强/));
    await button(p, /开始增强/).click();
    await p.getByRole('slider', { name: '原图与修复结果对比位置' }).waitFor({ state: 'visible', timeout: 90000 });
    const downloadPromise = p.waitForEvent('download');
    await button(p, /下载结果 PNG/).click();
    const download = await downloadPromise;
    const file = resolve(output, 'real-enhanced.png');
    await download.saveAs(file);
    const bytes = await readFile(file);
    assert.equal(bytes.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
    assert.equal(bytes.readUInt32BE(16), uploaded.width);
    assert.equal(bytes.readUInt32BE(20), uploaded.height);
    details.real_download = { width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20), bytes: bytes.length };
    await shot(p, 'real-result-desktop');
    await p.setViewportSize({ width: 390, height: 844 });
    await noOverflow(p);
    await shot(p, 'real-result-mobile');
  });
  await live.context.close();

  const prod = await newPage(false);
  await check('production SPA direct routes and fallback', async () => {
    for (const [path, heading] of [['/', '照片修复'], ['/history', '历史记录'], ['/history/', '历史记录'], ['/missing/path', '照片修复']]) {
      const response = await prod.page.goto(production + path);
      assert.equal(response.status(), 200);
      await visible(prod.page.getByRole('heading', { name: heading, exact: true }));
      if (path.startsWith('/missing')) await routeIs(prod.page, '/');
    }
  });
  await prod.context.close();
  await check('browser runtime has no uncaught errors or library warnings', async () => {
    assert.deepEqual(browserErrors, []);
    assert.deepEqual(browserWarnings, []);
  });
} finally {
  await browser.close();
  const report = { generated_at: new Date().toISOString(), base_url: base, production_url: production, passed: results.filter(r => r.status === 'passed').length, failed: results.filter(r => r.status === 'failed').length, cases: results, browser_errors: browserErrors, browser_warnings: browserWarnings, details, boundary: 'Mock APIs exercise unavailable detection/restoration, failures and deletion without changing real records. The live flow creates one enhancement task and verifies native PNG dimensions. No restoration quality claim.' };
  await writeFile(resolve(output, 'results.json'), JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify({ passed: report.passed, failed: report.failed, report: resolve(output, 'results.json') }));
  if (report.failed) process.exitCode = 1;
}
