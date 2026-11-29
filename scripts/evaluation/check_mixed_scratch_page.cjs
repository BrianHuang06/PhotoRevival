// Functional and asset checks for the local report; this does not inspect browser rendering.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');
const assert = require('node:assert/strict');
const out = path.resolve(__dirname, '../../artifacts/evaluations/mixed_scratch_pilot_20260915');
const read = name => JSON.parse(fs.readFileSync(path.join(out, name), 'utf8'));
const hash = name => crypto.createHash('sha256').update(fs.readFileSync(path.join(out, name))).digest('hex');

async function main() {
  const html = fs.readFileSync(path.join(out, 'index.html'), 'utf8');
  const audit = read('audit.json');
  assert.equal(audit.status, 'passed');
  for (const name of ['index', 'summary', 'protocol', 'records']) {
    assert.equal(hash(name + (name === 'index' ? '.html' : '.json')), audit[name + '_sha256']);
  }
  const summary = read('summary.json');
  for (const group of ['real', 'texture_control', 'source_control']) {
    for (const metrics of Object.values(summary.groups[group])) {
      assert.equal(metrics.has_pixel_truth, false);
      assert.equal(metrics.f1, null);
    }
  }
  const observations = read('observations.json');
  assert.equal(observations.cases.length, 7);
  assert.equal(observations.manual_masks_created_or_used, false);
  const js = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const payload = JSON.parse(js.match(/const data=([\s\S]*?);const arms=/)[1]);
  assert.equal(payload.length, 205);
  assert.equal(new Set(payload.map(row => row.id)).size, 205);
  const files = new Set(['index.html', 'findings.md', 'observations.json']);
  let outputCount = 0;
  for (const row of payload) {
    files.add(row.input);
    if (row.truth) files.add(row.truth);
    assert.equal(Object.keys(row.outputs).length, 10);
    for (const output of Object.values(row.outputs)) {
      files.add(output.mask);
      files.add(output.overlay);
      outputCount++;
    }
  }
  assert.equal(outputCount, 2050);
  for (const match of html.matchAll(/href="([^"]+)"/g)) files.add(match[1]);
  for (const file of files) {
    const resolved = path.resolve(out, file);
    assert.ok(resolved.startsWith(out + path.sep));
    assert.ok(fs.statSync(resolved).isFile(), file);
  }
  const elements = {};
  for (const match of html.matchAll(/\bid="([^"]+)"/g)) {
    assert.equal(elements[match[1]], undefined, 'duplicate HTML id');
    elements[match[1]] = { value: '', checked: false, hidden: false, style: {}, src: '', textContent: '' };
    Object.defineProperty(elements[match[1]], 'innerHTML', {
      set(text) { this.markup = text; this.value = '0'; },
      get() { return this.markup || ''; },
    });
  }
  elements.kind.value = 'real';
  elements.mode.value = 'union';
  elements.opacity.value = '55';
  const context = vm.createContext({ document: { getElementById(id) { assert.ok(elements[id], id); return elements[id]; } } });
  new vm.Script(js).runInContext(context, { timeout: 3000 });
  const arms = ['base', 'texture', 'lines', 'mixed', 'mixed_repeat'];
  let draws = 0;
  for (const kind of new Set(payload.map(row => row.kind))) {
    elements.kind.value = kind;
    elements.kind.onchange();
    const rows = payload.filter(row => row.kind === kind);
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      elements.sample.value = String(i);
      for (const mode of ['union', 'original']) {
        elements.mode.value = mode;
        for (const raw of [false, true]) {
          elements.raw.checked = raw;
          elements.sample.onchange();
          assert.equal(elements.input.src, row.input);
          assert.equal(elements.truthWrap.hidden, !row.truth);
          if (row.truth) assert.equal(elements.truth.src, row.truth);
          for (const arm of arms) {
            const output = row.outputs[arm + '_' + mode];
            assert.equal(elements[arm].src, raw ? output.mask : row.input);
            assert.equal(elements[arm + '_overlay'].src, output.overlay);
            assert.equal(elements[arm + '_overlay'].style.opacity, raw ? '0' : '0.55');
            assert.ok(!elements[arm + '_metric'].textContent.includes('NaN'));
            if (kind.includes('control') || kind === 'real') assert.ok(elements[arm + '_metric'].textContent.includes('无像素真值'));
          }
          draws++;
        }
      }
    }
    elements.sample.value = '0';
    elements.prev.onclick();
    assert.equal(Number(elements.sample.value), rows.length - 1);
    elements.next.onclick();
    assert.equal(Number(elements.sample.value), 0);
  }
  elements.raw.checked = false;
  elements.opacity.value = '20';
  elements.opacity.oninput();
  assert.equal(elements.base_overlay.style.opacity, '0.2');
  const checks = {
    checked_at: new Date().toISOString(),
    status: 'passed',
    images: payload.length,
    outputs: outputCount,
    local_assets_checked: files.size,
    functional_draw_combinations_checked: draws,
    dropdown_navigation_raw_mask_opacity_checked: true,
    index_sha256: hash('index.html'),
    no_truth_metrics_are_null: true,
    browser_render_visually_inspected: false,
    verification_method: 'Node JavaScript parse and execution with a minimal DOM, all linked files and audit hashes checked; not a browser screenshot test',
  };
  if (process.argv.includes('--http')) {
    const targets = ['index.html', 'findings.md', 'observations.json', payload[0].input, payload[0].outputs.base_union.overlay];
    for (const file of targets) {
      const response = await fetch('http://127.0.0.1:8887/' + file);
      assert.equal(response.status, 200, file);
      const remote = Buffer.from(await response.arrayBuffer());
      assert.ok(remote.equals(fs.readFileSync(path.join(out, file))), file);
    }
    checks.http_assets_checked = targets.length;
  }
  fs.writeFileSync(path.join(out, 'page_check.json'), JSON.stringify(checks, null, 2) + '\n');
  console.log(JSON.stringify(checks, null, 2));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
