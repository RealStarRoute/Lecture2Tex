const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

const src = readFileSync(require.resolve('../web/js/workspace.js'), 'utf8');
const ui = { document: { addEventListener() {} }, window: { addEventListener() {} } };
vm.runInNewContext(src.split('/* ---------------- boot')[0], ui);

const job = { status: 'error', pipeline_step: '7/7 TeX to PDF（本地编译）',
  started: Date.parse('2026-12-20T16:56:00+08:00') / 1000 };
const report = { generated_at: '2026-12-20T16:51:33+08:00', status: 'pass',
  coverage: { review: { status: 'ok' } } };

test('复用通过的报告后编译失败，卡片与详情分别展示校验和编译结论', () => {
  const review = { ...report, state: 'reused', stale: false, blocking: false };
  const prev = ui.rvIsPrev(job, review);
  assert.equal(prev, false);
  const [, verify, patch, compile] = ui.rvStageModel(job, review, prev);
  assert.equal(verify.label, '已通过');
  assert.equal(patch.label, '无需修补');
  assert.equal(compile.label, '已失败');
  assert.match(ui.rvCardState(job, review, prev).text, /复用/);
  assert.match(ui.rvCardNote(job, review, prev), /复用/);
  const html = ui.renderReviewReport(report, '', job, review);
  assert.match(html, /已通过（复用报告）/);
  assert.doesNotMatch(html, /上一轮|没出结论/);
});

test('仅有旧报告、排队或 TeX 已变时，界面保留历史提示', () => {
  const old = { ...report, state: 'pass' };
  assert.equal(ui.rvIsPrev(job, old), true);
  assert.equal(ui.rvIsPrev({ status: 'queued', started: 0 }, old), true);
  assert.equal(ui.rvIsPrev(job, { ...old, state: 'stale', stale: true }), true);
  assert.match(ui.renderReviewReport(report, '', job, old), /上一轮/);
});
