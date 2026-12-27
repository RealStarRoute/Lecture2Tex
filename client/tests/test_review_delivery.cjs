const assert = require('node:assert/strict');
const test = require('node:test');
const vm = require('node:vm');
const js = require('node:fs').readFileSync(require.resolve('../web/js/workspace.js'), 'utf8');
const ui = {esc: String};
vm.runInNewContext(js.slice(js.indexOf('function isTerminalJob('), js.indexOf('function startJobStream('))
  + js.slice(js.indexOf('const RV_STATE_TEXT='), js.indexOf('function _texToPreviewHtml(')), ui);
const report = {state:'errors', blocking:true, errors:1, has_json:true, reason:'停止本次编译'};
const doc = {status:'errors', confirmed_errors:[{tex_line:3, reason:'系数需核对'}], next_action:'停止本次编译'};

test('已交付的 PDF 保留审校结论，不再要求手动编译', () => {
  for (const status of ['done','succeeded']) {
    const job = {status, files:{'notes.pdf':true}};
    const html = ui.renderReviewReport(doc, '', job, report);
    assert.match(html, /可直接阅读/);
    assert.match(html, /系数需核对/);
    assert.doesNotMatch(html, /停止本次编译|人工处理|rv-ignore-btn/);
    assert.equal(ui.rvStageModel(job,report,false)[3].label,'已完成');
    assert.match(ui.rvCardNote(job,report,false), /可直接阅读/);
    assert.equal(ui.rvCardState(job,report,false).cls,'warn');
  }
});

test('局部复查中不采信旧 PDF 或模型的停止建议', () => {
  const job = {status:'running',pipeline_step:'6b/7 局部纠错',files:{'notes.pdf':true}};
  const html = ui.renderReviewReport(doc, '', job, report);
  assert.match(html, /自动处理/);
  assert.doesNotMatch(html, /停止本次编译|人工处理|可直接阅读|rv-ignore-btn/);
  assert.equal(ui.rvStageModel(job,report,false)[3].label,'等待复查');
});

test('保留历史中断任务的手工恢复入口', () => {
  const job = {status:'error',pipeline_step:'6b/7 内容校验',files:{}};
  assert.match(ui.renderReviewReport(doc, '', job, report), /rv-ignore-btn/);
  assert.equal(ui.rvStageModel(job,report,false)[3].label,'已阻断');
});
