import { apiGet, apiPost, esc, showToast } from './api.js';
import { goKnowledge, goQa } from './hub.js';

const $ = (id) => document.getElementById(id);
const state = {
  courses: [], points: [], course: '', vault: '', prePoint: '', tab: 'bank', questions: [], quizzes: [],
  flashcards: [], wrong: [], report: null, quiz: null, result: null,
  flashIndex: 0, flashFlipped: false,
};

const TYPE_LABEL = { choice: '选择', fill: '填空', short: '简答', proof: '证明' };
const STATUS = { pending: '待批', graded: '已批', review: '待复核', confirmed: '已确认', appealed: '申诉中' };

function setHash(extra) {
  const u = new URLSearchParams((location.hash.split('?')[1] || ''));
  Object.entries(extra).forEach(([k, v]) => { if (v) u.set(k, v); else u.delete(k); });
  const qs = u.toString();
  history.replaceState(null, '', '#/practice' + (qs ? '?' + qs : ''));
}

function courseName(id) {
  const c = state.courses.find(x => x.id === id);
  return c ? c.name : id || '';
}

function pointOptions() {
  return state.points.map(p => `<label class="check mini"><input type="checkbox" value="${esc(p.id)}" data-point> ${esc(p.title)} <span class="hint">L${p.lecture_no || '?'}</span></label>`).join('');
}

function qualityBadge(q) {
  const quality = q.quality || {};
  const ok = quality.passed;
  return `<span class="conf ${ok ? 'high' : 'low'}">${ok ? '通过' : '需复核'} ${Math.round((quality.overall || 0) * 100)}</span>`;
}

function renderBank() {
  if (!state.questions.length) return '<div class="ro-empty">题库为空。切到“生成题目”，可基于本地讲义或考点一键出题。</div>';
  return state.questions.map(q => {
    const ansDisp = q.type === 'choice'
      ? `${q.answer || ''}. ${q.answer_text || ''}`
      : (q.answer_text || q.answer || '');
    const expHtml = q.explanation && q.explanation !== (q.answer_text || q.answer)
      ? `<div style="margin-top:6px"><b>解析：</b>${esc(q.explanation)}</div>`
      : '';
    return `
    <div class="question-card" data-qid="${esc(q.id)}">
      <div class="question-head"><span class="ro-badge">${esc(q.type_label || TYPE_LABEL[q.type] || q.type)}</span>
        <span class="ro-badge">${esc(q.difficulty_label || q.difficulty)}</span>
        ${q.generated_by === 'llm' ? '<span class="badge ok">🤖 AI 命题</span>' : ''}
        ${qualityBadge(q)}
        <span class="hint">L${q.lecture_no || '?'} · ${esc(q.point_title || '')}</span>
        ${q.reader_url ? `<a class="btn-link btn-sm" href="${esc(q.reader_url)}">🎬 看原视频</a>` : ''}
        <button type="button" class="btn-sm" data-q-ask="${esc(q.id)}">🤖 问 AI</button>
        <button class="danger q-del" data-del="${esc(q.id)}" type="button">删除</button></div>
      <div class="question-stem">${esc(q.stem)}</div>
      ${(q.options || []).length ? `<ol class="exam-options" type="A">${q.options.map(o => `<li>${esc(o)}</li>`).join('')}</ol>` : ''}
      <details class="question-answer"><summary>答案、解析与质量</summary>
        <div><b>答案：</b>${esc(ansDisp)}</div>
        ${expHtml}
        <div class="quality-grid">${Object.entries(q.quality || {}).filter(([k]) => !['passed', 'overall'].includes(k)).map(([k, v]) =>
          `<span><b>${esc(k)}</b> ${Math.round(Number(v) * 100)}</span>`).join('')}</div>
      </details>
    </div>`;
  }).join('');
}

function renderGenerate() {
  const scopeNote = state.vault ? `<div class="badge ok" style="margin-bottom:10px">已锁定本地讲义：${esc(state.vault)}（可直接基于本讲内容出题）</div>` : '';
  return `<div class="card"><h3>从本地讲义 / 考点生成题目</h3>
    ${scopeNote}
    <div class="formgrid">
      <div><label>数量</label><input id="qCount" type="number" min="1" max="60" value="6"></div>
      <div><label>难度校准目标</label><select id="qDifficulty"><option value="easy">易</option><option value="medium" selected>中</option><option value="hard">难</option></select></div>
    </div>
    <label>题型</label>
    <div class="check-row">
      <label class="check"><input type="checkbox" value="choice" data-qtype checked> 选择</label>
      <label class="check"><input type="checkbox" value="fill" data-qtype checked> 填空</label>
      <label class="check"><input type="checkbox" value="short" data-qtype checked> 简答</label>
      <label class="check"><input type="checkbox" value="proof" data-qtype> 证明</label>
    </div>
    <label class="check" style="margin:10px 0 6px"><input type="checkbox" id="qUseLlm" checked> <b>🤖 AI 深度命题</b>（结合本地讲义原文与公式命制考试级真题与解析，推荐）</label>
    <label>限定考点（不选=自动使用当前课程考点或本地讲义）</label>
    <div class="point-picker">${pointOptions() || '<span class="hint">当前课程尚未提取考点，将自动从本地讲义 fuse.json 出题</span>'}</div>
    <button class="primary" id="qGenerate" type="button" style="margin-top:12px">生成题目</button>
  </div>`;
}

function renderCheck() {
  const r = state.report;
  if (!r) return `<div class="card"><h3>六项质量检测</h3><p class="sub">覆盖度、可答性、歧义、重复、泄题、难度校准。低质量题默认不进试卷。</p><button class="primary" id="qCheck" type="button">检测当前题库</button></div>`;
  return `<div class="stat-row">${[['题目总数', r.total], ['通过', r.passed], ['需复核', r.failed], ['平均质量', Math.round((r.overall || 0) * 100)], ['覆盖度', Math.round((r.coverage || 0) * 100)]].map(([k, v]) => `<div class="stat"><b>${v}</b><span>${k}</span></div>`).join('')}</div>
    <div class="card"><div class="panel-heading"><div><h3>检测报告</h3><span class="sub">${(r.issues || []).length} 条问题线索</span></div><button id="qCheck" type="button">重新检测</button></div>
      <div class="table-wrap"><table class="ro-table"><thead><tr><th>考点</th><th>题数</th><th>通过</th><th>平均质量</th></tr></thead><tbody>${(r.by_point || []).map(x => `<tr><td>${esc(x.point_title || x.point_id)}</td><td>${x.count}</td><td>${x.passed}</td><td>${Math.round((x.average || 0) * 100)}</td></tr>`).join('')}</tbody></table></div>
      ${(r.issues || []).length ? `<div class="issue-list">${r.issues.map(i => `<div class="issue"><span class="ro-badge">${esc(i.kind)}</span> ${esc(i.stem)}<span class="hint">${Math.round(Number(i.value) * 100)}</span></div>`).join('')}</div>` : '<div class="ro-empty">没有发现明显问题。</div>'}
    </div>`;
}

function renderQuiz() {
  if (state.quiz) return renderQuizRunner();
  const list = state.quizzes.length ? state.quizzes.map(q => `<div class="gen-item"><div><b>${esc(q.title)}</b><div class="sub">${q.question_ids.length} 题 · ${q.total_score} 分 · ${q.time_limit} 分钟</div></div><button type="button" data-start="${esc(q.id)}">开始测验</button></div>`).join('') : '<div class="ro-empty">还没有试卷。</div>';
  return `<div class="card"><div class="panel-heading"><div><h3>组卷</h3><span class="sub">默认只用通过质量检测的题</span></div></div>
    <div class="formgrid"><div><label>试卷标题</label><input id="quizTitle" value="限时测验"></div><div><label>限时（分钟）</label><input id="quizTime" type="number" min="5" max="240" value="30"></div></div>
    <button class="primary" id="quizBuild" type="button" style="margin-top:10px">按题库组卷</button></div>
    <div class="card"><h3>已有试卷</h3>${list}</div>`;
}

function renderQuizRunner() {
  const quiz = state.quiz;
  if (state.result) {
    const r = state.result;
    return `<div class="card"><div class="course-top"><h3>${esc(quiz.title)} · 结果</h3><span class="ro-badge">${r.score}/${r.total_score}</span></div>
      <div class="stat-row">${[['得分', r.score], ['正确', r.correct], ['总题数', r.total]].map(([k, v]) => `<div class="stat"><b>${v}</b><span>${k}</span></div>`).join('')}</div>
      ${r.rows.map(x => `<div class="quiz-row ${x.correct ? 'ok' : 'bad'}"><div><b>${x.correct ? '✓' : '✗'}</b> ${esc(x.stem)}</div><div class="sub">你的答案：${esc(x.user_answer || '未作答')}　参考答案：${esc(x.answer)}</div>${x.explanation && x.explanation !== x.answer ? `<div class="sub" style="margin-top:4px"><b>解析：</b>${esc(x.explanation)}</div>` : ''}</div>`).join('')}
      <button id="quizAgain" type="button">返回试卷列表</button></div>`;
  }
  return `<div class="card"><div class="course-top"><h3>${esc(quiz.title)}</h3><span class="ro-badge">${quiz.total_score} 分 · ${quiz.time_limit} 分钟</span></div>
    ${quiz.questions.map((q, i) => `<div class="quiz-q" data-qid="${esc(q.id)}"><div class="question-stem">${i + 1}. ${esc(q.stem)}</div>
      ${q.type === 'choice' ? `<div class="quiz-options">${(q.options || []).map((o, j) => `<label class="check"><input type="radio" name="${esc(q.id)}" value="${'ABCD'[j]}"> ${'ABCD'[j]}. ${esc(o)}</label>`).join('')}</div>` : `<textarea class="quiz-input" rows="3" data-answer="${esc(q.id)}" placeholder="写要点即可，系统按关键词与覆盖度判分"></textarea>`}
    </div>`).join('')}
    <button class="primary" id="quizSubmit" type="button">交卷</button> <button id="quizCancel" type="button">取消</button></div>`;
}

function renderFlash() {
  if (!state.flashcards.length) return '<div class="ro-empty">暂无闪卡。可在「知识中心」提取考点或「有问必答」存为闪卡。</div>';
  const idx = state.flashIndex % state.flashcards.length;
  const c = state.flashcards[idx];
  return `<div class="flash-wrap"><div class="flash-card ${state.flashFlipped ? 'flipped' : ''}" id="flashCard">
      <div class="flash-front"><span class="ro-badge">闪卡 ${idx + 1}/${state.flashcards.length}</span><h3>${esc(c.front)}</h3><p class="sub">点击卡片翻面</p></div>
      <div class="flash-back"><p>${esc(c.back)}</p><div class="sub">${(c.tags || []).map(t => `<span class="ro-badge">${esc(t)}</span>`).join(' ')}</div></div>
    </div>
    <div class="flash-actions">
      <button data-grade="again">重来</button><button data-grade="hard">困难</button><button data-grade="good">一般</button><button data-grade="easy">简单</button>
      ${c.reader_url ? `<a class="btn-link" href="${esc(c.reader_url)}">🎬 看原视频</a>` : ''}
      <button type="button" id="flashAskAi">🤖 问 AI</button>
    </div>
    <div class="hint">今天到期 ${state.flashcards.filter(x => x.due_now).length} 张 · 已复习 ${c.reviews || 0} 次</div></div>`;
}

function renderWrong() {
  if (!state.wrong.length) return '<div class="ro-empty">错题本是空的。做完测验或练习后，错题会自动沉淀到这里，支持一键回跳原视频与让 AI 讲错因。</div>';
  return state.wrong.map(w => `<div class="card wrong-item"><div class="course-top"><h3>${esc(w.point_title || w.stem || '错题')}</h3><span class="ro-badge">${w.resolved ? '已解决' : '待复习'}</span></div>
    <p>${esc(w.stem || '')}</p><div class="sub">你的答案：${esc(w.user_answer || '未作答')}　参考答案：${esc(w.answer || '')}</div>
    ${w.explanation && w.explanation !== w.answer ? `<div class="sub" style="margin-top:4px"><b>解析：</b>${esc(w.explanation)}</div>` : ''}
    <div class="row" style="margin-top:8px;flex-wrap:wrap">
      ${w.reader_url ? `<a class="btn-link primary" href="${esc(w.reader_url)}">🎬 回看原讲视频</a>` : ''}
      ${w.point_title ? `<button type="button" data-w-know="${esc(w.id)}">🎯 看对应考点</button>` : ''}
      <button type="button" data-w-ask="${esc(w.id)}">🤖 让 AI 讲错因</button>
      <button type="button" data-resolve="${esc(w.id)}">${w.resolved ? '重新打开' : '标记已解决'}</button>
      <button class="danger" type="button" data-wdel="${esc(w.id)}">删除</button>
    </div></div>`).join('');
}

function renderMath(el) {
  if (!el || typeof window.renderMathInElement !== 'function') return;
  try {
    window.renderMathInElement(el, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false },
        { left: '\\(', right: '\\)', display: false },
        { left: '\\[', right: '\\]', display: true },
      ],
      throwOnError: false,
    });
  } catch (_) {}
}

function render() {
  const box = $('practiceBody');
  const map = { bank: renderBank, generate: renderGenerate, check: renderCheck, quiz: renderQuiz, flash: renderFlash, wrong: renderWrong };
  box.innerHTML = (map[state.tab] || renderBank)();
  document.querySelectorAll('#practiceTabs button').forEach(b => b.classList.toggle('active', b.dataset.ptab === state.tab));
  bindDynamic();
  renderMath(box);
}

function bindDynamic() {
  document.querySelectorAll('button[data-del]').forEach(b => b.onclick = async () => {
    try { await apiPost(`/api/questions/${encodeURIComponent(b.dataset.del)}/delete`, {}); showToast('已删除'); await reload('bank'); }
    catch (e) { showToast(e.message, false); }
  });
  document.querySelectorAll('button[data-q-ask]').forEach(b => b.onclick = () => {
    const q = state.questions.find(x => x.id === b.dataset.qAsk);
    if (!q) return;
    goQa({ course: q.course_id || state.course, vault: q.vault_id || state.vault, point: q.point_id || '', q: `请详细解析这道题并说明涉及的讲义知识点：\n题目：${q.stem}\n参考答案：${q.answer_text || q.answer || ''}` });
  });
  const gen = $('qGenerate');
  if (gen) gen.onclick = async () => {
    const points = [...document.querySelectorAll('input[data-point]:checked')].map(x => x.value);
    const types = [...document.querySelectorAll('input[data-qtype]:checked')].map(x => x.value);
    if (!types.length) { showToast('至少选一种题型', false); return; }
    const useLlm = Boolean($('qUseLlm')?.checked);
    const oldText = gen.textContent;
    gen.disabled = true;
    gen.textContent = useLlm ? '🤖 AI 正在阅读讲义并命题…' : '正在生成…';
    try {
      const res = await apiPost('/api/questions', {
        course_id: state.course,
        vault_id: state.vault,
        point_ids: points,
        types,
        count: Number($('qCount').value) || 6,
        difficulty: $('qDifficulty').value,
        use_llm: useLlm,
      });
      if (res.generation_mode === 'llm') {
        showToast(`🤖 AI 已深度命制 ${res.total} 道题`);
      } else if (res.generation_mode === 'offline_fallback') {
        showToast(`AI 暂不可用，已用离线规则生成 ${res.total} 道题`);
      } else {
        showToast(`已生成 ${res.total} 道题`);
      }
      state.tab = 'bank';
      await reload('bank');
    } catch (e) { showToast(e.message, false); }
    finally { gen.disabled = false; gen.textContent = oldText; }
  };
  const check = $('qCheck');
  if (check) check.onclick = async () => {
    try {
      state.report = await apiPost('/api/questions/check', { question_ids: state.questions.map(q => q.id) });
      render();
    } catch (e) { showToast(e.message, false); }
  };
  const build = $('quizBuild');
  if (build) build.onclick = async () => {
    try {
      const res = await apiPost('/api/quizzes', { course_id: state.course, title: $('quizTitle').value || '限时测验', time_limit: Number($('quizTime').value) || 30 });
      showToast('试卷已生成');
      await reload('quiz');
      startQuiz(res.quiz.id);
    } catch (e) { showToast(e.message, false); }
  };
  document.querySelectorAll('button[data-start]').forEach(b => b.onclick = () => startQuiz(b.dataset.start));
  const submit = $('quizSubmit');
  if (submit) submit.onclick = async () => {
    const answers = {};
    state.quiz.questions.forEach(q => {
      if (q.type === 'choice') {
        const el = document.querySelector(`input[name="${CSS.escape(q.id)}"]:checked`);
        if (el) answers[q.id] = el.value;
      } else {
        const el = document.querySelector(`textarea[data-answer="${CSS.escape(q.id)}"]`);
        if (el) answers[q.id] = el.value;
      }
    });
    try {
      state.result = await apiPost(`/api/quizzes/${encodeURIComponent(state.quiz.id)}/submit`, { answers });
      await loadPractice();
      showToast('交卷完成');
    } catch (e) { showToast(e.message, false); }
  };
  const cancel = $('quizCancel');
  if (cancel) cancel.onclick = () => { state.quiz = null; state.result = null; render(); };
  const again = $('quizAgain');
  if (again) again.onclick = () => { state.quiz = null; state.result = null; state.tab = 'quiz'; render(); };
  const card = $('flashCard');
  if (card) card.onclick = () => { state.flashFlipped = !state.flashFlipped; render(); };
  document.querySelectorAll('[data-grade]').forEach(b => b.onclick = async () => {
    const c = state.flashcards[state.flashIndex % state.flashcards.length];
    try {
      await apiPost(`/api/flashcards/${encodeURIComponent(c.id)}/review`, { grade: b.dataset.grade });
      state.flashIndex = (state.flashIndex + 1) % state.flashcards.length;
      state.flashFlipped = false;
      await reload('flash');
    } catch (e) { showToast(e.message, false); }
  });
  $('flashAskAi')?.addEventListener('click', () => {
    const c = state.flashcards[state.flashIndex % state.flashcards.length];
    if (c) goQa({ course: c.course_id || state.course, vault: c.vault_id || state.vault, point: c.point_id || '', q: `请帮我深入理解这张闪卡：${c.front}` });
  });
  document.querySelectorAll('[data-w-know]').forEach(b => b.onclick = () => {
    const w = state.wrong.find(x => x.id === b.dataset.wKnow);
    if (w) goKnowledge({ course: w.course_id || state.course, q: w.point_title || '' });
  });
  document.querySelectorAll('[data-w-ask]').forEach(b => b.onclick = () => {
    const w = state.wrong.find(x => x.id === b.dataset.wAsk);
    if (w) goQa({ course: w.course_id || state.course, vault: w.vault_id || state.vault, point: w.point_id || '', q: `这道题我做错了，请结合讲义分析错因并给出正确思路：\n题目：${w.stem}\n我的答案：${w.user_answer || '未作答'}\n参考答案：${w.answer || ''}` });
  });
  document.querySelectorAll('[data-resolve]').forEach(b => b.onclick = async () => {
    try { await apiPost(`/api/wrongbook/${encodeURIComponent(b.dataset.resolve)}/resolve`, {}); await reload('wrong'); }
    catch (e) { showToast(e.message, false); }
  });
  document.querySelectorAll('[data-wdel]').forEach(b => b.onclick = async () => {
    try { await apiPost(`/api/wrongbook/${encodeURIComponent(b.dataset.wdel)}/delete`, {}); await reload('wrong'); }
    catch (e) { showToast(e.message, false); }
  });
}

async function startQuiz(id) {
  try {
    state.quiz = await apiGet(`/api/quizzes/${encodeURIComponent(id)}`);
    state.result = null;
    render();
  } catch (e) { showToast(e.message, false); }
}

async function reload(tab) {
  if (tab) { state.tab = tab; setHash({ tab }); }
  const courseQs = state.course ? '?course=' + encodeURIComponent(state.course) : '';
  const [qs, quizzes, flash, wrong] = await Promise.all([
    apiGet('/api/questions' + courseQs), apiGet('/api/quizzes' + courseQs),
    apiGet('/api/flashcards' + courseQs), apiGet('/api/wrongbook' + courseQs),
  ]);
  state.questions = qs.questions || [];
  state.quizzes = quizzes.quizzes || [];
  state.flashcards = flash.cards || [];
  state.wrong = wrong.items || [];
  state.report = null;
  render();
}

export async function loadPractice(params) {
  try {
    state.course = params?.get('course') ?? state.course ?? '';
    state.vault = params?.get('vault') || '';
    state.prePoint = params?.get('point') || '';
    state.tab = params?.get('tab') || (state.vault || state.prePoint ? 'generate' : (state.tab || 'bank'));
    const [courses, points] = await Promise.all([apiGet('/api/courses'), apiGet('/api/exam-points' + (state.course ? '?course=' + encodeURIComponent(state.course) : ''))]);
    state.courses = courses.courses || [];
    state.points = points.points || [];
    const sel = $('practiceCourse');
    sel.innerHTML = '<option value="">全部课程</option>' + state.courses.map(c => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join('');
    sel.value = state.course;
    await reload(state.tab);
    if (state.prePoint) {
      const cb = document.querySelector(`input[data-point][value="${CSS.escape(state.prePoint)}"]`);
      if (cb) cb.checked = true;
    }
  } catch (e) {
    $('practiceBody').innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
  }
}

export function bindPractice() {
  $('practiceCourse').addEventListener('change', async () => {
    state.course = $('practiceCourse').value;
    state.flashIndex = 0;
    setHash({ course: state.course });
    await loadPractice(new URLSearchParams({ course: state.course, tab: state.tab }));
  });
  $('practiceTabs').addEventListener('click', (ev) => {
    const btn = ev.target.closest('button[data-ptab]');
    if (!btn) return;
    state.tab = btn.dataset.ptab;
    state.quiz = null; state.result = null;
    setHash({ tab: state.tab });
    render();
  });
}
