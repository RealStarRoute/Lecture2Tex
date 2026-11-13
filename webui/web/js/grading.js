import { apiGet, apiPost, esc, showToast } from './api.js';

const $ = (id) => document.getElementById(id);
const state = { assignments: [], assignment: '', submissions: [], stats: null, detail: null };

const STATUS = { pending: '待批', graded: '已批', review: '待复核', confirmed: '已确认', appealed: '申诉中' };
const STATUS_CLASS = { pending: 'mid', graded: 'high', review: 'low', confirmed: 'high', appealed: 'mid' };

function setHash(extra) {
  const u = new URLSearchParams((location.hash.split('?')[1] || ''));
  Object.entries(extra).forEach(([k, v]) => { if (v) u.set(k, v); else u.delete(k); });
  const qs = u.toString();
  history.replaceState(null, '', '#/grading' + (qs ? '?' + qs : ''));
}

function renderStats() {
  const s = state.stats || {};
  const items = [
    ['提交人数', s.count ?? 0], ['已批', s.graded ?? 0], ['平均分', s.average ?? '—'],
    ['最高', s.highest ?? '—'], ['最低', s.lowest ?? '—'], ['待复核', s.review ?? 0],
  ];
  $('gradeStats').innerHTML = items.map(([k, v]) => `<div class="stat"><b>${v}</b><span>${k}</span></div>`).join('') +
    `<div class="stat bars"><span>分布</span>${Object.entries(s.buckets || {}).map(([k, v]) => `<div class="dist"><span>${esc(k)}</span><i style="width:${Math.min(100, v * 18)}%"></i><b>${v}</b></div>`).join('')}</div>`;
}

function renderStudents() {
  const box = $('gradeStudents');
  $('gradeCount').textContent = `${state.submissions.length} 人`;
  if (!state.submissions.length) { box.innerHTML = '<div class="ro-empty">这份作业还没有提交。</div>'; return; }
  box.innerHTML = state.submissions.map(s => `
    <div class="grade-row ${state.detail?.submission?.id === s.id ? 'on' : ''}" data-sid="${esc(s.id)}">
      <div><b>${esc(s.student)}</b><div class="sub">${esc(s.student_id || '')} · ${esc(s.submitted || '')}</div></div>
      <div class="grade-score"><span class="conf ${STATUS_CLASS[s.status] || 'mid'}">${esc(STATUS[s.status] || s.status)}</span><b>${s.score == null ? '—' : s.score}</b></div>
    </div>`).join('');
  box.querySelectorAll('.grade-row').forEach(row => row.onclick = () => loadSubmission(row.dataset.sid));
}

function renderDetail() {
  const box = $('gradeDetail');
  const d = state.detail;
  if (!d) { box.innerHTML = '<div class="ro-empty">选择左侧学生查看作答与评分。</div>'; return; }
  const s = d.submission;
  const a = d.assignment || {};
  const rows = s.rows || [];
  box.innerHTML = `
    <div class="course-top"><div><h3>${esc(s.student)} <span class="hint">${esc(s.student_id || '')}</span></h3><span class="sub">${esc(a.title || '')} · ${esc(s.submitted || '')}</span></div>
      <span class="conf ${STATUS_CLASS[s.status] || 'mid'}">${esc(STATUS[s.status] || s.status)}</span></div>
    <div class="stat-row">${[['建议分', s.suggested_score ?? '—'], ['当前分', s.score ?? '—'], ['置信度', s.confidence == null ? '—' : Math.round(s.confidence * 100) + '%']].map(([k, v]) => `<div class="stat"><b>${v}</b><span>${k}</span></div>`).join('')}</div>
    <div class="grade-preview">${esc(s.text || '（无文本预览）').replace(/\n/g, '<br>')}</div>
    ${rows.length ? `<div class="table-wrap"><table class="ro-table"><thead><tr><th>题号</th><th>得分</th><th>正确性</th><th>步骤</th><th>表达</th><th>置信度</th><th>命中关键词</th></tr></thead><tbody>${rows.map(r => `<tr><td>${r.no}</td><td>${r.earned}/${r.points}</td><td>${Math.round(r.correctness * 100)}</td><td>${Math.round(r.steps * 100)}</td><td>${Math.round(r.expression * 100)}</td><td>${Math.round(r.confidence * 100)}%</td><td>${(r.hits || []).map(h => `<span class="ro-badge">${esc(h)}</span>`).join(' ')}</td></tr>`).join('')}</tbody></table></div>` : ''}
    <div class="rubric-row">${(s.rubric || []).map(r => `<div class="rubric"><span>${esc(r.name)} · ${r.weight}%</span><b>${r.earned}</b></div>`).join('')}</div>
    <div class="feedback"><b>反馈</b>${(s.feedback || []).map(f => `<p>${esc(f)}</p>`).join('')}</div>
    ${(s.common_errors || []).length ? `<div class="hint">本作业共性错误：${s.common_errors.map(esc).join('；')}</div>` : ''}
    <div class="grade-actions">
      <input id="gradeScore" type="number" min="0" max="100" step="0.5" value="${s.suggested_score ?? s.score ?? ''}" style="width:100px">
      <button id="gradeAccept" type="button" class="primary">采纳并确认</button>
      ${s.status === 'pending' || s.status === 'review' ? '<button id="gradeRun" type="button">AI 建议批改</button>' : ''}
      <button id="gradeAppeal" type="button">申诉</button>
    </div>`;
  const run = $('gradeRun');
  if (run) run.onclick = async () => {
    try { await apiPost(`/api/grading/${encodeURIComponent(s.id)}/grade`, {}); showToast('已生成建议分'); await refreshAssignment(s.id); }
    catch (e) { showToast(e.message, false); }
  };
  $('gradeAccept').onclick = async () => {
    const raw = $('gradeScore').value.trim();
    if (!raw) { showToast('请先填写分数，或先点“AI 建议批改”', false); return; }
    const score = Number(raw);
    if (!Number.isFinite(score)) { showToast('分数格式不正确', false); return; }
    try {
      await apiPost(`/api/grading/${encodeURIComponent(s.id)}/accept`, { score });
      showToast('已确认成绩'); await refreshAssignment(s.id);
    } catch (e) { showToast(e.message, false); }
  };
  $('gradeAppeal').onclick = async () => {
    const reason = prompt('申诉理由：');
    if (!reason) return;
    try { await apiPost(`/api/grading/${encodeURIComponent(s.id)}/appeal`, { reason }); showToast('已提交申诉'); await refreshAssignment(s.id); }
    catch (e) { showToast(e.message, false); }
  };
}

function renderSimilarity(data) {
  const box = document.getElementById('gradeSimilarityBox');
  if (!box) return;
  const pairs = data.pairs || [];
  box.hidden = false;
  box.innerHTML = '<b>相似度检测</b> · 阈值 ' + Math.round((data.threshold || 0) * 100) + '% · 命中 ' + pairs.length + ' 对';
  if (!pairs.length) {
    box.innerHTML += ' 未发现需要复核的相似答案。';
    return;
  }
  pairs.forEach(p => {
    const row = document.createElement('div');
    row.className = 'similarity-item';
    row.textContent = Math.round((p.score || 0) * 100) + '% · ' + (p.left_student || p.left_id) + ' ↔ ' + (p.right_student || p.right_id) + ' · ' + (p.left_excerpt || '');
    box.appendChild(row);
  });
}

async function checkSimilarity() {
  if (!state.assignment) return;
  const box = document.getElementById('gradeSimilarityBox');
  if (!box) return;
  box.hidden = false;
  box.textContent = '检测中…';
  try {
    const data = await apiGet('/api/grading/similarity?assignment=' + encodeURIComponent(state.assignment));
    renderSimilarity(data);
  } catch (e) {
    box.textContent = e.message;
  }
}

async function loadSubmission(sid) {
  try {
    state.detail = await apiGet('/api/grading/' + encodeURIComponent(sid));
    renderStudents();
    renderDetail();
  } catch (e) { showToast(e.message, false); }
}

async function refreshAssignment(sid) {
  const data = await apiGet('/api/grading?assignment=' + encodeURIComponent(state.assignment));
  state.submissions = data.submissions || [];
  state.stats = data.stats || {};
  renderStats();
  renderStudents();
  if (sid) await loadSubmission(sid); else renderDetail();
}

async function loadAssignment() {
  if (!state.assignment) { $('gradeStudents').innerHTML = '<div class="ro-empty">暂无作业。</div>'; return; }
  const data = await apiGet('/api/grading?assignment=' + encodeURIComponent(state.assignment));
  state.submissions = data.submissions || [];
  state.stats = data.stats || {};
  state.detail = null;
  const simBox = document.getElementById('gradeSimilarityBox');
  if (simBox) { simBox.hidden = true; simBox.textContent = ''; }
  $('gradeExport').href = '/api/grading/export.csv?assignment=' + encodeURIComponent(state.assignment);
  renderStats();
  renderStudents();
  renderDetail();
}

export async function loadGrading(params) {
  try {
    state.assignment = params?.get('assignment') || state.assignment || '';
    const data = await apiGet('/api/grading');
    state.assignments = data.assignments || [];
    const sel = $('gradeAssignment');
    sel.innerHTML = state.assignments.map(a => `<option value="${esc(a.id)}">${esc(a.title)} · ${esc(a.course)}</option>`).join('') || '<option value="">暂无作业</option>';
    if (!state.assignment && state.assignments.length) state.assignment = state.assignments[0].id;
    sel.value = state.assignment;
    await loadAssignment();
  } catch (e) {
    $('gradeStudents').innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
  }
}

export function bindGrading() {
  const simBtn = document.getElementById('gradeSimilarity');
  if (simBtn) simBtn.addEventListener('click', checkSimilarity);
  $('gradeAssignment').addEventListener('change', async () => {
    state.assignment = $('gradeAssignment').value;
    setHash({ assignment: state.assignment });
    await loadAssignment();
  });
  $('gradeBatch').addEventListener('click', async () => {
    if (!state.assignment) return;
    if (!confirm('对这份作业的所有未确认提交批量批改？')) return;
    try {
      const res = await apiPost('/api/grading', { assignment_id: state.assignment });
      showToast(`已批改 ${res.graded} 份`);
      await loadAssignment();
    } catch (e) { showToast(e.message, false); }
  });
}
