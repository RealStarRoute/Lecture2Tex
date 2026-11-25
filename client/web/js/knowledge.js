import { apiGet, esc, fmtSec, showToast, pct, importanceLabel, masteryLabel } from './api.js';

const $ = (id) => document.getElementById(id);
const state = { courses: [], course: '', tab: 'points', data: {}, loaded: false };

function setHash(extra) {
  const u = new URLSearchParams((location.hash.split('?')[1] || ''));
  Object.entries(extra).forEach(([k, v]) => { if (v) u.set(k, v); else u.delete(k); });
  const qs = u.toString();
  history.replaceState(null, '', '#/knowledge' + (qs ? '?' + qs : ''));
}

function courseName(id) {
  const c = state.courses.find(x => x.id === id);
  return c ? c.name : id || '';
}

async function ensureData() {
  if (!state.loaded) {
    const [courses, points, knowledgeDoc, terms, formulas, exams, graph, mindmap, compare, timeline, syllabus] = await Promise.all([
      apiGet('/api/courses'), apiGet('/api/exam-points'), apiGet('/api/knowledge'), apiGet('/api/glossary'),
      apiGet('/api/formulas'), apiGet('/api/past-exams'), apiGet('/api/graph'),
      apiGet('/api/mindmap'), apiGet('/api/compare'), apiGet('/api/timeline'), apiGet('/api/syllabus'),
    ]);
    state.courses = courses.courses || [];
    Object.assign(state.data, { courses, points, knowledge: knowledgeDoc, terms, formulas, exams, graph, mindmap, compare, timeline, syllabus });
    state.loaded = true;
  }
  const sel = $('knowledgeCourse');
  const cur = state.course;
  sel.innerHTML = '<option value="">全部课程</option>' + state.courses.map(c =>
    `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join('');
  sel.value = cur || '';
}

function filteredPoints() {
  const q = ($('knowledgeSearch').value || '').trim().toLowerCase();
  let items = state.data.knowledge?.points || state.data.points?.points || [];
  if (state.course) items = items.filter(p => p.course_id === state.course);
  if (q) items = items.filter(p => [p.title, p.summary, p.course, p.lecture_title, (p.tags || []).join(' ')]
    .join(' ').toLowerCase().includes(q));
  return items;
}

function filteredTerms() {
  const q = ($('knowledgeSearch').value || '').trim().toLowerCase();
  let items = state.data.terms?.terms || [];
  if (state.course) items = items.filter(t => t.course_id === state.course);
  if (q) items = items.filter(t => [t.term, t.en, t.definition, (t.tags || []).join(' ')]
    .join(' ').toLowerCase().includes(q));
  return items;
}

function filteredFormulas() {
  const q = ($('knowledgeSearch').value || '').trim().toLowerCase();
  let items = state.data.formulas?.formulas || [];
  if (q) items = items.filter(f => [f.name, f.note, (f.tags || []).join(' ')].join(' ').toLowerCase().includes(q));
  return items;
}

function table(headers, rows) {
  return `<div class="table-wrap"><table class="ro-table"><thead><tr>${headers.map(h => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
}

function renderPoints() {
  const items = filteredPoints();
  if (!items.length) return '<div class="ro-empty">没有匹配的知识点。</div>';
  return table(['知识点', '讲次', '重要度', '掌握度', '关联', '标签'], items.map(p => `
    <tr>
      <td><b>${esc(p.title)}</b><div class="sub">${esc(p.summary || '')}</div>
        ${p.has_formula_source ? `<a href="#/exam?${esc(new URLSearchParams({ course: p.course_id, q: p.title }))}">查看公式原页</a>` : ''}</td>
      <td>${p.lecture_no != null ? 'L' + String(p.lecture_no).padStart(2, '0') : esc(p.lecture_id || '')}<div class="sub">${esc(p.lecture_title || '')}</div></td>
      <td>${importanceLabel(p.importance)}</td>
      <td><div class="bar"><i style="width:${pct(p.mastery)}%"></i></div><div class="sub">${masteryLabel(p.mastery)}</div></td>
      <td>${(p.related || []).slice(0, 4).map(x => `<span class="ro-badge">${esc(x)}</span>`).join(' ') || '<span class="hint">—</span>'}</td>
      <td>${(p.tags || []).map(t => `<span class="ro-badge">${esc(t)}</span>`).join(' ')}</td>
    </tr>`));
}

function renderTerms() {
  const items = filteredTerms();
  if (!items.length) return '<div class="ro-empty">没有匹配的术语。</div>';
  return table(['术语', '英文', '定义', '讲次', '标签'], items.map(t => `
    <tr><td><b>${esc(t.term)}</b></td><td>${esc(t.en || '—')}</td>
    <td>${esc(t.definition || '')}</td>
    <td>${t.lecture_no != null ? 'L' + String(t.lecture_no).padStart(2, '0') : '—'}</td>
    <td>${(t.tags || []).map(x => `<span class="ro-badge">${esc(x)}</span>`).join(' ')}</td></tr>`));
}

function renderFormulas() {
  const items = filteredFormulas();
  if (!items.length) return '<div class="ro-empty">没有匹配的公式。</div>';
  return `<div class="formula-grid">${items.map(f => `
    <div class="formula-card"><div class="course-top"><h3>${esc(f.name)}</h3>${(f.tags || []).map(t => `<span class="ro-badge">${esc(t)}</span>`).join(' ')}</div>
    <pre class="formula-tex">${esc(f.latex)}</pre><p class="sub">${esc(f.note || '')}</p></div>`).join('')}</div>`;
}

function renderExams() {
  const q = ($('knowledgeSearch').value || '').trim().toLowerCase();
  let papers = state.data.exams?.papers || [];
  let questions = state.data.exams?.questions || [];
  if (state.course) {
    papers = papers.filter(p => p.course_id === state.course);
    questions = questions.filter(p => p.course_id === state.course);
  }
  if (q) questions = questions.filter(p => [p.stem, p.point_title, p.paper].join(' ').toLowerCase().includes(q));
  if (!papers.length) return '<div class="ro-empty">暂无真题映射。</div>';
  return papers.map(paper => {
    const list = questions.filter(x => x.paper_id === paper.id);
    return `<div class="card"><div class="course-top"><h3>${esc(paper.course)} · ${paper.year} ${esc(paper.name)}</h3><span class="ro-badge">${list.length} 题</span></div>
      ${list.map(q => `<details class="exam-q"><summary><b>${esc(q.type === 'choice' ? '选择' : q.type === 'fill' ? '填空' : '简答')}</b> ${esc(q.stem)}</summary>
        ${(q.options || []).length ? `<ol class="exam-options">${q.options.map(o => `<li>${esc(o)}</li>`).join('')}</ol>` : ''}
        <div class="exam-answer"><b>参考答案：</b>${esc(q.answer || '')}</div>
        <div class="sub">来源：L${q.lecture_no || '?'} · ${esc(q.point_title || '')} · 难度 ${esc(q.difficulty || '')}</div>
      </details>`).join('')}</div>`;
  }).join('');
}

function tree(node) {
  return `<li><span>${esc(node.name)}</span>${(node.children || []).length ? `<ul>${node.children.map(tree).join('')}</ul>` : ''}</li>`;
}

function renderMindmap() {
  const data = state.data.mindmap || { children: [] };
  return `<div class="mindmap"><div class="mindmap-root">${esc(data.name || '知识导图')}</div><ul>${(data.children || []).map(tree).join('')}</ul></div>`;
}

function renderCompare() {
  const q = ($('knowledgeSearch').value || '').trim().toLowerCase();
  let rows = state.data.compare?.rows || [];
  if (q) rows = rows.filter(r => r.tag.toLowerCase().includes(q) || (r.points || []).some(p => p.title.toLowerCase().includes(q)));
  if (!rows.length) return '<div class="ro-empty">暂无对比数据。</div>';
  return table(['标签', '考点', '重要度', '掌握度', '讲次'], rows.flatMap(r => (r.points || []).map(p => `
    <tr><td><span class="ro-badge">${esc(r.tag)}</span></td><td><b>${esc(p.title)}</b></td>
    <td>${importanceLabel(p.importance)}</td><td>${pct(p.mastery)}%</td><td>L${p.lecture_no || '?'}</td></tr>`)));
}

function renderTimeline() {
  const q = ($('knowledgeSearch').value || '').trim().toLowerCase();
  let items = state.data.timeline?.items || [];
  if (q) items = items.filter(x => (x.lecture_title || '').toLowerCase().includes(q) || (x.points || []).some(p => p.title.toLowerCase().includes(q)));
  if (!items.length) return '<div class="ro-empty">暂无时间线。</div>';
  return `<div class="timeline">${items.map(x => `<div class="timeline-item"><div class="timeline-dot"></div>
    <div class="timeline-body"><b>L${String(x.lecture_no || 0).padStart(2, '0')} ${esc(x.lecture_title || '')}</b>
    <div class="timeline-points">${(x.points || []).map(p => `<span class="ro-badge">${esc(p.title)}</span>`).join(' ')}</div></div></div>`).join('')}</div>`;
}

function renderSyllabus() {
  const courses = state.data.syllabus?.courses || [];
  if (!courses.length) return '<div class="ro-empty">暂无大纲数据。</div>';
  return courses.filter(c => !state.course || c.id === state.course).map(c => `
    <div class="card"><div class="course-top"><h3>${esc(c.name)}</h3><span class="ro-badge">${c.covered_count}/${c.lecture_count} 讲有考点</span></div>
      <div class="syllabus-list">${(c.lectures || []).map(l => `<div class="syllabus-row ${l.covered ? '' : 'missing'}">
        <span class="no">L${String(l.no || 0).padStart(2, '0')}</span><span class="tt">${esc(l.title)}</span>
        <span class="cnt">${l.point_count} 考点${l.high_count ? ` · ${l.high_count} 高频` : ''}</span></div>`).join('')}</div></div>`).join('');
}

export function renderKnowledge() {
  const box = $('knowledgeBody');
  if (!box) return;
  const map = { points: renderPoints, terms: renderTerms, formulas: renderFormulas,
    exams: renderExams, mindmap: renderMindmap, compare: renderCompare,
    timeline: renderTimeline, syllabus: renderSyllabus };
  box.innerHTML = (map[state.tab] || renderPoints)();
  document.querySelectorAll('#knowledgeTabs button').forEach(b => b.classList.toggle('active', b.dataset.ktab === state.tab));
}

export async function loadKnowledge(params) {
  try {
    await ensureData();
    state.tab = params?.get('tab') || state.tab || 'points';
    state.course = params?.get('course') || state.course || '';
    $('knowledgeCourse').value = state.course;
    const src = $('knowledgeSource');
    src.textContent = state.data.points?.source === 'demo' ? '示例数据' : '本地汇总';
    src.className = 'ro-badge' + (state.data.points?.source === 'demo' ? ' demo' : '');
    renderKnowledge();
  } catch (e) {
    $('knowledgeBody').innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
  }
}

function exportCurrent() {
  const rows = [['类型', '标题', '说明', '课程', '讲次', '标签']];
  if (state.tab === 'terms') {
    filteredTerms().forEach(t => rows.push(['术语', t.term, t.definition, courseName(t.course_id), t.lecture_no || '', (t.tags || []).join(' ')]));
  } else if (state.tab === 'formulas') {
    filteredFormulas().forEach(f => rows.push(['公式', f.name, f.latex + ' — ' + (f.note || ''), '', '', (f.tags || []).join(' ')]));
  } else if (state.tab === 'exams') {
    (state.data.exams?.questions || []).forEach(q => rows.push(['真题', q.stem, q.answer || '', q.course || '', q.lecture_no || '', q.type || '']));
  } else {
    filteredPoints().forEach(p => rows.push(['知识点', p.title, p.summary, p.course, p.lecture_no || '', (p.tags || []).join(' ')]));
  }
  if (rows.length === 1) { showToast('当前视图没有可导出的内容', false); return; }
  const csv = '\ufeff' + rows.map(r => r.map(v => '"' + String(v ?? '').replace(/"/g, '""') + '"').join(',')).join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  a.download = `知识库-${state.tab}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export function bindKnowledge() {
  $('knowledgeCourse').addEventListener('change', () => {
    state.course = $('knowledgeCourse').value;
    setHash({ course: state.course });
    renderKnowledge();
  });
  $('knowledgeSearch').addEventListener('input', renderKnowledge);
  $('knowledgeTabs').addEventListener('click', (ev) => {
    const btn = ev.target.closest('button[data-ktab]');
    if (!btn) return;
    state.tab = btn.dataset.ktab;
    setHash({ tab: state.tab });
    renderKnowledge();
  });
  $('knowledgeExport').addEventListener('click', exportCurrent);
}
