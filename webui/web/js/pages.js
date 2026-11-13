import { apiGet, esc, fmtSec, fmtTime, showToast, pct, importanceLabel, masteryLabel, STATUS_TEXT } from './api.js';

const $ = (id) => document.getElementById(id);
const state = { courses: [], points: [], pointsSource: '', libItems: [], genItems: [], jobs: [], health: [], loaded: {} };

function courseName(id) {
  const c = state.courses.find(x => x.id === id);
  return c ? c.name : id || '';
}

function pointHay(p) {
  return [p.title, p.summary, p.lecture_title, p.course, (p.tags || []).join(' ')].join(' ').toLowerCase();
}

function sourceChip(p) {
  if (!p.lecture_id) return '<span class="ro-badge">无来源</span>';
  const no = p.lecture_no != null ? 'L' + String(p.lecture_no).padStart(2, '0') : p.lecture_id;
  const at = p.start != null ? ' ' + fmtSec(p.start) : '';
  return `<span class="source-chip" title="来源：${esc(p.lecture_title || '')}">${esc(no + at)}</span>`;
}

export async function loadCourseSelect() {
  const sel = $('courseSelect');
  if (!sel) return;
  try {
    const data = await apiGet('/api/courses');
    state.courses = data.courses || [];
    sel.innerHTML = '<option value="">全部课程</option>' + state.courses.map(c =>
      `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join('');
  } catch (e) {
    sel.innerHTML = '<option value="">课程加载失败</option>';
  }
}

export async function loadCourses() {
  const box = $('courseList');
  box.innerHTML = '<div class="ro-loading">加载中…</div>';
  try {
    const [data, health] = await Promise.all([
      apiGet('/api/courses'),
      apiGet('/api/health').catch(() => ({ courses: [] })),
    ]);
    state.courses = data.courses || [];
    state.health = health.courses || [];
    const src = $('coursesSource');
    src.textContent = data.source === 'demo' ? '示例数据' : (data.source === 'jobs' ? '来自任务分类' : '');
    src.className = 'ro-badge' + (data.source === 'demo' ? ' demo' : '');
    if (!state.courses.length) {
      box.innerHTML = '<div class="ro-empty">还没有课程。先在“工作台”跑一个讲义任务，或配置 data/courses.json。</div>';
      return;
    }
    box.innerHTML = state.courses.map(c => {
      const lectures = (c.lectures || []).map(l => `
        <div class="lecture-row" ${l.job_id ? `data-job="${esc(l.job_id)}" style="cursor:pointer"` : ''}>
          <span class="no">${l.no != null ? 'L' + String(l.no).padStart(2, '0') : '—'}</span>
          <span class="tt">${esc(l.title || '未命名讲次')}</span>
          <span class="ro-badge">${esc(STATUS_TEXT[l.status] || l.status || '未开始')}</span>
          <span class="cnt">${Number(l.exam_point_count || 0)} 考点</span>
        </div>`).join('') || '<div class="ro-empty">暂无讲次</div>';
      const h = state.health.find(x => x.id === c.id);
      const healthBadge = h ? `<span class="conf ${h.level === 'good' ? 'high' : h.level === 'warn' ? 'mid' : 'low'}">健康 ${h.score}</span>` : '';
      const issues = h && h.issues.length ? `<div class="course-issues">${h.issues.map(x => `<div>⚠ ${esc(x)}</div>`).join('')}</div>` : '';
      return `<div class="course-card">
        <div class="course-top"><h3>${esc(c.name)}</h3><span class="ro-badge">${esc(c.term || '')}</span>${healthBadge}</div>
        <p class="sub">${esc(c.description || '')}</p>
        ${issues}
        <div class="lecture-list">${lectures}</div>
      </div>`;
    }).join('');
    box.querySelectorAll('.lecture-row[data-job]').forEach(el => {
      el.onclick = () => {
        location.hash = '#/workspace';
        setTimeout(() => window.selectJob && window.selectJob(el.dataset.job), 80);
      };
    });
  } catch (e) {
    box.innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
  }
}

export async function loadExam() {
  const rows = $('examRows');
  rows.innerHTML = '<tr><td colspan="6" class="ro-loading">加载中…</td></tr>';
  try {
    const data = await apiGet('/api/exam-points');
    state.points = data.points || [];
    state.pointsSource = data.source || '';
    const src = $('examSource');
    src.textContent = state.pointsSource === 'demo' ? '示例数据' : '';
    src.className = 'ro-badge' + (state.pointsSource === 'demo' ? ' demo' : '');

    const seen = new Map();
    state.points.forEach(p => { if (p.course_id) seen.set(p.course_id, p.course || courseName(p.course_id) || p.course_id); });
    const sel = $('examCourse');
    const cur = sel.value || $('courseSelect').value || '';
    sel.innerHTML = '<option value="">全部课程</option>' + [...seen].map(([id, name]) =>
      `<option value="${esc(id)}">${esc(name)}</option>`).join('');
    if (cur && seen.has(cur)) sel.value = cur;
    renderExam();
  } catch (e) {
    rows.innerHTML = `<tr><td colspan="6" class="ro-error">${esc(e.message)}</td></tr>`;
  }
}

function filteredPoints() {
  const q = ($('examSearch').value || '').trim().toLowerCase();
  const course = $('examCourse').value;
  const importance = $('examImportance').value;
  const mastery = $('examMastery').value;
  return state.points.filter(p => {
    if (course && p.course_id !== course) return false;
    const imp = Number(p.importance) || 0;
    if (importance === 'high' && imp < 0.8) return false;
    if (importance === 'mid' && !(imp >= 0.5 && imp < 0.8)) return false;
    if (importance === 'low' && imp >= 0.5) return false;
    const mas = Number(p.mastery) || 0;
    if (mastery === 'low' && mas >= 0.4) return false;
    if (mastery === 'mid' && !(mas >= 0.4 && mas < 0.75)) return false;
    if (mastery === 'high' && mas < 0.75) return false;
    if (q && !pointHay(p).includes(q)) return false;
    return true;
  });
}

export function renderExam() {
  const list = filteredPoints();
  const high = state.points.filter(p => (Number(p.importance) || 0) >= 0.8).length;
  const low = state.points.filter(p => (Number(p.mastery) || 0) < 0.4).length;
  $('examStats').innerHTML = [
    ['考点总数', state.points.length], ['当前结果', list.length],
    ['高频考点', high], ['未掌握', low],
  ].map(([label, value]) => `<div class="stat"><b>${value}</b><span>${label}</span></div>`).join('');
  $('examRows').innerHTML = list.length ? list.map(p => `
    <tr class="clickable" data-id="${esc(p.id)}">
      <td><b>${esc(p.title)}</b><div class="sub">${esc(p.summary || '')}</div></td>
      <td>${importanceLabel(p.importance)}</td>
      <td class="num">${Number(p.frequency || 0)}</td>
      <td>${sourceChip(p)}</td>
      <td><div class="bar"><i style="width:${pct(p.mastery)}%"></i></div><div class="sub">${masteryLabel(p.mastery)}</div></td>
      <td>${(p.tags || []).map(t => `<span class="ro-badge">${esc(t)}</span>`).join(' ')}</td>
    </tr>`).join('') : '<tr><td colspan="6" class="ro-empty">没有符合条件的考点</td></tr>';
}

export function openExamDrawer(id) {
  const p = state.points.find(x => x.id === id);
  if (!p) return;
  $('examDrawerKicker').textContent = [p.course || courseName(p.course_id), p.lecture_title || p.lecture_id].filter(Boolean).join(' · ');
  $('examDrawerTitle').textContent = p.title || '考点';
  $('examDrawerBody').innerHTML = `
    <h4>概述</h4><p>${esc(p.summary || '暂无概述')}</p>
    <h4>来源</h4><p>${sourceChip(p)} <span class="sub">${esc(p.lecture_title || '')}</span></p>
    ${p.source_text ? `<blockquote style="border-left:3px solid var(--line2);padding:6px 10px;color:var(--fg2);background:var(--bg3);border-radius:6px">${esc(p.source_text)}</blockquote>` : ''}
    <h4>重要度 / 掌握度</h4>
    <p>${importanceLabel(p.importance)} 重要度 ${pct(p.importance)}% · ${masteryLabel(p.mastery)} ${pct(p.mastery)}%</p>
    <h4>标签</h4><p>${(p.tags || []).map(t => `<span class="ro-badge">${esc(t)}</span>`).join(' ') || '—'}</p>
    <h4>置信度</h4><p><span class="conf ${Number(p.confidence) >= 0.75 ? 'high' : Number(p.confidence) >= 0.5 ? 'mid' : 'low'}">${pct(p.confidence)}%</span></p>`;
  $('examDrawer').classList.add('open');
  $('examMask').classList.add('open');
}

export function closeExamDrawer() {
  $('examDrawer').classList.remove('open');
  $('examMask').classList.remove('open');
}

export function exportExamCsv() {
  const list = filteredPoints();
  if (!list.length) { showToast('没有可导出的考点', false); return; }
  const escCsv = (v) => '"' + String(v ?? '').replace(/"/g, '""') + '"';
  const rows = [['考点', '课程', '讲次', '时间', '重要度', '频次', '掌握度', '标签', '概述']];
  list.forEach(p => rows.push([
    p.title, p.course || courseName(p.course_id), p.lecture_title || p.lecture_id,
    p.start != null ? fmtSec(p.start) : '', pct(p.importance), p.frequency || 0,
    pct(p.mastery), (p.tags || []).join(' '), p.summary || '',
  ]));
  const csv = '\ufeff' + rows.map(r => r.map(escCsv).join(',')).join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  a.download = '考点汇总.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export async function loadLibrary() {
  const box = $('libList');
  box.innerHTML = '<div class="ro-loading">加载中…</div>';
  try {
    const [data, gen] = await Promise.all([apiGet('/api/library'), apiGet('/api/generated')]);
    state.libItems = data.items || [];
    state.genItems = gen.items || [];
    renderLibrary();
  } catch (e) {
    box.innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
  }
}

export function renderLibrary() {
  const box = $('libList');
  const q = ($('libSearch').value || '').trim().toLowerCase();
  const kind = $('libKind').value;
  const items = state.libItems.filter(it => {
    if (q && !((it.title || '') + ' ' + (it.category || '')).toLowerCase().includes(q)) return false;
    if (kind && !(it.artifacts || []).some(a => a.kind === kind)) return false;
    return true;
  });
  const generated = state.genItems.filter(it => {
    if (q && !((it.title || '') + ' ' + (it.course || '') + ' ' + (it.kind_label || '')).toLowerCase().includes(q)) return false;
    if (kind && kind !== 'notes') return false;
    return true;
  });
  if (!items.length && !generated.length) {
    box.innerHTML = '<div class="ro-empty">还没有资料。跑一个转写/讲义任务，或去“资料生成”生成一份。</div>';
    return;
  }
  const jobCards = items.map(it => `
    <div class="course-card">
      <div class="course-top"><h3>${esc(it.title)}</h3><span class="ro-badge">${esc(it.category || '未分类')}</span></div>
      <p class="sub">${esc(STATUS_TEXT[it.status] || it.status || '')}</p>
      <div class="lecture-list">
        ${(it.artifacts || []).filter(a => !kind || a.kind === kind).map(a => `
          <a class="lecture-row" href="${esc(a.url)}" download style="color:var(--fg)">
            <span class="no">${a.kind === 'notes' ? 'PDF' : a.kind === 'summary' ? 'MD' : 'TXT'}</span>
            <span class="tt">${esc(a.name)}</span>
            <span class="cnt">下载</span>
          </a>`).join('')}
      </div>
    </div>`);
  const genCards = generated.map(it => `
    <div class="course-card">
      <div class="course-top"><h3>${esc(it.title)}</h3><span class="ro-badge demo">生成资料</span></div>
      <p class="sub">${esc(it.kind_label || it.kind)} · ${esc(it.course || '全部课程')} · ${it.sections || 0} 节</p>
      <div class="lecture-list">
        ${(it.files || []).map(f => `<a class="lecture-row" href="${esc(f.url)}" download style="color:var(--fg)">
          <span class="no">${esc(f.name.split('.').pop().toUpperCase())}</span><span class="tt">${esc(f.name)}</span><span class="cnt">下载</span></a>`).join('')}
        <a class="lecture-row" href="#/generate" style="color:var(--acc2)"><span class="no">↗</span><span class="tt">打开资料生成</span><span class="cnt">预览</span></a>
      </div>
    </div>`);
  box.innerHTML = genCards.concat(jobCards).join('');
}
export async function runSearch() {
  const q = ($('searchInput').value || '').trim();
  const box = $('searchResults');
  if (!q) { box.innerHTML = '<div class="ro-empty">输入关键词后搜索。</div>'; return; }
  box.innerHTML = '<div class="ro-loading">搜索中…</div>';
  try {
    const data = await apiGet('/api/search?q=' + encodeURIComponent(q));
    const groups = [];
    if ((data.courses || []).length) {
      groups.push(`<div class="result-group"><h3>课程</h3>${data.courses.map(c =>
        `<div class="result-item"><a href="#/courses">${esc(c.name)}</a><span class="meta">${esc(c.term || '')}</span></div>`).join('')}</div>`);
    }
    if ((data.points || []).length) {
      groups.push(`<div class="result-group"><h3>考点</h3>${data.points.map(p =>
        `<div class="result-item"><a href="#/exam?q=${encodeURIComponent(q)}">${esc(p.title)}</a><span class="meta">${esc(p.course || courseName(p.course_id))} · ${sourceChip(p)}</span></div>`).join('')}</div>`);
    }
    if ((data.lectures || []).length) {
      groups.push(`<div class="result-group"><h3>讲次</h3>${data.lectures.map(l =>
        `<div class="result-item"><a href="#/workspace" data-job="${esc(l.job_id || '')}">${esc(l.title)}</a><span class="meta">${esc(l.course_name || '')}</span></div>`).join('')}</div>`);
    }
    if ((data.content || []).length) {
      groups.push(`<div class="result-group"><h3>转写 / 总结原文</h3>${data.content.map(c =>
        `<div class="result-item"><a href="#/workspace" data-job="${esc(c.job_id)}">${esc(c.title)}</a><span class="meta">${c.kind === 'transcript' ? (c.start != null ? fmtSec(c.start) : '') : '总结'} · ${esc(c.snippet || '')}</span></div>`).join('')}</div>`);
    }
    box.innerHTML = groups.length ? groups.join('') : '<div class="ro-empty">没有找到相关内容。</div>';
    box.querySelectorAll('[data-job]').forEach(el => {
      if (!el.dataset.job) return;
      el.onclick = () => { location.hash = '#/workspace'; setTimeout(() => window.selectJob && window.selectJob(el.dataset.job), 80); };
    });
  } catch (e) {
    box.innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
  }
}
export async function loadJobs() {
  const rows = $('jobsRows');
  rows.innerHTML = '<tr><td colspan="5" class="ro-loading">加载中…</td></tr>';
  try {
    const data = await apiGet('/api/jobs');
    state.jobs = data.jobs || [];
    const cats = [...new Set(state.jobs.map(j => j.category || '未分类'))].sort();
    const cs = $('jobsCourse');
    if (cs) {
      const cur = cs.value;
      cs.innerHTML = '<option value="">全部分类</option>' + cats.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
      if (cats.includes(cur)) cs.value = cur;
    }
    renderJobs();
  } catch (e) {
    rows.innerHTML = `<tr><td colspan="5" class="ro-error">${esc(e.message)}</td></tr>`;
  }
}

export function renderJobs() {
  const rows = $('jobsRows');
  if (!rows) return;
  const kind = $('jobsKind')?.value || '';
  const status = $('jobsStatus')?.value || '';
  const course = $('jobsCourse')?.value || '';
  const q = ($('jobsSearch')?.value || '').trim().toLowerCase();
  const jobs = state.jobs.filter(j => {
    const mode = (j.params || {}).mode || 'summary';
    if (kind && mode !== kind) return false;
    if (status && j.status !== status) return false;
    if (course && (j.category || '未分类') !== course) return false;
    if (q && !((j.title || '') + ' ' + j.id + ' ' + (j.category || '')).toLowerCase().includes(q)) return false;
    return true;
  });
  if (!jobs.length) {
    rows.innerHTML = '<tr><td colspan="5" class="ro-empty">没有符合筛选条件的任务。</td></tr>';
    return;
  }
  rows.innerHTML = jobs.map(j => {
    const mode = (j.params || {}).mode === 'notes' ? '完整讲义' : '转写 + 总结';
    return `<tr class="clickable" data-job="${esc(j.id)}">
      <td><b>${esc(j.title || j.id)}</b><div class="sub">${esc(j.id)} · ${esc(mode)}</div></td>
      <td>${esc(j.category || '未分类')}</td>
      <td><span class="ro-badge">${esc(STATUS_TEXT[j.status] || j.status || '')}</span></td>
      <td><div class="bar"><i style="width:${pct(j.progress)}%"></i></div><div class="sub">${pct(j.progress)}%</div></td>
      <td><a href="#/workspace">打开</a></td>
    </tr>`;
  }).join('');
  rows.querySelectorAll('tr[data-job]').forEach(tr => {
    tr.onclick = (ev) => {
      if (ev.target.tagName === 'A') return;
      location.hash = '#/workspace';
      setTimeout(() => window.selectJob && window.selectJob(tr.dataset.job), 80);
    };
  });
}
export async function loadSettings() {
  const box = $('settingsSystem');
  box.innerHTML = '<div class="ro-loading">加载中…</div>';
  try {
    const s = await apiGet('/api/system');
    const rows = [
      ['运行设备', s.device], ['Python', s.python], ['ASR 模型', s.asr_model],
      ['LLM 来源', s.llm_provider], ['LLM 模型', s.llm_model], ['LLM 地址', s.llm_base_url],
      ['讲义流水线', s.notes_pipeline ? '可用' : '不可用'],
      ['API Key', s.has_key ? '已配置（' + s.key_masked + '）' : '未配置'],
    ];
    box.innerHTML = '<div class="table-wrap"><table class="ro-table"><tbody>' +
      rows.map(([k, v]) => `<tr><th style="width:150px">${esc(k)}</th><td>${esc(v ?? '')}</td></tr>`).join('') +
      '</tbody></table></div>';
  } catch (e) {
    box.innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
  }
}

export function bindExamRows() {
  $('examRows').addEventListener('click', (ev) => {
    const tr = ev.target.closest('tr[data-id]');
    if (tr) openExamDrawer(tr.dataset.id);
  });
}
