import { apiGet, esc, fmtSec, fmtTime, showToast, pct, STATUS_TEXT } from './api.js';

const $ = (id) => document.getElementById(id);
const state = { courses: [], points: [], pointsSource: '', libItems: [], genItems: [], jobs: [], health: [], loaded: {} };

const EXAM_PAGE_SIZE = 24;
const examView = { page: 1, filters: '', error: '' };
const examFilters = ['examSearch', 'examCourse'];

function courseName(id) {
  const c = state.courses.find(x => x.id === id);
  return c ? c.name : id || '';
}

function pointHay(p) {
  return [p.title, p.summary, p.lecture_title, p.course, p.document, (p.tags || []).join(' ')].join(' ').toLowerCase();
}

function sourceChip(p) {
  if (p.document) {
    return '<span class="source-chip">' + esc(p.document + ' · 第 ' + p.page + ' 页') + '</span>';
  }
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
  rows.innerHTML = '<tr><td colspan="3" class="ro-loading">加载中…</td></tr>';
  examView.error = '';
  try {
    const data = await apiGet('/api/exam-points');
    examView.page = 1;
    state.points = data.points || [];
    state.pointsSource = data.source || '';
    const src = $('examSource');
    src.textContent = { demo: '示例数据', pdf: '从讲义提取', mixed: '含讲义提取结果' }[state.pointsSource] || '';
    src.className = 'ro-badge' + (state.pointsSource === 'demo' ? ' demo' : '');
    src.hidden = !src.textContent;

    const seen = new Map();
    state.points.forEach(p => { if (p.course_id) seen.set(p.course_id, p.course || courseName(p.course_id) || p.course_id); });
    const sel = $('examCourse');
    const cur = sel.value || $('courseSelect').value || '';
    sel.innerHTML = '<option value="">全部课程</option>' + [...seen].map(([id, name]) =>
      `<option value="${esc(id)}">${esc(name)}</option>`).join('');
    if (cur && seen.has(cur)) sel.value = cur;
    renderExam();
  } catch (e) {
    rows.innerHTML = `<tr><td colspan="3" class="ro-error">${esc(e.message)}</td></tr>`;
  }
}

function filteredPoints() {
  const q = ($('examSearch').value || '').trim().toLowerCase();
  const course = $('examCourse').value;
  return state.points.filter(p => (!course || p.course_id === course) && (!q || pointHay(p).includes(q)));
}

function visibleExamPoints(points) {
  if ($('examScope').value === 'all') return points;
  const high = points.filter(point => Number(point.importance) >= 0.8);
  const curated = points.filter(point => point.ai_curated);
  const candidates = curated.length ? curated : high.length ? high : points;
  const byLecture = new Map();
  for (const point of candidates) {
    const lecture = JSON.stringify([point.course_id, point.lecture_id || point.lecture_title || '']);
    if (!byLecture.has(lecture)) byLecture.set(lecture, point);
  }
  // 优先覆盖多个讲次，再按考点原有顺序补足一页。
  const selected = new Set([...byLecture.values()].slice(0, EXAM_PAGE_SIZE));
  for (const point of candidates) {
    if (selected.size >= EXAM_PAGE_SIZE) break;
    selected.add(point);
  }
  return candidates.filter(point => selected.has(point));
}

function shortExamSummary(value) {
  const text = (value || '').trim().replace(/\s+/g, ' ');
  const firstSentence = text.split(/(?<=[。！？!?])|(?<=\.)\s+(?=[A-Z])/, 1)[0];
  const chars = Array.from(firstSentence);
  return chars.length <= 68 ? firstSentence : chars.slice(0, 68).join('').trimEnd() + '…';
}

export function renderExam() {
  const filters = examFilters.map(id => $(id).value);
  const signature = JSON.stringify([$('examScope').value, ...filters]);
  if (examView.filters !== signature) {
    examView.page = 1;
    examView.filters = signature;
  }
  const matching = filteredPoints();
  const list = visibleExamPoints(matching);
  const pageCount = Math.max(1, Math.ceil(list.length / EXAM_PAGE_SIZE));
  examView.page = Math.max(1, Math.min(examView.page, pageCount));
  const start = (examView.page - 1) * EXAM_PAGE_SIZE;
  const end = Math.min(start + EXAM_PAGE_SIZE, list.length);
  $('examPageControls').hidden = pageCount <= 1;
  $('examPrev').disabled = examView.page <= 1;
  $('examNext').disabled = examView.page >= pageCount;
  $('examExport').disabled = !list.length;
  $('examClear').disabled = !filters.some(Boolean);
  const count = $('examResultCount');
  if (!list.length) {
    count.textContent = '0 条考点';
  } else if ($('examScope').value === 'core') {
    count.textContent = `${list.length} 条核心考点 · 共 ${matching.length} 条匹配`;
  } else {
    count.textContent = `${start + 1}–${end} 条，共 ${list.length} 条`;
  }
  const emptyText = state.points.length || filters.some(Boolean) ? '没有匹配的考点，试试清除筛选。' : '暂无考点，导入讲义后即可查看。';
  const row = (p) => `
    <tr class="clickable" data-id="${esc(p.id)}">
      <td class="exam-point-cell">
        <button type="button" class="exam-point-title">${esc(p.title)}</button>
        ${p.summary ? `<div class="exam-point-summary">${esc(shortExamSummary(p.summary))}</div>` : ''}
        ${p.sources?.some(source => source.formula_pages?.length) ? '<div class="exam-formula-note">公式见讲义原页</div>' : ''}
      </td>
      <td data-label="来源">${sourceChip(p)}</td>
      <td data-label="标签">${(p.tags || []).map(t => `<span class="ro-badge">${esc(t)}</span>`).join(' ') || '—'}</td>
    </tr>`;
  $('examRows').innerHTML = list.length ? list.slice(start, end).map(row).join('') : `
    <tr><td colspan="3" class="${examView.error ? 'ro-error' : 'ro-empty'}">
      ${esc(examView.error ? '考点加载失败。' + examView.error : emptyText)}
    </td></tr>`;
}

function sourceDetails(p) {
  const quote = text => text ? '<blockquote class="exam-evidence">' + esc(text) + '</blockquote>' : '';
  if (!p.sources?.length) {
    return '<article class="exam-source-entry">' + sourceChip(p)
      + ' <span class="sub">' + esc(p.lecture_title || '') + '</span>' + quote(p.source_text) + '</article>';
  }
  return p.sources.map(source => {
    const pageRange = source.evidence_page === source.evidence_end_page
      ? source.evidence_page : source.evidence_page + '–' + source.evidence_end_page;
    const time = source.start == null ? '' : fmtSec(source.start)
      + (source.end == null ? '' : '–' + fmtSec(source.end));
    const preview = (source.image_pages || []).map(page => {
      const query = new URLSearchParams({ course: p.course_id, doc: source.digest, page });
      const url = '/api/exam-points/page?' + query;
      return `<details class="exam-formula-preview">
        <summary>查看第 ${page} 页公式</summary>
        <a href="${esc(url)}" target="_blank" rel="noopener">新窗口打开原页</a>
        <img loading="lazy" data-src="${esc(url)}" alt="${esc(source.document)} 第 ${page} 页">
      </details>`;
    }).join('');
    const missing = (source.formula_pages || []).filter(page => !source.image_pages?.includes(page));
    const note = missing.length
      ? `<p class="exam-formula-note">公式见 PDF 第 ${missing.join('、')} 页。${preview ? '' : '旧版讲义可重新导入生成预览。'}</p>`
      : '';
    return `<article class="exam-source-entry"><strong>${esc(source.document)}</strong>
      <p class="sub">${esc(['原文第 ' + pageRange + ' 页', time].filter(Boolean).join(' · '))}</p>
      ${quote(source.source_text)}${preview}${note}</article>`;
  }).join('');
}

export function openExamDrawer(id) {
  const p = state.points.find(x => x.id === id);
  if (!p) return;
  $('examDrawerKicker').textContent = [p.course || courseName(p.course_id), p.lecture_title || p.lecture_id].filter(Boolean).join(' · ');
  $('examDrawerTitle').textContent = p.title || '考点';
  $('examDrawerBody').innerHTML = `
    <div class="exam-detail-meta">
      <span>置信度 ${pct(p.confidence)}%</span>
      ${(p.tags || []).map(t => `<span class="ro-badge">${esc(t)}</span>`).join(' ')}
    </div>
    ${p.summary ? `<h4>概述</h4><p>${esc(p.summary)}</p>` : ''}
    <h4>讲义出处</h4>${sourceDetails(p)}`;
  $('examDrawerBody').querySelectorAll('.exam-formula-preview').forEach(details => {
    details.addEventListener('toggle', () => {
      if (!details.open) return;
      const img = details.querySelector('img');
      if (!img.src) img.src = img.dataset.src;
    });
  });
  $('examDrawer').showModal();
}

export function closeExamDrawer() {
  $('examDrawer').close();
}

export function exportExamCsv() {
  const list = visibleExamPoints(filteredPoints());
  if (!list.length) { showToast('没有可导出的考点', false); return; }
  const escCsv = (value) => {
    const text = String(value ?? '');
    const safe = typeof value === 'string' && /^[\t\r\n]|^\s*[=+@-]/.test(text) ? "'" + text : text;
    return '"' + safe.replace(/"/g, '""') + '"';
  };
  const rows = [['考点', '课程', '讲次', '时间', '标签', '概述', '来源文件与页码']];
  list.forEach(p => rows.push([
    p.title, p.course || courseName(p.course_id), p.lecture_title || p.lecture_id,
    p.start != null ? fmtSec(p.start) : '', (p.tags || []).join(' '),
    [p.summary, p.sources?.some(source => source.formula_pages?.length) ? '公式见讲义原页' : ''].filter(Boolean).join(' '),
    (p.sources || []).map(s => s.document + ' 第 ' + s.page + ' 页').join('；'),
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
    const mode = (j.params || {}).mode === 'notes' ? '完整讲义' : '视频总结（仅语音）';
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

export function bindExamImport() {
  const panel = $('examImportPanel');
  const toggle = $('examImportToggle');
  const form = $('examImportForm');
  const course = $('examImportCourse');
  const fileInput = $('examImportFile');
  const ai = $('examImportAi');
  const drop = $('examDrop');
  const status = $('examImportStatus');
  const skipped = $('examImportSkipped');
  const button = form.querySelector('button[type=submit]');

  function showStatus(message, kind = '') {
    status.textContent = message;
    status.dataset.kind = kind;
  }

  function showFile() {
    const file = fileInput.files[0];
    $('examFileName').textContent = file ? file.name : '选择文件或拖到这里';
    $('examFileHint').textContent = file
      ? `${(file.size / 1024 / 1024).toFixed(2)} MB · 点击更换文件`
      : '带文本层的 PDF 或 ZIP · 最大 64 MB';
  }

  toggle.addEventListener('click', async () => {
    panel.hidden = !panel.hidden;
    toggle.setAttribute('aria-expanded', String(!panel.hidden));
    toggle.textContent = panel.hidden ? '导入讲义' : '收起导入';
    if (panel.hidden) return;
    const selectedCourse = $('examCourse').selectedOptions[0];
    if (!course.value && selectedCourse?.value) course.value = selectedCourse.textContent;
    course.focus();
    try {
      const data = await apiGet('/api/courses');
      $('examImportCourses').replaceChildren(...(data.courses || []).map(item => new Option(item.name, item.name)));
    } catch {
      $('examImportCourses').replaceChildren();
    }
  });

  fileInput.addEventListener('change', showFile);
  drop.addEventListener('dragover', event => {
    event.preventDefault();
    if (!fileInput.disabled) drop.classList.add('is-over');
  });
  drop.addEventListener('dragleave', () => drop.classList.remove('is-over'));
  drop.addEventListener('drop', event => {
    event.preventDefault();
    drop.classList.remove('is-over');
    if (fileInput.disabled) return;
    const files = event.dataTransfer.files;
    if (files.length !== 1) {
      showStatus('请选择一份 PDF，或将多份 PDF 打包成一个 ZIP。', 'error');
      return;
    }
    fileInput.files = files;
    showFile();
  });

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (button.disabled) return;
    const file = fileInput.files[0];
    const name = course.value.trim();
    if (!file || !name) {
      showStatus('请填写课程名称并选择文件。', 'error');
      return;
    }
    if (!/\.(pdf|zip)$/i.test(file.name) || file.size > 64 * 1024 * 1024 || !file.size) {
      showStatus('请选择非空的 PDF 或 ZIP，文件不得超过 64 MB。', 'error');
      return;
    }
    button.disabled = fileInput.disabled = course.disabled = ai.disabled = true;
    form.setAttribute('aria-busy', 'true');
    button.textContent = '提取中…';
    showStatus(ai.checked ? '正在读取讲义并请 DeepSeek 精简考点…' : '正在读取讲义并提取考点…', 'pending');
    skipped.hidden = true;
    skipped.replaceChildren();
    try {
      const query = new URLSearchParams({ course: name, filename: file.name, ai: ai.checked ? '1' : '0' });
      const data = await apiGet('/api/exam-points/import?' + query, {
        method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: file,
      });
      const updated = data.updated || 0;
      const curated = data.ai && data.selected ? ` · DeepSeek 精简为 ${data.selected} 条` : '';
      showStatus(`新导入 ${data.imported} 份 · ${updated ? '已更新 ' + updated + ' 份 · ' : ''}已导入 ${data.duplicates} 份 · 跳过 ${data.skipped.length} 份${curated}`,
        data.imported || updated || data.duplicates ? 'success' : 'error');
      skipped.replaceChildren(...data.skipped.map(item => {
        const row = document.createElement('li');
        row.textContent = item.file + '：' + item.reason;
        return row;
      }));
      skipped.hidden = !data.skipped.length;
      if (data.imported || updated || data.duplicates) {
        fileInput.value = '';
        showFile();
        await loadExam();
        examFilters.forEach(id => { $(id).value = ''; });
        $('examCourse').value = data.course_id;
        $('examCourse').dispatchEvent(new Event('change'));
      }
    } catch (error) {
      showStatus(error.message, 'error');
    } finally {
      button.disabled = fileInput.disabled = course.disabled = ai.disabled = false;
      button.textContent = '提取考点';
      form.removeAttribute('aria-busy');
    }
  });
}

export function bindExamRows() {
  function turnPage(offset) {
    examView.page += offset;
    renderExam();
    const heading = $('examListHeading');
    heading.focus({ preventScroll: true });
    heading.scrollIntoView({ block: 'start' });
  }
  $('examPrev').addEventListener('click', () => turnPage(-1));
  $('examNext').addEventListener('click', () => turnPage(1));
  $('examClear').addEventListener('click', () => {
    examFilters.forEach(id => { $(id).value = ''; });
    $('examSearch').dispatchEvent(new Event('input'));
    $('examSearch').focus();
  });
  $('examDrawer').addEventListener('click', event => {
    if (event.target === event.currentTarget) closeExamDrawer();
  });
  $('examRows').addEventListener('click', (ev) => {
    const tr = ev.target.closest('tr[data-id]');
    if (tr) openExamDrawer(tr.dataset.id);
  });
}
