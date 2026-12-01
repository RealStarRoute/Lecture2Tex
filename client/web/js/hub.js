import { apiGet, apiPost, esc, fmtSec, showToast } from './api.js';

const $ = (id) => document.getElementById(id);

const hubState = {
  vaultLectures: [],
  courses: [],
  hubData: null,
  examFilter: '',
  examScope: 'core',
  globalSearchTimer: null,
};

function readerLink(url, fallbackVault, sec) {
  if (url) return url;
  if (!fallbackVault) return '';
  return `/reader.html?vault=${encodeURIComponent(fallbackVault)}&tab=pdf` + (sec != null ? `&t=${Math.floor(sec)}` : '');
}

export function goQa({ course = '', vault = '', point = '', q = '' } = {}) {
  const u = new URLSearchParams();
  if (course) u.set('course', course);
  if (vault) u.set('vault', vault);
  if (point) u.set('point', point);
  if (q) u.set('q', q);
  location.hash = '#/qa' + (u.toString() ? '?' + u.toString() : '');
}

export function goPractice({ course = '', vault = '', point = '', tab = 'generate' } = {}) {
  const u = new URLSearchParams();
  if (course) u.set('course', course);
  if (vault) u.set('vault', vault);
  if (point) u.set('point', point);
  if (tab) u.set('tab', tab);
  location.hash = '#/practice' + (u.toString() ? '?' + u.toString() : '');
}

export function goKnowledge({ course = '', q = '' } = {}) {
  const u = new URLSearchParams();
  if (course) u.set('course', course);
  if (q) u.set('q', q);
  location.hash = '#/knowledge' + (u.toString() ? '?' + u.toString() : '');
}

/* =========================== 1. 课程讲义总览 =========================== */
export async function loadCoursesHub() {
  const box = $('courseList');
  if (!box) return;
  box.innerHTML = '<div class="ro-loading">正在加载本地讲义与课程…</div>';
  try {
    const [vdata, cdata, lib] = await Promise.all([
      apiGet('/api/vault/lectures'),
      apiGet('/api/courses'),
      apiGet('/api/library').catch(() => ({ items: [] })),
    ]);
    hubState.vaultLectures = vdata.lectures || [];
    hubState.courses = cdata.courses || [];
    const selectedCourse = $('courseSelect')?.value || '';
    const srcEl = $('coursesSource');
    if (srcEl) {
      srcEl.textContent = `本地讲义 ${hubState.vaultLectures.length} 讲 · 目录 ${vdata.vault_dir || 'data/'}`;
    }

    // 按课程分组本地 Vault 讲义
    const groups = new Map();
    for (const lec of hubState.vaultLectures) {
      const cid = lec.course_id || 'vault-single';
      if (selectedCourse && cid !== selectedCourse && lec.course !== selectedCourse) continue;
      if (!groups.has(cid)) {
        groups.set(cid, { id: cid, name: lec.course || '单讲目录', lectures: [] });
      }
      groups.get(cid).lectures.push(lec);
    }

    const parts = [];
    for (const g of groups.values()) {
      const pdfCount = g.lectures.reduce((count, l) =>
        count + (l.has_pdf ? 1 : 0) + (l.has_full_pdf && l.has_audio_pdf ? 1 : 0), 0);
      const vidCount = g.lectures.filter(x => x.has_video).length;
      const cards = g.lectures.map(l => {
        const readUrl = `/reader.html?vault=${encodeURIComponent(l.id)}&tab=${l.has_pdf ? 'pdf' : 'notes'}`;
        const audioUrl = readUrl + '&variant=audio';
        const mainUrl = l.has_audio_pdf && !l.has_full_pdf ? audioUrl : readUrl;
        const badges = [
          l.has_video ? `<span class="badge ok">视频</span>` : '',
          l.has_pdf ? `<span class="badge ok">PDF ${l.pdf_kb}KB</span>` : '',
          l.n_boards ? `<span class="badge">${l.n_boards} 板</span>` : '',
          l.has_audio_pdf && !l.has_full_pdf ? '<span class="badge">仅语音</span>' : '',
          l.healthy === true ? `<span class="badge ok">质量 OK</span>` : '',
        ].filter(Boolean).join(' ');
        return `<article class="lec-card">
          <div class="lec-card-top">
            <strong class="lec-title">${esc(l.title)}</strong>
            <div class="lec-badges">${badges}</div>
          </div>
          <div class="lec-actions">
            <a class="btn-link primary" href="${esc(mainUrl)}">📖 联动阅读</a>
            ${l.has_audio_pdf && l.has_full_pdf ? `<a class="btn-link" href="${esc(audioUrl)}">仅语音讲义</a>` : ''}
            ${l.has_pdf ? `<button type="button" class="btn-sm" data-extract-lec="${esc(l.id)}">🎯 提取考点</button>` : ''}
            <button type="button" class="btn-sm" data-qa-lec="${esc(l.id)}" data-qa-course="${esc(g.id)}">🤖 问 AI</button>
            <button type="button" class="btn-sm" data-prac-lec="${esc(l.id)}" data-prac-course="${esc(g.id)}">📝 刷题</button>
          </div>
        </article>`;
      }).join('');

      parts.push(`<section class="card course-group-card">
        <div class="course-group-head">
          <div>
            <h3>${esc(g.name)}</h3>
            <p class="sub">${g.lectures.length} 讲 · ${vidCount} 份视频 · ${pdfCount} 份成稿 PDF</p>
          </div>
          <div class="course-group-actions">
            ${pdfCount ? `<button type="button" class="primary" data-extract-course="${esc(g.id)}">⚡ 一键归纳整课考点</button>` : ''}
            <button type="button" data-go-knowledge="${esc(g.id)}">📚 知识中心</button>
            <button type="button" data-go-qa-course="${esc(g.id)}">🤖 整课问 AI</button>
            <button type="button" data-go-prac-course="${esc(g.id)}">📝 整课刷题</button>
          </div>
        </div>
        <div class="lec-grid">${cards}</div>
      </section>`);
    }

    // 合入「视频加工」新跑出的任务产物（打通视频加工 → 课程讲义下游入库）
    const jobItems = (lib.items || []).filter(it => !selectedCourse || it.category === selectedCourse);
    if (jobItems.length) {
      const jcards = jobItems.map(it => {
        const hasNotes = (it.artifacts || []).some(a => a.kind === 'notes');
        const dl = (it.artifacts || []).map(a => `<a class="btn-link" href="${esc(a.url)}" target="_blank">⬇ ${esc(a.name)}</a>`).join('');
        return `<article class="lec-card">
          <div class="lec-card-top">
            <strong class="lec-title">${esc(it.title)}</strong>
            <div class="lec-badges"><span class="badge">${esc(it.category || '视频加工')}</span></div>
          </div>
          <div class="lec-actions">
            ${hasNotes ? `<a class="btn-link primary" href="/reader.html?job=${encodeURIComponent(it.job_id)}">📖 联动阅读</a>` : ''}
            ${dl}
          </div>
        </article>`;
      }).join('');
      parts.push(`<section class="card course-group-card">
        <div class="course-group-head">
          <div><h3>视频加工新产物</h3><p class="sub">由「视频加工」自动入库的讲义与转写（${jobItems.length} 项）</p></div>
          <a class="btn-link" href="#/workspace">🎬 去视频加工</a>
        </div>
        <div class="lec-grid">${jcards}</div>
      </section>`);
    }

    if (!parts.length) {
      box.innerHTML = `<div class="ro-empty">暂无本地讲义。可前往「视频加工」上传视频生成讲义，或在「本地讲义」关联已有 PDF/视频。</div>`;
      return;
    }
    box.innerHTML = parts.join('');
  } catch (err) {
    box.innerHTML = `<div class="ro-err">加载课程讲义失败：${esc(err.message)}</div>`;
  }
}

export function bindCoursesHub() {
  const box = $('courseList');
  if (!box) return;
  box.addEventListener('click', async (e) => {
    const btnLec = e.target.closest('[data-extract-lec]');
    if (btnLec) {
      const lid = btnLec.dataset.extractLec;
      const old = btnLec.textContent;
      btnLec.disabled = true;
      btnLec.textContent = '提取中…';
      try {
        const res = await apiPost(`/api/vault/lectures/${encodeURIComponent(lid)}/extract-exam`, {});
        showToast(`已归入「${res.course_name}」：新增 ${res.imported} 讲、归纳 ${res.selected || 0} 条考点`);
        goKnowledge({ course: res.course_id });
      } catch (err) {
        showToast(`提取失败：${err.message}`);
      } finally {
        btnLec.disabled = false;
        btnLec.textContent = old;
      }
      return;
    }
    const btnCourse = e.target.closest('[data-extract-course]');
    if (btnCourse) {
      const cid = btnCourse.dataset.extractCourse;
      const old = btnCourse.textContent;
      btnCourse.disabled = true;
      btnCourse.textContent = '批量归纳中…';
      try {
        const res = await apiPost(`/api/vault/courses/${encodeURIComponent(cid)}/extract-exam`, {});
        showToast(`已扫描 ${res.lectures_scanned} 讲：新增 ${res.imported} 讲（已存在 ${res.duplicates} 讲），共归纳 ${res.selected} 条考点`);
        goKnowledge({ course: res.course_id });
      } catch (err) {
        showToast(`批量提取失败：${err.message}`);
      } finally {
        btnCourse.disabled = false;
        btnCourse.textContent = old;
      }
      return;
    }
    const qaLec = e.target.closest('[data-qa-lec]');
    if (qaLec) return goQa({ course: qaLec.dataset.qaCourse || '', vault: qaLec.dataset.qaLec });
    const pracLec = e.target.closest('[data-prac-lec]');
    if (pracLec) return goPractice({ course: pracLec.dataset.pracCourse || '', vault: pracLec.dataset.pracLec });
    const goK = e.target.closest('[data-go-knowledge]');
    if (goK) return goKnowledge({ course: goK.dataset.goKnowledge });
    const goQaC = e.target.closest('[data-go-qa-course]');
    if (goQaC) return goQa({ course: goQaC.dataset.goQaCourse });
    const goPrC = e.target.closest('[data-go-prac-course]');
    if (goPrC) return goPractice({ course: goPrC.dataset.goPracCourse });
  });
}

/* =========================== 2. 知识中心（单页自然归纳，无子标签） =========================== */
export async function loadKnowledgeHub(params = new URLSearchParams()) {
  const courseParam = params.get('course') || $('courseSelect')?.value || '';
  const qParam = params.get('q') || '';
  if ($('hubSearch')) $('hubSearch').value = qParam;
  hubState.examFilter = qParam.trim().toLowerCase();

  const body = $('hubBody');
  if (body) body.innerHTML = '<div class="ro-loading">正在汇总本课程的讲义、考点、公式与章节脉络…</div>';
  try {
    const qs = courseParam ? `?course=${encodeURIComponent(courseParam)}` : '';
    const data = await apiGet('/api/knowledge-hub' + qs);
    hubState.hubData = data;

    // 同步课程下拉框
    const sel = $('hubCourse');
    if (sel) {
      sel.innerHTML = (data.courses || []).map(c =>
        `<option value="${esc(c.id)}">${esc(c.name)}（${c.lecture_count} 讲）</option>`
      ).join('') || '<option value="">暂无课程</option>';
      if (data.course_id && [...sel.options].some(o => o.value === data.course_id)) {
        sel.value = data.course_id;
      }
    }
    renderKnowledgeHub();
  } catch (err) {
    if (body) body.innerHTML = `<div class="ro-err">加载知识中心失败：${esc(err.message)}</div>`;
  }
}

export function renderKnowledgeHub() {
  const data = hubState.hubData;
  const body = $('hubBody');
  if (!data || !body) return;

  const q = ($('hubSearch')?.value || '').trim().toLowerCase();
  const scope = $('hubScope')?.value || 'core';
  const st = data.stats || {};

  // 统计概览
  const statsHtml = `<div class="stat-row">
    <div class="stat"><b>${st.lecture_count || 0}</b><span>积累讲次</span></div>
    <div class="stat"><b>${st.point_count || 0}</b><span>归纳考点</span></div>
    <div class="stat"><b>${st.formula_count || 0}</b><span>核心公式</span></div>
    <div class="stat"><b>${st.section_count || 0}</b><span>章节脉络</span></div>
  </div>`;

  // 1) 核心考点归纳区（完整保留原证据/公式预览，并强化双向联动）
  let pts = data.points || [];
  if (scope === 'core' && !q && pts.length > 24) {
    const high = pts.filter(p => Number(p.importance || 0) >= 0.7 || Number(p.frequency || 0) >= 2);
    pts = high.length ? high : pts.slice(0, 24);
  }
  if (q) {
    pts = pts.filter(p => (
      `${p.title || ''} ${p.summary || ''} ${p.lecture_title || ''} ${(p.tags || []).join(' ')}`
    ).toLowerCase().includes(q));
  }

  const ptsHtml = pts.length ? pts.map(p => {
    const imp = Math.round(Number(p.importance || 0) * 100);
    const rurl = p.reader_url || readerLink('', p.vault_id, p.start);
    const timeLabel = p.start != null ? fmtSec(p.start) : '';
    const askPrompt = `请详细讲解「${p.title}」的核心原理、适用条件和常见易错点。`;
    return `<article class="hub-point-card">
      <div class="hub-point-top">
        <div>
          <strong class="hub-point-title">${esc(p.title)}</strong>
          <span class="badge ${imp >= 80 ? 'ok' : ''}">重要度 ${imp}%</span>
          ${p.frequency > 1 ? `<span class="badge">出现 ${p.frequency} 讲</span>` : ''}
          <span class="sub">${esc(p.lecture_title || p.document || '')}${timeLabel ? ' · ' + timeLabel : ''}</span>
        </div>
        <div class="hub-point-actions">
          <button type="button" class="btn-sm" data-open-point="${esc(p.id)}">查看证据/公式图</button>
          ${rurl ? `<a class="btn-link btn-sm primary" href="${esc(rurl)}">🎬 看视频/PDF</a>` : ''}
          <button type="button" class="btn-sm" data-ask-point="${esc(p.id)}" data-ask-vault="${esc(p.vault_id || '')}" data-ask-q="${esc(askPrompt)}">🤖 问 AI</button>
          <button type="button" class="btn-sm" data-prac-point="${esc(p.id)}" data-prac-course="${esc(data.course_id || '')}">📝 出题</button>
        </div>
      </div>
      ${p.summary ? `<p class="hub-point-summary">${esc(p.summary)}</p>` : ''}
    </article>`;
  }).join('') : `<div class="ro-empty">
    本课程暂未归纳出考点。点击上方 <b>「⚡ 从本课本地讲义一键归纳考点」</b> 即可直接从本地讲义 PDF 批量提取，或点击「📤 导入外部 PDF/ZIP」。
  </div>`;

  // 2) 本课核心公式速查区（自动从本地讲义 fuse.json 汇总）
  let forms = data.formulas || [];
  if (q) {
    forms = forms.filter(f => `${f.text} ${f.section} ${f.lecture_title}`.toLowerCase().includes(q));
  }
  const formsHtml = forms.length ? `<div class="hub-formula-grid">${forms.slice(0, 36).map(f => `
    <div class="hub-formula-card">
      <div class="hub-formula-meta">
        <span>${esc(f.lecture_title)} · ${esc(f.section)}</span>
        <div>
          <a class="btn-link btn-sm" href="${esc(f.reader_url)}">🎬 ${f.t != null ? fmtSec(f.t) : '定位'}</a>
          <button type="button" class="btn-sm" data-ask-vault="${esc(f.vault_id)}" data-ask-q="${esc('请解释这个公式的物理/数学含义及推导：' + f.text)}">🤖 讲解</button>
        </div>
      </div>
      <div class="hub-formula-body">${esc(f.text)}</div>
    </div>`).join('')}</div>` : '<div class="ro-empty">暂无匹配公式。</div>';

  // 3) 各讲章节脉络区（把同一门课所有讲义按讲次串起来）
  let lecs = data.lectures || [];
  if (q) {
    lecs = lecs.filter(l => (
      `${l.title} ${(l.sections || []).map(s => s.title).join(' ')}`
    ).toLowerCase().includes(q));
  }
  const outlineHtml = lecs.length ? lecs.map(l => {
    const chips = (l.sections || []).map(s =>
      `<a class="sec-chip" href="${esc(s.reader_url)}" title="点击跳到讲义与视频">${esc(s.title)}${s.t_start != null ? ` <em>${fmtSec(s.t_start)}</em>` : ''}</a>`
    ).join('') || '<span class="hint">（暂无节目录）</span>';
    return `<details class="hub-lec-outline" ${lecs.length <= 4 ? 'open' : ''}>
      <summary>
        <strong>${esc(l.title)}</strong>
        <span class="sub">${(l.sections || []).length} 节 · ${l.n_boards || 0} 板</span>
        <span class="hub-lec-links">
          <a href="${esc(l.reader_url)}&tab=pdf" onclick="event.stopPropagation()">📖 阅读</a>
        </span>
      </summary>
      <div class="sec-chip-list">${chips}</div>
    </details>`;
  }).join('') : '<div class="ro-empty">本课程暂无本地讲义目录。</div>';

  body.innerHTML = `
    ${statsHtml}
    <section class="card hub-section">
      <div class="panel-heading">
        <div><h3>核心考点归纳（${pts.length}）</h3><span class="sub">支持查看原文证据、公式原页图，一键直跳视频或送去问 AI / 出题</span></div>
      </div>
      <div class="hub-point-list">${ptsHtml}</div>
    </section>
    <section class="card hub-section">
      <div class="panel-heading">
        <div><h3>课程公式速查（${forms.length}）</h3><span class="sub">自动从本课程全部本地讲义汇总，点击即跳原视频与 PDF</span></div>
      </div>
      ${formsHtml}
    </section>
    <section class="card hub-section">
      <div class="panel-heading">
        <div><h3>课程讲义脉络（${lecs.length} 讲）</h3><span class="sub">按讲次展开章节时间轴，点击任意小节直达对应位置</span></div>
      </div>
      <div class="hub-outline-list">${outlineHtml}</div>
    </section>`;

  // 渲染公式区 KaTeX（若已加载）
  if (typeof window.renderMathInElement === 'function') {
    try {
      window.renderMathInElement(body, {
        delimiters: [{ left: '$$', right: '$$', display: true }, { left: '$', right: '$', display: false }],
        throwOnError: false,
      });
    } catch (_) {}
  }
}

function openPointDrawer(pointId) {
  const pts = hubState.hubData?.points || [];
  const p = pts.find(x => x.id === pointId);
  const drawer = $('examDrawer');
  if (!p || !drawer) return;
  $('examDrawerKicker').textContent = `${p.course || ''} · ${p.lecture_title || p.document || ''}`;
  $('examDrawerTitle').textContent = p.title || '考点详情';
  const sources = (p.sources && p.sources.length ? p.sources : [p]).map(s => {
    const rurl = s.reader_url || readerLink('', s.vault_id || p.vault_id, s.start);
    const imgs = (s.image_pages || []).map(pg => {
      const qs = new URLSearchParams({ course: p.course_id, doc: s.digest, page: pg });
      const u = '/api/exam-points/page?' + qs;
      return `<details class="exam-formula-preview" open>
        <summary>第 ${pg} 页公式原图</summary>
        <a href="${esc(u)}" target="_blank" rel="noopener">新窗打开原页</a>
        <img loading="lazy" src="${esc(u)}" alt="公式原页">
      </details>`;
    }).join('');
    return `<article class="exam-source-entry">
      <div class="hub-point-top">
        <strong>${esc(s.document || s.lecture_title || '讲义来源')}</strong>
        ${rurl ? `<a class="btn-link btn-sm primary" href="${esc(rurl)}">🎬 跳转视频 ${s.start != null ? fmtSec(s.start) : ''}</a>` : ''}
      </div>
      ${s.source_text ? `<blockquote class="exam-evidence">${esc(s.source_text)}</blockquote>` : ''}
      ${imgs}
    </article>`;
  }).join('');
  $('examDrawerBody').innerHTML = `
    <p>${esc(p.summary || '')}</p>
    <div style="display:flex;gap:8px;margin:10px 0 14px;flex-wrap:wrap">
      ${p.reader_url ? `<a class="btn-link primary" href="${esc(p.reader_url)}">🎬 跳到讲义与视频</a>` : ''}
      <button type="button" id="drawerAskAi">🤖 让 AI 讲透这个考点</button>
      <button type="button" id="drawerGenQuiz">📝 针对此考点出题</button>
    </div>
    <h4>讲义原文证据与公式原页</h4>
    ${sources}`;
  $('drawerAskAi')?.addEventListener('click', () => {
    drawer.close();
    goQa({ course: p.course_id || '', vault: p.vault_id || '', point: p.id, q: `请结合讲义详细讲解「${p.title}」的推导与考点。` });
  });
  $('drawerGenQuiz')?.addEventListener('click', () => {
    drawer.close();
    goPractice({ course: p.course_id || '', vault: p.vault_id || '', point: p.id });
  });
  if (!drawer.open) drawer.showModal();
}

export function bindKnowledgeHub() {
  $('hubCourse')?.addEventListener('change', () => {
    const cid = $('hubCourse').value;
    goKnowledge({ course: cid, q: $('hubSearch')?.value || '' });
  });
  $('hubScope')?.addEventListener('change', renderKnowledgeHub);
  $('hubSearch')?.addEventListener('input', renderKnowledgeHub);

  // 一键从本课本地讲义批量归纳考点
  $('hubExtractCourse')?.addEventListener('click', async () => {
    const cid = $('hubCourse')?.value || hubState.hubData?.course_id || '';
    if (!cid) return showToast('请先选择一个包含本地讲义的课程');
    const btn = $('hubExtractCourse');
    const old = btn.textContent;
    btn.disabled = true;
    btn.textContent = '正在批量归纳…';
    try {
      const res = await apiPost(`/api/vault/courses/${encodeURIComponent(cid)}/extract-exam`, {});
      showToast(`已扫描 ${res.lectures_scanned} 讲：新增 ${res.imported} 讲，归纳 ${res.selected} 条考点`);
      await loadKnowledgeHub(new URLSearchParams({ course: res.course_id }));
    } catch (err) {
      showToast(`批量归纳失败：${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = old;
    }
  });

  // 导出本课考前速览 Markdown
  $('hubExportBrief')?.addEventListener('click', async () => {
    const cid = $('hubCourse')?.value || hubState.hubData?.course_id || '';
    const btn = $('hubExportBrief');
    const old = btn.textContent;
    btn.disabled = true;
    btn.textContent = '生成中…';
    try {
      const res = await apiPost('/api/knowledge-hub/export', { course_id: cid, use_llm: false });
      const blob = new Blob([res.markdown || ''], { type: 'text/markdown;charset=utf-8' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `${res.course_name || 'course'}-复习速览.md`;
      a.click();
      URL.revokeObjectURL(a.href);
      showToast(`已导出「${res.course_name}」复习速览`);
    } catch (err) {
      showToast(`导出失败：${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = old;
    }
  });

  // 外部 PDF/ZIP 导入考点表单（完整保留原功能，导入后自动刷新当前知识中心）
  const toggle = $('examImportToggle');
  const panel = $('examImportPanel');
  if (toggle && panel) {
    toggle.addEventListener('click', () => {
      const opening = panel.hidden;
      panel.hidden = !opening;
      toggle.setAttribute('aria-expanded', String(opening));
      if (opening && $('examImportCourse') && hubState.hubData?.course_name && !$('examImportCourse').value) {
        $('examImportCourse').value = hubState.hubData.course_name;
      }
    });
  }
  const fileIn = $('examImportFile');
  fileIn?.addEventListener('change', () => {
    const f = fileIn.files?.[0];
    if ($('examFileName')) $('examFileName').textContent = f ? f.name : '选择文件或拖到这里';
  });
  $('examImportForm')?.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const f = fileIn?.files?.[0];
    const cname = ($('examImportCourse')?.value || '').trim();
    const statusEl = $('examImportStatus');
    const skipEl = $('examImportSkipped');
    if (!f || !cname) {
      if (statusEl) statusEl.textContent = '请填写课程名称并选择 PDF/ZIP 文件。';
      return;
    }
    const submitBtn = ev.target.querySelector('button[type="submit"]');
    if (submitBtn) { submitBtn.disabled = true; submitBtn.textContent = '提取中…'; }
    if (statusEl) statusEl.textContent = '正在上传并提取考点…';
    try {
      const qs = new URLSearchParams({
        course: cname,
        filename: f.name,
        ai: $('examImportAi')?.checked ? '1' : '0',
      });
      const r = await fetch('/api/exam-points/import?' + qs, {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: f,
      });
      const res = await r.json();
      if (!r.ok) throw new Error(res.error || `HTTP ${r.status}`);
      if (statusEl) statusEl.textContent = `新导入 ${res.imported} 份 · 更新 ${res.updated || 0} 份 · 已存在 ${res.duplicates} 份 · 跳过 ${(res.skipped || []).length} 份`;
      if (skipEl) {
        skipEl.hidden = !(res.skipped || []).length;
        skipEl.innerHTML = (res.skipped || []).map(x => `<li>${esc(x.file)}：${esc(x.reason)}</li>`).join('');
      }
      if (fileIn) fileIn.value = '';
      if ($('examFileName')) $('examFileName').textContent = '选择文件或拖到这里';
      showToast(`考点已归入「${cname}」`);
      await loadKnowledgeHub(new URLSearchParams({ course: res.course_id || '' }));
    } catch (err) {
      if (statusEl) statusEl.textContent = `导入失败：${err.message}`;
    } finally {
      if (submitBtn) { submitBtn.disabled = false; submitBtn.textContent = '提取考点'; }
    }
  });

  // 考点/公式卡片点击委托
  $('hubBody')?.addEventListener('click', (e) => {
    const openBtn = e.target.closest('[data-open-point]');
    if (openBtn) return openPointDrawer(openBtn.dataset.openPoint);
    const askBtn = e.target.closest('[data-ask-q]');
    if (askBtn) {
      return goQa({
        course: hubState.hubData?.course_id || '',
        vault: askBtn.dataset.askVault || '',
        point: askBtn.dataset.askPoint || '',
        q: askBtn.dataset.askQ || '',
      });
    }
    const pracBtn = e.target.closest('[data-prac-point]');
    if (pracBtn) {
      return goPractice({
        course: pracBtn.dataset.pracCourse || hubState.hubData?.course_id || '',
        point: pracBtn.dataset.pracPoint || '',
      });
    }
  });
}

/* =========================== 3. 顶栏全局跨讲搜索 =========================== */
export function bindGlobalSearch() {
  const input = $('globalSearchInput');
  const pop = $('globalSearchPop');
  if (!input || !pop) return;

  const closePop = () => { pop.hidden = true; };
  const doSearch = async () => {
    const q = input.value.trim();
    if (!q) { closePop(); return; }
    pop.hidden = false;
    pop.innerHTML = '<div class="ro-loading">正在跨讲检索讲义、公式与考点…</div>';
    try {
      const res = await apiGet('/api/search?q=' + encodeURIComponent(q));
      const pts = (res.points || []).slice(0, 6);
      const hits = (res.content || []).slice(0, 8);
      if (!pts.length && !hits.length) {
        pop.innerHTML = `<div class="gsearch-empty">未找到「${esc(q)}」相关结果。<button type="button" class="btn-sm primary" id="gsAskAi">🤖 直接问 AI</button></div>`;
        $('gsAskAi')?.addEventListener('click', () => { closePop(); goQa({ q }); });
        return;
      }
      const pHtml = pts.length ? `<div class="gsearch-group"><div class="gsearch-label">考点（${pts.length}）</div>${pts.map(p =>
        `<div class="gsearch-item">
          <div><strong>${esc(p.title)}</strong><div class="sub">${esc(p.course || '')} · ${esc((p.summary || '').slice(0, 70))}</div></div>
          <div class="gsearch-ops">
            ${p.reader_url ? `<a class="btn-link btn-sm" href="${esc(p.reader_url)}">🎬 视频</a>` : ''}
            <button type="button" class="btn-sm" data-gs-know="${esc(p.course_id || '')}" data-gs-q="${esc(p.title)}">知识中心</button>
          </div>
        </div>`
      ).join('')}</div>` : '';

      const hHtml = hits.length ? `<div class="gsearch-group"><div class="gsearch-label">讲义与公式（${hits.length}）</div>${hits.map(h =>
        `<div class="gsearch-item">
          <div><strong>${esc(h.title || '')} · ${esc(h.section || '')}</strong><div class="sub">${esc((h.snippet || '').slice(0, 85))}</div></div>
          <div class="gsearch-ops">
            ${h.reader_url ? `<a class="btn-link btn-sm primary" href="${esc(h.reader_url)}">🎬 ${h.start != null ? fmtSec(h.start) : '阅读'}</a>` : ''}
            ${h.vault_id ? `<button type="button" class="btn-sm" data-gs-qa="${esc(h.vault_id)}" data-gs-q="${esc('请结合本讲解释：' + q)}">🤖 问AI</button>` : ''}
          </div>
        </div>`
      ).join('')}</div>` : '';

      pop.innerHTML = `${pHtml}${hHtml}<div class="gsearch-foot"><button type="button" class="btn-sm primary" id="gsAskAi">🤖 用「${esc(q)}」去问 AI</button><button type="button" class="btn-sm" id="gsClose">关闭</button></div>`;
      $('gsAskAi')?.addEventListener('click', () => { closePop(); goQa({ q }); });
      $('gsClose')?.addEventListener('click', closePop);
    } catch (err) {
      pop.innerHTML = `<div class="ro-err">搜索失败：${esc(err.message)}</div>`;
    }
  };

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); doSearch(); }
    if (e.key === 'Escape') closePop();
  });
  $('globalSearchBtn')?.addEventListener('click', doSearch);
  pop.addEventListener('click', (e) => {
    const k = e.target.closest('[data-gs-know]');
    if (k) { closePop(); goKnowledge({ course: k.dataset.gsKnow, q: k.dataset.gsQ }); }
    const qa = e.target.closest('[data-gs-qa]');
    if (qa) { closePop(); goQa({ vault: qa.dataset.gsQa, q: qa.dataset.gsQ }); }
  });
  document.addEventListener('click', (e) => {
    if (!pop.hidden && !pop.contains(e.target) && e.target !== input && e.target !== $('globalSearchBtn')) {
      closePop();
    }
  });
}
