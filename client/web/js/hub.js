import { apiGet, apiPost, esc, showToast } from './api.js';

const $ = (id) => document.getElementById(id);

const hubState = {
  vaultLectures: [],
  localClient: false,
  vaultDir: '',
  alertsMap: {},
  distilledIds: new Set(),
  alertsOpen: new Set(),
  globalSearchTimer: null,
};

function renderAlertsHtml(lectureId, alerts) {
  if (!alerts || !alerts.length) return '';
  const row = (a) => {
    const jumpUrl = `/reader.html?vault=${encodeURIComponent(lectureId)}&tab=notes&t=${Math.floor(a.time_sec || 0)}`;
    return `<div class="alert-line alert-${esc(a.kind)}">
      <span class="alert-tag">${esc(a.icon)} ${esc(a.label)}</span>
      <a class="alert-ts" href="${esc(jumpUrl)}" title="点击跳到原视频对应时刻">${esc(a.time_str)}</a>
      <span class="alert-txt">${esc(a.text)}</span>
    </div>`;
  };
  const top = alerts.slice(0, 2).map(row).join('');
  const rest = alerts.slice(2);
  if (!rest.length) {
    return `<div class="lec-alerts">${top}</div>`;
  }
  return `<div class="lec-alerts">${top}
    <details class="alert-more">
      <summary>展开其余 ${rest.length} 条课堂提醒</summary>
      ${rest.map(row).join('')}
    </details>
  </div>`;
}

function renderCoursesSource() {
  const source = $('coursesSource');
  if (!source) return;
  const { vaultDir, localClient, vaultLectures } = hubState;
  const label = `本地讲义 ${vaultLectures.length} 讲`;
  if (!localClient || !vaultDir || typeof window.pywebview?.api?.pku_storage !== 'function') {
    source.textContent = `${label} · 目录 ${vaultDir || 'data/'}`;
    return;
  }

  source.innerHTML = `<button type="button" class="vault-folder">
    <span>${label}</span>
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         stroke-width="1.8" stroke-linejoin="round" aria-hidden="true">
      <path d="M3 18V5a2 2 0 0 1 2-2h5l3 3h6a2 2 0 0 1 2 2v2M3 19l3-9h17l-3 9a2 2 0 0 1-2 1H5a2 2 0 0 1-2-1Z"/>
    </svg>
    <span class="vault-path">${esc(vaultDir)}</span>
  </button>`;
  const button = source.querySelector('button');
  button.title = `打开课程资料文件夹 · ${vaultDir}`;
  button.setAttribute('aria-label', `${label}，打开课程资料文件夹 ${vaultDir}`);
  button.addEventListener('click', async () => {
    button.disabled = true;
    try {
      const result = await window.pywebview.api.pku_storage('open', 'vault');
      if (result?.error || !result?.current?.vault) {
        showToast(result?.error || '当前客户端无法打开课程资料文件夹', false);
      }
    } catch {
      showToast('无法打开课程资料文件夹，请检查目录是否可用', false);
    } finally {
      button.disabled = false;
    }
  });
}

export async function loadCloudCourses() {
  hubState.localClient = false;
  const box = $('courseList');
  $('coursesSource').textContent = '云端讲义';
  box.innerHTML = '<div class="ro-loading">正在加载云端讲义…</div>';
  try {
    const catalog = await apiGet('/api/cloud/catalog');
    const courses = Object.entries(catalog.courses || {});
    box.innerHTML = courses.map(([id, course]) => {
      const pdf = `/api/cloud/pdf/${encodeURIComponent(id)}`;
      const booklet = course.file ? `<a class="btn-link" href="${esc(pdf)}">整课合订本 PDF</a>` : '';
      const lectures = Object.entries(course.lectures || {}).map(([key, lecture]) => {
        const href = `${pdf}/lectures/${encodeURIComponent(key)}`;
        return `<li><a href="${esc(href)}">${esc(lecture.title || lecture.date || key)}</a></li>`;
      }).join('');
      return `<section class="card course-group-card">
        <div class="course-group-head"><h3>${esc(course.clean_name || course.raw_name || id)}</h3>${booklet}</div>
        ${lectures ? `<ul>${lectures}</ul>` : ''}
      </section>`;
    }).join('') || `<div class="ro-empty">${catalog.online ? '暂无云端讲义。' : '云端讲义暂时无法读取。'}</div>`;
  } catch (err) {
    box.innerHTML = `<div class="ro-err">加载云端讲义失败：${esc(err.message)}</div>`;
  }
}

export async function loadCoursesHub() {
  const box = $('courseList');
  if (!box) return;
  box.innerHTML = '<div class="ro-loading">正在加载本地讲义与课堂提醒…</div>';
  try {
    const [vdata, lib, alertsRes] = await Promise.all([
      apiGet('/api/vault/lectures'),
      apiGet('/api/library').catch(() => ({ items: [] })),
      apiGet('/api/tools/alerts').catch(() => ({ alerts: {} })),
    ]);
    hubState.vaultLectures = vdata.lectures || [];
    hubState.localClient = Boolean(vdata.local_client);
    hubState.alertsMap = alertsRes.alerts || {};
    const selectedCourse = $('courseSelect')?.value || '';
    hubState.vaultDir = vdata.vault_dir || '';
    renderCoursesSource();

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
        const readUrl = `/reader.html?vault=${encodeURIComponent(l.id)}&tab=${l.has_pdf ? 'pdf' : 'notes'}` + (l.has_audio_pdf && !l.has_full_pdf ? '&variant=audio' : '');
        const pdfUrl = `/api/vault/lectures/${encodeURIComponent(l.id)}/pdf` + (l.has_audio_pdf && !l.has_full_pdf ? '?variant=audio' : '');
        const csHash = `#/cheatsheet?course=${encodeURIComponent(g.id)}&lecture=${encodeURIComponent(l.id)}`;
        const badges = [
          l.review_warnings > 0
            ? `<button type="button" class="badge warn-btn" data-review-lec="${esc(l.id)}" data-review-title="${esc(l.title)}" title="PDF 中已用红下划线与 ?N 标出待确认疑点，点击核对或一键消除红标">⚠ ${l.review_warnings} 处待确认</button>`
            : '',
          l.has_video ? `<span class="badge ok">视频</span>` : '',
          l.has_pdf ? `<span class="badge ok">PDF ${l.pdf_kb}KB</span>` : '',
          l.n_boards ? `<span class="badge">${l.n_boards} 板</span>` : '',
          l.has_audio_pdf && !l.has_full_pdf ? '<span class="badge">仅语音</span>' : '',
        ].filter(Boolean).join(' ');
        const hasDistilled = hubState.distilledIds.has(l.id) || Array.isArray(hubState.alertsMap[l.id]);
        const isOpen = hasDistilled && hubState.alertsOpen.has(l.id);
        const alertsHtml = hasDistilled
          ? (renderAlertsHtml(l.id, hubState.alertsMap[l.id]) || '<div class="lec-alerts-empty">✓ 已扫描本讲语音，未发现明确的作业、考试或调课通知。</div>')
          : '';
        const alertBtnCls = hasDistilled ? 'btn-sm amber' : 'btn-sm';
        const alertBtnTxt = hasDistilled ? (isOpen ? '📌 查看提醒 ▴' : '📌 查看提醒 ▾') : '📌 提炼提醒';
        return `<article class="lec-card" data-lec-card="${esc(l.id)}">
          <div class="lec-card-top">
            <strong class="lec-title">${esc(l.title)}</strong>
            <div class="lec-badges">${badges}</div>
          </div>
          <div class="lec-actions">
            <a class="btn-link primary" href="${esc(readUrl)}" title="讲义与视频时间戳联动阅读">📖 联动阅读</a>
            <div class="export-dd">
              <button type="button" class="btn-sm" data-export-toggle="1">⬇ 导出 PDF ▾</button>
              <div class="export-menu" hidden>
                <button type="button" data-styled-lec="${esc(l.id)}" data-styled-mode="ipad">✏️ iPad 留白批注版</button>
                <button type="button" data-styled-lec="${esc(l.id)}" data-styled-mode="print">🖨 打印省纸紧凑版</button>
              </div>
            </div>
            <button type="button" class="${alertBtnCls}" data-distill-lec="${esc(l.id)}" title="${hasDistilled ? '点击展开或隐藏本讲课堂提醒' : '用大模型纠错凝练本讲的作业/考试/答疑提醒'}">${alertBtnTxt}</button>
            <a class="btn-link" href="${esc(csHash)}">📑 速查卡</a>
          </div>
          <div class="lec-alerts-slot" ${isOpen ? '' : 'hidden'}>${alertsHtml}</div>
        </article>`;
      }).join('');

      parts.push(`<section class="card course-group-card">
        <div class="course-group-head">
          <div>
            <h3>${esc(g.name)}</h3>
            <p class="sub">${g.lectures.length} 讲 · ${vidCount} 份视频 · ${pdfCount} 份成稿 PDF</p>
          </div>
          <div class="course-group-actions">
            ${pdfCount ? `<button type="button" class="primary" data-booklet-course="${esc(g.id)}">📘 整课合订本 PDF</button>` : ''}
            <a class="btn-link" href="#/cheatsheet?course=${encodeURIComponent(g.id)}">📑 A4 速查卡</a>
            <a class="btn-link" href="#/exam-map?course=${encodeURIComponent(g.id)}">🔥 真题反查</a>
          </div>
        </div>
        <div class="lec-grid">${cards}</div>
      </section>`);
    }

    const jobItems = (lib.items || []).filter(it => !selectedCourse || it.category === selectedCourse);
    if (jobItems.length) {
      const jcards = jobItems.map(it => {
        const dl = (it.artifacts || []).map(a => `<a class="btn-link" href="${esc(a.url)}" target="_blank">⬇ ${esc(a.name)}</a>`).join('');
        return `<article class="lec-card">
          <div class="lec-card-top">
            <strong class="lec-title">${esc(it.title)}</strong>
            <div class="lec-badges"><span class="badge">${esc(it.category || '视频加工')}</span></div>
          </div>
          <div class="lec-actions">${dl}</div>
        </article>`;
      }).join('');
      parts.push(`<section class="card course-group-card">
        <div class="course-group-head">
          <div><h3>视频加工新产物</h3><p class="sub">由「视频加工」生成的讲义与转写（${jobItems.length} 项）</p></div>
          <a class="btn-link" href="#/workspace">🎬 去视频加工</a>
        </div>
        <div class="lec-grid">${jcards}</div>
      </section>`);
    }

    if (!parts.length) {
      box.innerHTML = `<div class="ro-empty">暂无本地讲义。可前往「视频加工」上传课程视频生成出版级 PDF 讲义。</div>`;
      return;
    }
    box.innerHTML = parts.join('');
  } catch (err) {
    box.innerHTML = `<div class="ro-err">加载课程讲义失败：${esc(err.message)}</div>`;
  }
}

async function triggerBooklet(btn) {
  const cid = btn.dataset.bookletCourse;
  if (!cid) return;
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = '⏳ 正在合订 PDF…';
  try {
    const res = await apiPost('/api/tools/booklet', {
      course_id: cid,
      save: hubState.localClient,
    });
    const kb = Math.max(1, Math.round((res.size_bytes || 0) / 1024));
    if (res.saved_path) {
      showToast(`已合订 ${res.lectures} 讲（共 ${res.total_pages} 页 · ${kb} KB），已保存到下载目录：${res.filename}`);
    } else if (res.pdf_url) {
      window.open(res.pdf_url, '_blank');
      showToast(`已合订 ${res.lectures} 讲（共 ${res.total_pages} 页 · ${kb} KB）`);
    }
  } catch (err) {
    showToast(`合订失败：${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

async function triggerStyledPdf(btn) {
  const lid = btn.dataset.styledLec;
  const mode = btn.dataset.styledMode;
  if (!lid || !mode) return;
  const dd = btn.closest('.export-dd');
  const toggleBtn = dd?.querySelector('[data-export-toggle]');
  const menu = dd?.querySelector('.export-menu');
  if (menu) menu.hidden = true;
  const targetBtn = toggleBtn || btn;
  const orig = targetBtn.textContent;
  targetBtn.disabled = true;
  targetBtn.textContent = mode === 'standard' ? '⏳ 导出中…' : (mode === 'ipad' ? '⏳ 生成 iPad 版…' : '⏳ 正在排版…');
  try {
    const res = await apiPost('/api/tools/styled-pdf', {
      lecture_id: lid,
      style: mode,
      save: hubState.localClient,
    });
    const kb = Math.max(1, Math.round((res.size_bytes || 0) / 1024));
    const pageInfo = (res.pages_orig && res.pages_styled && res.pages_orig !== res.pages_styled)
      ? `${res.pages_orig} 页 → ${res.pages_styled} 页`
      : `${res.pages_styled || '?'} 页`;
    if (res.saved_path) {
      showToast(`${res.fallback_note || ""}已导出 ${res.filename}（${pageInfo} · ${kb} KB）到下载目录`);
    } else if (res.pdf_url) {
      window.open(res.pdf_url, '_blank');
      showToast(`已导出 ${res.filename}（${pageInfo} · ${kb} KB）`);
    }
  } catch (err) {
    showToast(`导出失败：${err.message}`);
  } finally {
    targetBtn.disabled = false;
    targetBtn.textContent = orig;
  }
}

async function triggerDistillAlerts(btn) {
  const lid = btn.dataset.distillLec;
  if (!lid) return;
  const card = btn.closest('.lec-card');
  const slot = card?.querySelector('.lec-alerts-slot');
  const hasDistilled = hubState.distilledIds.has(lid) || Array.isArray(hubState.alertsMap[lid]);
  if (hasDistilled) {
    const nextOpen = !hubState.alertsOpen.has(lid);
    if (nextOpen) hubState.alertsOpen.add(lid);
    else hubState.alertsOpen.delete(lid);
    if (slot) {
      slot.hidden = !nextOpen;
      if (nextOpen && !slot.innerHTML.trim()) {
        slot.innerHTML = renderAlertsHtml(lid, hubState.alertsMap[lid])
          || '<div class="lec-alerts-empty">✓ 已扫描本讲语音，未发现明确的作业、考试或调课通知。</div>';
      }
    }
    btn.classList.add('amber');
    btn.textContent = nextOpen ? '📌 查看提醒 ▴' : '📌 查看提醒 ▾';
    return;
  }
  btn.disabled = true;
  btn.textContent = '⏳ 提炼中…';
  if (slot) {
    slot.hidden = false;
    slot.innerHTML = '<div class="lec-alerts-empty">⏳ 正在扫描本讲语音并纠错提炼作业/考试提醒…</div>';
  }
  try {
    const res = await apiPost('/api/tools/alerts/distill', { lecture_id: lid, force: true });
    const alerts = res.alerts || [];
    hubState.alertsMap[lid] = alerts;
    hubState.distilledIds.add(lid);
    hubState.alertsOpen.add(lid);
    if (slot) {
      slot.hidden = false;
      slot.innerHTML = alerts.length
        ? renderAlertsHtml(lid, alerts)
        : '<div class="lec-alerts-empty">✓ 已扫描本讲语音，未发现明确的作业、考试或调课通知。</div>';
    }
    btn.classList.add('amber');
    btn.textContent = '📌 查看提醒 ▴';
    showToast(alerts.length ? `已提炼 ${alerts.length} 条干净课堂提醒` : '本讲未检测到明确作业/考试/事务提醒');
  } catch (err) {
    if (slot) {
      slot.hidden = false;
      slot.innerHTML = `<div class="lec-alerts-empty err">提炼失败：${esc(err.message)}</div>`;
    }
    btn.textContent = '📌 提炼提醒';
    showToast(`提炼失败：${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

async function openReviewModal(lid, lecTitle) {
  let mask = document.getElementById('hubReviewModalMask');
  if (!mask) {
    mask = document.createElement('div');
    mask.id = 'hubReviewModalMask';
    mask.className = 'rev-modal-mask';
    mask.addEventListener('click', (e) => {
      if (e.target === mask) { mask.hidden = true; mask.innerHTML = ''; }
    });
    document.body.appendChild(mask);
  }
  const close = () => { mask.hidden = true; mask.innerHTML = ''; };
  mask.hidden = false;
  mask.innerHTML = `<div class="rev-modal">
    <div class="rev-modal-head"><strong>⚠ 内容校验待确认疑点 · ${esc(lecTitle)}</strong><button type="button" class="btn-sm" id="hubRevClose">✕</button></div>
    <div class="rev-modal-body"><div class="ro-loading">正在读取标红疑点与 TeX 源码…</div></div>
  </div>`;
  mask.querySelector('#hubRevClose')?.addEventListener('click', close);

  try {
    const data = await apiGet(`/api/tools/review-items?lecture_id=${encodeURIComponent(lid)}`);
    const items = data.items || [];
    const rowsHtml = items.length ? items.map(it => `
      <div class="rev-item">
        <div class="rev-item-head">
          <span class="rev-q">?${esc(it.index)}</span>
          <strong>${esc(it.category_label || '待确认疑点')}</strong>
          <span class="rev-meta">${it.tex_line ? `第 ${it.tex_line} 行` : ''}${it.section ? ` · ${esc(it.section)}` : ''}</span>
        </div>
        ${it.reason ? `<div class="rev-txt"><strong>疑点说明：</strong>${esc(it.reason)}</div>` : ''}
        ${it.check ? `<div class="rev-txt"><strong>复核线索：</strong>${esc(it.check)}</div>` : ''}
        ${it.editable ? `
          <div style="margin-top:6px">
            ${it.context_before ? `<div class="rev-ctx">L${it.tex_line - 1}: ${esc(it.context_before)}</div>` : ''}
            <input type="text" class="rev-inp" data-edit-line="${it.tex_line}" data-orig-val="${esc(it.source_line)}" value="${esc(it.source_line)}" />
            ${it.context_after ? `<div class="rev-ctx">L${it.tex_line + 1}: ${esc(it.context_after)}</div>` : ''}
          </div>
        ` : (it.quote ? `<div class="rev-ctx">原文：${esc(it.quote)}</div>` : '')}
      </div>
    `).join('') : '<div class="ro-empty">当前没有待确认的标红条目，可直接消除红标重编干净版 PDF。</div>';

    mask.innerHTML = `<div class="rev-modal">
      <div class="rev-modal-head"><strong>⚠ 内容校验待确认疑点 · ${esc(lecTitle)}</strong><button type="button" class="btn-sm" id="hubRevClose">✕</button></div>
      <div class="rev-modal-body">
        <p class="sub" style="margin:0 0 10px">以下疑点已在当前 PDF 中用红色下划线与红色问号标出；正式 <code>notes.tex</code> 保持干净未改动。可直接修订对应源码行并重编，或确认无误后一键消除红标。</p>
        ${rowsHtml}
        <div id="hubRevErr" class="rev-err"></div>
      </div>
      <div class="rev-modal-foot">
        <button type="button" class="btn-sm" id="hubRevCancel">关闭</button>
        <button type="button" class="btn-sm" id="hubRevCleanOnly">✓ 确认无误，消除红标并重编干净版</button>
        <button type="button" class="primary" id="hubRevSaveCompile">💾 保存修改并重编干净版 PDF</button>
      </div>
    </div>`;
    mask.querySelector('#hubRevClose')?.addEventListener('click', close);
    mask.querySelector('#hubRevCancel')?.addEventListener('click', close);

    const runClean = async (withEdits, btnEl) => {
      const errEl = mask.querySelector('#hubRevErr');
      if (errEl) errEl.textContent = '';
      const edits = [];
      if (withEdits) {
        mask.querySelectorAll('.rev-inp[data-edit-line]').forEach(inp => {
          const ln = Number(inp.dataset.editLine);
          if (ln > 0 && inp.value !== inp.dataset.origVal) {
            edits.push({ line: ln, text: inp.value });
          }
        });
      }
      const allBtns = mask.querySelectorAll('.rev-modal-foot button');
      const orig = btnEl.textContent;
      allBtns.forEach(b => { b.disabled = true; });
      btnEl.textContent = '⏳ 正在编译干净版 PDF…';
      try {
        const res = await apiPost('/api/tools/recompile-clean', { lecture_id: lid, edits });
        close();
        showToast(`已重编干净版 PDF（${res.pdf_kb || 0} KB）${res.edited_lines ? `，已保存 ${res.edited_lines} 处修订` : ''}，红标已消除`);
        await loadCoursesHub();
      } catch (err) {
        if (errEl) errEl.textContent = `重编失败：${err.message}`;
        allBtns.forEach(b => { b.disabled = false; });
        btnEl.textContent = orig;
      }
    };
    mask.querySelector('#hubRevCleanOnly')?.addEventListener('click', (ev) => runClean(false, ev.currentTarget));
    mask.querySelector('#hubRevSaveCompile')?.addEventListener('click', (ev) => runClean(true, ev.currentTarget));
  } catch (err) {
    const body = mask.querySelector('.rev-modal-body');
    if (body) body.innerHTML = `<div class="ro-err">读取待确认疑点失败：${esc(err.message)}</div>`;
  }
}

export function bindCoursesHub() {
  // 首屏课程数据可能早于桌面接口就绪。
  window.addEventListener('pywebviewready', () => {
    if (hubState.localClient) renderCoursesSource();
  }, { once: true });
  const box = $('courseList');
  if (!box) return;
  box.addEventListener('click', (e) => {
    const rev = e.target.closest('[data-review-lec]');
    if (rev) {
      e.preventDefault();
      openReviewModal(rev.dataset.reviewLec, rev.dataset.reviewTitle || rev.dataset.reviewLec);
      return;
    }
    const toggle = e.target.closest('[data-export-toggle]');
    if (toggle) {
      e.preventDefault();
      e.stopPropagation();
      const dd = toggle.closest('.export-dd');
      const menu = dd?.querySelector('.export-menu');
      const wasOpen = menu && !menu.hidden;
      document.querySelectorAll('.export-menu').forEach(m => { m.hidden = true; });
      if (menu) menu.hidden = wasOpen;
      return;
    }
    const bk = e.target.closest('[data-booklet-course]');
    if (bk) {
      e.preventDefault();
      triggerBooklet(bk);
      return;
    }
    const st = e.target.closest('[data-styled-lec]');
    if (st) {
      e.preventDefault();
      triggerStyledPdf(st);
      return;
    }
    const dl = e.target.closest('[data-distill-lec]');
    if (dl) {
      e.preventDefault();
      triggerDistillAlerts(dl);
    }
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.export-dd')) {
      document.querySelectorAll('.export-menu').forEach(m => { m.hidden = true; });
    }
  });
}

export function bindGlobalSearch() {
  const inp = $('globalSearchInput');
  const btn = $('globalSearchBtn');
  const pop = $('globalSearchPop');
  if (!inp || !pop) return;

  const run = async () => {
    const q = inp.value.trim();
    if (!q) { pop.hidden = true; return; }
    pop.hidden = false;
    pop.innerHTML = '<div class="ro-loading">搜索中…</div>';
    try {
      const data = await apiGet(`/api/search?q=${encodeURIComponent(q)}`);
      const rows = [];
      for (const c of (data.courses || []).slice(0, 5)) {
        rows.push(`<a class="gsearch-item" href="#/courses"><strong>📚 ${esc(c.name)}</strong><span>课程 · ${(c.lectures || []).length} 讲</span></a>`);
      }
      for (const j of (data.jobs || []).slice(0, 6)) {
        rows.push(`<a class="gsearch-item" href="#/workspace"><strong>🎬 ${esc(j.title)}</strong><span>视频加工任务</span></a>`);
      }
      pop.innerHTML = rows.length ? rows.join('') : `<div class="ro-empty" style="padding:10px">未找到“${esc(q)}”相关讲义</div>`;
    } catch (err) {
      pop.innerHTML = `<div class="ro-err" style="padding:10px">${esc(err.message)}</div>`;
    }
  };

  inp.addEventListener('input', () => {
    clearTimeout(hubState.globalSearchTimer);
    hubState.globalSearchTimer = setTimeout(run, 250);
  });
  btn?.addEventListener('click', run);
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.gsearch-wrap')) pop.hidden = true;
  });
}
