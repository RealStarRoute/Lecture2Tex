import { apiGet, apiPost, esc, showToast } from './api.js';

const $ = (id) => document.getElementById(id);

const hubState = {
  vaultLectures: [],
  localClient: false,
  alertsMap: {},
  globalSearchTimer: null,
};

function renderAlertsHtml(alerts) {
  if (!alerts || !alerts.length) return '';
  const row = (a) => `
    <div class="alert-line alert-${esc(a.kind)}">
      <span class="alert-tag">${esc(a.icon)} ${esc(a.label)}</span>
      <span class="alert-ts">${esc(a.time_str)}</span>
      <span class="alert-txt">${esc(a.text)}</span>
    </div>`;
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
    const srcEl = $('coursesSource');
    if (srcEl) {
      srcEl.textContent = `本地讲义 ${hubState.vaultLectures.length} 讲 · 目录 ${vdata.vault_dir || 'data/'}`;
    }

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
        const pdfUrl = `/api/vault/lectures/${encodeURIComponent(l.id)}/pdf` + (l.has_audio_pdf && !l.has_full_pdf ? '?variant=audio' : '');
        const csHash = `#/cheatsheet?course=${encodeURIComponent(g.id)}&lecture=${encodeURIComponent(l.id)}`;
        const badges = [
          l.has_video ? `<span class="badge ok">视频</span>` : '',
          l.has_pdf ? `<span class="badge ok">PDF ${l.pdf_kb}KB</span>` : '',
          l.n_boards ? `<span class="badge">${l.n_boards} 板</span>` : '',
          l.has_audio_pdf && !l.has_full_pdf ? '<span class="badge">仅语音</span>' : '',
        ].filter(Boolean).join(' ');
        const alertsHtml = renderAlertsHtml(hubState.alertsMap[l.id]);
        return `<article class="lec-card">
          <div class="lec-card-top">
            <strong class="lec-title">${esc(l.title)}</strong>
            <div class="lec-badges">${badges}</div>
          </div>
          <div class="lec-actions">
            ${l.has_pdf ? `<a class="btn-link primary" href="${esc(pdfUrl)}" target="_blank">📄 打开 PDF</a>` : '<span class="sub">尚未编译 PDF</span>'}
            <button type="button" class="btn-sm" data-styled-lec="${esc(l.id)}" data-styled-mode="ipad" title="右侧留 33% 空白与手写辅助线，适合 GoodNotes/Notability 批注">✏️ iPad 留白版</button>
            <button type="button" class="btn-sm" data-styled-lec="${esc(l.id)}" data-styled-mode="print" title="紧凑窄边距省纸排版，打印费直降约 35%">🖨 打印省纸版</button>
            <a class="btn-link" href="${esc(csHash)}">📑 速查卡</a>
          </div>
          ${alertsHtml}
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
            <a class="btn-link" href="#/cheatsheet?course=${encodeURIComponent(g.id)}">📑 一页 A4 速查卡</a>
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
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = mode === 'ipad' ? '⏳ 重排 iPad 版…' : '⏳ 重排省纸版…';
  try {
    const res = await apiPost('/api/tools/styled-pdf', {
      lecture_id: lid,
      style: mode,
      save: hubState.localClient,
    });
    const kb = Math.max(1, Math.round((res.size_bytes || 0) / 1024));
    const pageInfo = (res.pages_orig && res.pages_styled)
      ? `${res.pages_orig} 页 → ${res.pages_styled} 页`
      : `${res.pages_styled || '?'} 页`;
    if (res.saved_path) {
      showToast(`已生成 ${res.filename}（${pageInfo} · ${kb} KB），已保存到下载目录`);
    } else if (res.pdf_url) {
      window.open(res.pdf_url, '_blank');
      showToast(`已生成 ${res.filename}（${pageInfo} · ${kb} KB）`);
    }
  } catch (err) {
    showToast(`重排失败：${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

export function bindCoursesHub() {
  const box = $('courseList');
  if (!box) return;
  box.addEventListener('click', (e) => {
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
