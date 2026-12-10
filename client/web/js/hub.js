import { apiGet, apiPost, esc, showToast } from './api.js';

const $ = (id) => document.getElementById(id);

const hubState = {
  vaultLectures: [],
  localClient: false,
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
        const readUrl = `/reader.html?vault=${encodeURIComponent(l.id)}&tab=${l.has_pdf ? 'pdf' : 'notes'}` + (l.has_audio_pdf && !l.has_full_pdf ? '&variant=audio' : '');
        const pdfUrl = `/api/vault/lectures/${encodeURIComponent(l.id)}/pdf` + (l.has_audio_pdf && !l.has_full_pdf ? '?variant=audio' : '');
        const csHash = `#/cheatsheet?course=${encodeURIComponent(g.id)}&lecture=${encodeURIComponent(l.id)}`;
        const badges = [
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
                ${l.has_pdf ? `<button type="button" data-styled-lec="${esc(l.id)}" data-styled-mode="standard">📄 标准阅读版 PDF</button>` : ''}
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
  const dd = btn.closest('.export-dd');
  const toggleBtn = dd?.querySelector('[data-export-toggle]');
  const menu = dd?.querySelector('.export-menu');
  if (menu) menu.hidden = true;
  const targetBtn = toggleBtn || btn;
  const orig = targetBtn.textContent;
  targetBtn.disabled = true;
  targetBtn.textContent = mode === 'standard' ? '⏳ 导出中…' : (mode === 'ipad' ? '⏳ 生成 iPad 版…' : '⏳ 生成省纸版…');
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
      showToast(`已导出 ${res.filename}（${pageInfo} · ${kb} KB）到下载目录`);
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

export function bindCoursesHub() {
  const box = $('courseList');
  if (!box) return;
  box.addEventListener('click', (e) => {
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
