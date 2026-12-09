import { apiGet, esc, showToast } from './api.js';

const $ = (id) => document.getElementById(id);

const hubState = {
  vaultLectures: [],
  localClient: false,
  globalSearchTimer: null,
};

export async function loadCoursesHub() {
  const box = $('courseList');
  if (!box) return;
  box.innerHTML = '<div class="ro-loading">正在加载本地讲义与课程…</div>';
  try {
    const [vdata, lib] = await Promise.all([
      apiGet('/api/vault/lectures'),
      apiGet('/api/library').catch(() => ({ items: [] })),
    ]);
    hubState.vaultLectures = vdata.lectures || [];
    hubState.localClient = Boolean(vdata.local_client);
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
        const mdUrl = `/api/tools/export/markdown?lecture=${encodeURIComponent(l.id)}`;
        const ankiUrl = `/api/tools/export/anki?lecture=${encodeURIComponent(l.id)}`;
        const csHash = `#/cheatsheet?course=${encodeURIComponent(g.id)}&lecture=${encodeURIComponent(l.id)}`;
        const badges = [
          l.has_video ? `<span class="badge ok">视频</span>` : '',
          l.has_pdf ? `<span class="badge ok">PDF ${l.pdf_kb}KB</span>` : '',
          l.n_boards ? `<span class="badge">${l.n_boards} 板</span>` : '',
          l.has_audio_pdf && !l.has_full_pdf ? '<span class="badge">仅语音</span>' : '',
        ].filter(Boolean).join(' ');
        return `<article class="lec-card">
          <div class="lec-card-top">
            <strong class="lec-title">${esc(l.title)}</strong>
            <div class="lec-badges">${badges}</div>
          </div>
          <div class="lec-actions">
            ${l.has_pdf ? `<a class="btn-link primary" href="${esc(pdfUrl)}" target="_blank">📄 打开 PDF</a>` : '<span class="sub">尚未编译 PDF</span>'}
            <button type="button" class="btn-sm" data-export-url="${esc(mdUrl)}" data-export-kind="Obsidian/Notion" title="导出 Obsidian / Notion 兼容 Markdown + 图片包">📦 Obsidian/Notion</button>
            <button type="button" class="btn-sm" data-export-url="${esc(ankiUrl)}" data-export-kind="Anki" title="导出原生 Anki .apkg 闪卡（含公式与易错反例）">🃏 Anki</button>
            <a class="btn-link" href="${esc(csHash)}">📑 速查卡</a>
          </div>
        </article>`;
      }).join('');

      const courseMdUrl = `/api/tools/export/markdown?course=${encodeURIComponent(g.id)}`;
      const courseAnkiUrl = `/api/tools/export/anki?course=${encodeURIComponent(g.id)}`;
      parts.push(`<section class="card course-group-card">
        <div class="course-group-head">
          <div>
            <h3>${esc(g.name)}</h3>
            <p class="sub">${g.lectures.length} 讲 · ${vidCount} 份视频 · ${pdfCount} 份成稿 PDF</p>
          </div>
          <div class="course-group-actions">
            <a class="btn-link primary" href="#/cheatsheet?course=${encodeURIComponent(g.id)}">📑 一页 A4 速查卡</a>
            <a class="btn-link" href="#/exam-map?course=${encodeURIComponent(g.id)}">🔥 真题反查</a>
            <button type="button" data-export-url="${esc(courseMdUrl)}" data-export-kind="整课 Markdown">📦 整课 Markdown</button>
            <button type="button" data-export-url="${esc(courseAnkiUrl)}" data-export-kind="整课 Anki">🃏 整课 Anki</button>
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

async function triggerExport(btn) {
  const baseUrl = btn.dataset.exportUrl;
  const kind = btn.dataset.exportKind || '文件';
  if (!baseUrl) return;
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = '⏳ 导出中…';
  try {
    const url = hubState.localClient ? `${baseUrl}&save=1` : baseUrl;
    const resp = await fetch(url);
    const ct = (resp.headers.get('content-type') || '').toLowerCase();
    if (!resp.ok) {
      let msg = `导出失败 (${resp.status})`;
      try { const j = await resp.json(); if (j.error) msg = j.error; } catch (_) {}
      throw new Error(msg);
    }
    if (ct.includes('application/json')) {
      const data = await resp.json();
      const kb = Math.max(1, Math.round((data.size_bytes || 0) / 1024));
      const extra = data.card_count ? `（${data.card_count} 张卡 · ${kb} KB）` : `（${kb} KB）`;
      showToast(`已导出到下载目录：${data.filename}${extra}`);
    } else {
      const blob = await resp.blob();
      const disp = resp.headers.get('content-disposition') || '';
      const m = disp.match(/filename\*=UTF-8''([^;]+)/i);
      const fname = m ? decodeURIComponent(m[1]) : `${kind}.bin`;
      const a = document.createElement('a');
      const objUrl = URL.createObjectURL(blob);
      a.href = objUrl;
      a.download = fname;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objUrl), 5000);
      showToast(`已开始下载：${fname}`);
    }
  } catch (err) {
    showToast(`导出失败：${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

export function bindCoursesHub() {
  const box = $('courseList');
  if (!box) return;
  box.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-export-url]');
    if (btn) {
      e.preventDefault();
      triggerExport(btn);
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
