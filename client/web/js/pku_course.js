import { apiGet, apiPost, esc } from './api.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const PKU_COURSE_ID = params.get('course_id') || '';

const state = {
  view: null,
  alertsMap: {},
  pollTimer: null,
  capturingIds: new Set(),
};

function toast(msg) {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('show'), 3400);
}

function openSubView(title, url) {
  $('mainView').hidden = true;
  $('subViewWrap').hidden = false;
  $('subViewTitle').textContent = title;
  $('subViewFrame').src = url;
}

function closeSubView() {
  $('subViewWrap').hidden = true;
  $('subViewFrame').src = 'about:blank';
  $('mainView').hidden = false;
  loadCourseView();
}

function renderAlertsHtml(lectureId, alerts) {
  if (!alerts || !alerts.length) return '';
  const row = (a) => {
    const jumpUrl = `/reader.html?vault=${encodeURIComponent(lectureId)}&tab=notes&t=${Math.floor(a.time_sec || 0)}`;
    return `<div class="alert-line alert-${esc(a.kind)}">
      <span class="alert-tag">${esc(a.icon)} ${esc(a.label)}</span>
      <a class="alert-ts" href="#" data-open-reader="${esc(jumpUrl)}" data-reader-title="联动阅读">${esc(a.time_str)}</a>
      <span class="alert-txt">${esc(a.text)}</span>
    </div>`;
  };
  const top = alerts.slice(0, 2).map(row).join('');
  const rest = alerts.slice(2);
  if (!rest.length) return `<div class="lec-alerts">${top}</div>`;
  return `<div class="lec-alerts">${top}
    <details class="alert-more"><summary>展开其余 ${rest.length} 条课堂提醒</summary>${rest.map(row).join('')}</details>
  </div>`;
}

function renderGeneratedCard(title, subtitle, lec, localCourseId, extraPlayUrl = '') {
  const readUrl = `/reader.html?vault=${encodeURIComponent(lec.id)}&tab=${lec.has_pdf ? 'pdf' : 'notes'}` +
    (lec.has_audio_pdf && !lec.has_full_pdf ? '&variant=audio' : '');
  const csUrl = `/index.html#/cheatsheet?course=${encodeURIComponent(localCourseId)}&lecture=${encodeURIComponent(lec.id)}`;
  const badges = [
    lec.has_pdf ? `<span class="badge ok">PDF ${lec.pdf_kb}KB</span>` : '',
    lec.n_boards ? `<span class="badge">${lec.n_boards} 板</span>` : '',
    lec.has_video ? `<span class="badge ok">视频已缓存</span>` : '',
  ].filter(Boolean).join(' ');
  const alertsHtml = renderAlertsHtml(lec.id, state.alertsMap[lec.id]);
  return `<article class="lec-card" data-lec-card="${esc(lec.id)}">
    <div class="lec-card-top">
      <div>
        <strong class="lec-title">${esc(title)}</strong>
        ${subtitle ? `<div class="sub" style="margin-top:2px">${esc(subtitle)}</div>` : ''}
      </div>
      <div class="lec-badges">${badges}</div>
    </div>
    <div class="lec-actions">
      <button type="button" class="primary btn-sm" data-open-reader="${esc(readUrl)}" data-reader-title="${esc(title)}">📖 联动阅读</button>
      <div class="export-dd">
        <button type="button" class="btn-sm" data-export-toggle="1">⬇ 导出 PDF ▾</button>
        <div class="export-menu" hidden>
          ${lec.has_pdf ? `<button type="button" data-styled-lec="${esc(lec.id)}" data-styled-mode="standard">📄 标准阅读版 PDF</button>` : ''}
          <button type="button" data-styled-lec="${esc(lec.id)}" data-styled-mode="ipad">✏️ iPad 留白批注版</button>
          <button type="button" data-styled-lec="${esc(lec.id)}" data-styled-mode="print">🖨 打印省纸紧凑版</button>
        </div>
      </div>
      <button type="button" class="btn-sm" data-distill-lec="${esc(lec.id)}">📌 提炼提醒</button>
      <button type="button" class="btn-sm" data-open-sub="${esc(csUrl)}" data-sub-title="考前速查卡 · ${esc(title)}">📑 速查卡</button>
      ${extraPlayUrl ? `<button type="button" class="btn-sm" data-play-orig="${esc(extraPlayUrl)}" title="在教学网播放原视频">▶ 原视频</button>` : ''}
    </div>
    <div class="lec-alerts-slot">${alertsHtml}</div>
  </article>`;
}

function renderVideoCard(v, localCourseId) {
  const lec = v.local_lecture;
  const sub = [v.date, v.teacher].filter(Boolean).join(' · ');
  if (lec && lec.has_pdf) {
    return renderGeneratedCard(v.title || lec.title, sub, lec, localCourseId, v.play_url);
  }

  const dl = v.download;
  const job = v.job;
  const capturing = state.capturingIds.has(v.video_id);
  let progHtml = '';
  let busy = false;

  if (capturing) {
    busy = true;
    progHtml = `<div class="lec-prog"><div class="progbar"><i style="width:12%"></i></div><div class="sub"><span>正在解析教学网视频流地址…</span><span>解析中</span></div></div>`;
  } else if (dl && dl.status === 'downloading') {
    busy = true;
    const pct = Math.max(4, Math.round((dl.progress || 0) * 100));
    progHtml = `<div class="lec-prog"><div class="progbar"><i style="width:${pct}%"></i></div><div class="sub"><span>${esc(dl.msg || '正在下载视频…')}</span><span>${pct}%</span></div></div>`;
  } else if (job && ['queued', 'running'].includes(job.status)) {
    busy = true;
    const pct = Math.max(5, Math.round((job.progress || 0) * 100));
    const st = job.pipeline_step || job.stage_label || '生成讲义中…';
    progHtml = `<div class="lec-prog"><div class="progbar"><i style="width:${pct}%"></i></div><div class="sub"><span>${esc(st)}</span><span>${pct}%</span></div></div>`;
  } else if (dl && dl.status === 'enqueued' && (!job || !['done', 'succeeded', 'error', 'failed'].includes(job.status))) {
    busy = true;
    progHtml = `<div class="lec-prog"><div class="progbar"><i style="width:15%"></i></div><div class="sub"><span>${esc(dl.msg || '已入队等待生成讲义…')}</span><span>排队中</span></div></div>`;
  } else if ((dl && dl.status === 'error') || (job && ['error', 'failed'].includes(job.status))) {
    const errMsg = (dl && dl.error) || (job && job.error) || '生成中断';
    progHtml = `<div class="lec-alerts-empty err">⚠ ${esc(errMsg.slice(0, 120))}</div>`;
  }

  return `<article class="lec-card">
    <div class="lec-card-top">
      <div>
        <strong class="lec-title">${esc(v.title)}</strong>
        ${sub ? `<div class="sub" style="margin-top:2px">${esc(sub)}</div>` : ''}
      </div>
      <div class="lec-badges"><span class="badge">${busy ? '处理中' : '未生成讲义'}</span></div>
    </div>
    <div class="lec-actions">
      <button type="button" class="primary btn-sm" ${busy ? 'disabled' : ''}
        data-gen-vid="${esc(v.video_id)}"
        data-gen-title="${esc(v.title)}"
        data-gen-date="${esc(v.date)}"
        data-gen-teacher="${esc(v.teacher)}"
        data-gen-play="${esc(v.play_url)}">
        ${busy ? '⏳ 处理中…' : '🎬 一键生成讲义 PDF'}
      </button>
      ${v.play_url ? `<button type="button" class="btn-sm" data-play-orig="${esc(v.play_url)}">▶ 观看原视频</button>` : ''}
    </div>
    ${progHtml}
  </article>`;
}

function renderMetaDrawer(view) {
  const drawer = $('pkuMetaDrawer');
  if (!drawer) return;
  const anns = view.announcements || [];
  const asgns = view.assignments || [];
  const mats = view.materials || [];
  drawer.innerHTML = `<div class="pku-meta-grid">
    <div class="pku-meta-box">
      <h4>📢 课程通知（${anns.length}）</h4>
      ${anns.length ? `<ul>${anns.slice(0, 15).map(a => `<li><strong>${esc(a.title || '')}</strong> ${esc(a.date || '')}${a.summary ? `<div class="sub">${esc(a.summary)}</div>` : ''}</li>`).join('')}</ul>` : '<div class="sub">暂未同步到通知</div>'}
    </div>
    <div class="pku-meta-box">
      <h4>📝 课程作业（${asgns.length}）</h4>
      ${asgns.length ? `<ul>${asgns.slice(0, 15).map(a => `<li>${a.url ? `<a href="${esc(a.url)}" target="_top">${esc(a.title || '作业')}</a>` : esc(a.title || '作业')} ${a.due ? `<span class="badge">${esc(a.due)}</span>` : ''}</li>`).join('')}</ul>` : '<div class="sub">暂未同步到作业</div>'}
    </div>
    <div class="pku-meta-box">
      <h4>📂 课程教参 / 课件（${mats.length}）</h4>
      ${mats.length ? `<ul>${mats.slice(0, 20).map(m => `<li>${m.url ? `<a href="${esc(m.url)}" target="_top">${esc(m.name || m.title || '课件')}</a>` : esc(m.name || m.title || '')}</li>`).join('')}</ul>` : '<div class="sub">暂未同步到课件目录</div>'}
    </div>
  </div>`;
}

async function loadCourseView() {
  if (!PKU_COURSE_ID) {
    $('pkuVideoGrid').innerHTML = '<div class="ro-empty">缺少 course_id 参数</div>';
    return;
  }
  try {
    const [view, alertsRes] = await Promise.all([
      apiGet(`/api/pku/course/${encodeURIComponent(PKU_COURSE_ID)}`),
      apiGet('/api/tools/alerts').catch(() => ({ alerts: {} })),
    ]);
    state.view = view;
    state.alertsMap = alertsRes.alerts || {};

    $('pkuCourseTitle').textContent = view.clean_name || view.raw_name || PKU_COURSE_ID;
    const st = view.stats || {};
    $('pkuCourseStats').textContent =
      `课堂实录 ${st.video_count || 0} 讲 · 已生成讲义 ${st.generated_count || 0} 份 · ` +
      `同步通知 ${st.announcement_count || 0} / 作业 ${st.assignment_count || 0} / 课件 ${st.material_count || 0}`;
    $('btnBooklet').hidden = !(st.generated_count > 0);
    renderMetaDrawer(view);

    const localCid = view.local_course_id || view.local_course;
    const videos = view.videos || [];
    $('pkuVideoGrid').innerHTML = videos.length
      ? videos.map(v => renderVideoCard(v, localCid)).join('')
      : '<div class="ro-empty">正在等待教学网实录列表同步…（可点右上角「原始表格」查看）</div>';

    const extras = view.extra_local_lectures || [];
    $('extraLocalCard').hidden = extras.length === 0;
    if (extras.length) {
      $('extraLocalGrid').innerHTML = extras.map(l => renderGeneratedCard(l.title, '', l, localCid)).join('');
    }

    // 有下载或流水线任务在跑时自动 2.5s 轮询刷新进度，生成完立即切到「联动阅读」
    const hasActive = state.capturingIds.size > 0 || videos.some(v =>
      (v.download && ['downloading', 'enqueued'].includes(v.download.status)) ||
      (v.job && ['queued', 'running'].includes(v.job.status))
    );
    clearTimeout(state.pollTimer);
    if (hasActive) {
      state.pollTimer = setTimeout(loadCourseView, 2500);
    }
  } catch (err) {
    $('pkuVideoGrid').innerHTML = `<div class="ro-err">加载失败：${esc(err.message)}</div>`;
  }
}

// 接收父页 pku_bridge.js 发来的流解析状态/同步完成通知
window.addEventListener('message', (e) => {
  const d = e.data || {};
  if (d.type === 'l2t:course_synced') {
    loadCourseView();
  } else if (d.type === 'l2t:capture_started') {
    state.capturingIds.delete(d.video_id);
    toast(d.msg || '已获取视频流，开始后台下载并生成讲义 PDF');
    loadCourseView();
  } else if (d.type === 'l2t:capture_failed') {
    state.capturingIds.delete(d.video_id);
    toast('解析视频流失败：' + (d.error || '请尝试先点一次「观看原视频」'));
    loadCourseView();
  }
});

function bind() {
  $('btnSubBack')?.addEventListener('click', closeSubView);
  $('btnMetaToggle')?.addEventListener('click', () => {
    const d = $('pkuMetaDrawer');
    if (d) d.hidden = !d.hidden;
  });
  $('btnOrigTable')?.addEventListener('click', () => {
    window.parent.postMessage({ type: 'l2t:toggle_orig_table' }, '*');
  });
  $('btnBooklet')?.addEventListener('click', async () => {
    const v = state.view;
    if (!v) return;
    const btn = $('btnBooklet');
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = '⏳ 正在合订 PDF…';
    try {
      const res = await apiPost('/api/tools/booklet', {
        course_id: v.local_course_id || v.local_course,
        save: Boolean(v.local_client),
      });
      const kb = Math.max(1, Math.round((res.size_bytes || 0) / 1024));
      toast(res.saved_path
        ? `已合订 ${res.lectures} 讲（${res.total_pages} 页 · ${kb} KB）到下载目录`
        : `已合订 ${res.lectures} 讲（${res.total_pages} 页 · ${kb} KB）`);
      if (!res.saved_path && res.pdf_url) window.open(res.pdf_url, '_blank');
    } catch (err) {
      toast('合订失败：' + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = orig;
    }
  });
  $('btnCheatsheet')?.addEventListener('click', () => {
    const cid = state.view?.local_course_id || state.view?.local_course || '';
    openSubView('一页 A4 考前速查卡', `/index.html#/cheatsheet?course=${encodeURIComponent(cid)}`);
  });
  $('btnExamMap')?.addEventListener('click', () => {
    const cid = state.view?.local_course_id || state.view?.local_course || '';
    openSubView('历年真题反查 & 考点热力图', `/index.html#/exam-map?course=${encodeURIComponent(cid)}`);
  });

  document.addEventListener('click', async (e) => {
    const toggle = e.target.closest('[data-export-toggle]');
    if (toggle) {
      e.preventDefault();
      e.stopPropagation();
      const menu = toggle.closest('.export-dd')?.querySelector('.export-menu');
      const wasOpen = menu && !menu.hidden;
      document.querySelectorAll('.export-menu').forEach(m => { m.hidden = true; });
      if (menu) menu.hidden = wasOpen;
      return;
    }
    if (!e.target.closest('.export-dd')) {
      document.querySelectorAll('.export-menu').forEach(m => { m.hidden = true; });
    }

    const rBtn = e.target.closest('[data-open-reader]');
    if (rBtn) {
      e.preventDefault();
      openSubView(rBtn.dataset.readerTitle || '联动阅读', rBtn.dataset.openReader);
      return;
    }

    const sBtn = e.target.closest('[data-open-sub]');
    if (sBtn) {
      e.preventDefault();
      openSubView(sBtn.dataset.subTitle || '记学工具', sBtn.dataset.openSub);
      return;
    }

    const playBtn = e.target.closest('[data-play-orig]');
    if (playBtn) {
      e.preventDefault();
      window.parent.postMessage({ type: 'l2t:open_url', url: playBtn.dataset.playOrig }, '*');
      return;
    }

    const genBtn = e.target.closest('[data-gen-vid]');
    if (genBtn) {
      e.preventDefault();
      const vid = genBtn.dataset.genVid;
      state.capturingIds.add(vid);
      loadCourseView();
      window.parent.postMessage({
        type: 'l2t:capture_and_generate',
        pku_course_id: PKU_COURSE_ID,
        video_id: vid,
        title: genBtn.dataset.genTitle || '',
        date: genBtn.dataset.genDate || '',
        teacher: genBtn.dataset.genTeacher || '',
        play_url: genBtn.dataset.genPlay || '',
      }, '*');
      return;
    }

    const stBtn = e.target.closest('[data-styled-lec]');
    if (stBtn) {
      e.preventDefault();
      const dd = stBtn.closest('.export-dd');
      const menu = dd?.querySelector('.export-menu');
      if (menu) menu.hidden = true;
      const tbtn = dd?.querySelector('[data-export-toggle]') || stBtn;
      const orig = tbtn.textContent;
      tbtn.disabled = true;
      tbtn.textContent = '⏳ 导出中…';
      try {
        const res = await apiPost('/api/tools/styled-pdf', {
          lecture_id: stBtn.dataset.styledLec,
          style: stBtn.dataset.styledMode,
          save: Boolean(state.view?.local_client),
        });
        toast(res.saved_path ? `已导出 ${res.filename} 到下载目录` : `已导出 ${res.filename}`);
        if (!res.saved_path && res.pdf_url) window.open(res.pdf_url, '_blank');
      } catch (err) {
        toast('导出失败：' + err.message);
      } finally {
        tbtn.disabled = false;
        tbtn.textContent = orig;
      }
      return;
    }

    const dlBtn = e.target.closest('[data-distill-lec]');
    if (dlBtn) {
      e.preventDefault();
      const lid = dlBtn.dataset.distillLec;
      const orig = dlBtn.textContent;
      dlBtn.disabled = true;
      dlBtn.textContent = '⏳ 提炼中…';
      const slot = dlBtn.closest('.lec-card')?.querySelector('.lec-alerts-slot');
      if (slot) slot.innerHTML = '<div class="lec-alerts-empty">⏳ 正在扫描语音并纠错提炼…</div>';
      try {
        const res = await apiPost('/api/tools/alerts/distill', { lecture_id: lid, force: true });
        const alerts = res.alerts || [];
        state.alertsMap[lid] = alerts;
        if (slot) {
          slot.innerHTML = alerts.length
            ? renderAlertsHtml(lid, alerts)
            : '<div class="lec-alerts-empty">✓ 已扫描本讲语音，未发现明确作业、考试或调课通知。</div>';
        }
        toast(alerts.length ? `已提炼 ${alerts.length} 条提醒` : '本讲未检测到明确作业/考试提醒');
      } catch (err) {
        if (slot) slot.innerHTML = `<div class="lec-alerts-empty err">提炼失败：${esc(err.message)}</div>`;
      } finally {
        dlBtn.disabled = false;
        dlBtn.textContent = orig;
      }
    }
  });
}

bind();
loadCourseView();
