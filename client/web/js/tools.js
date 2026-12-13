import { apiGet, apiPost, esc, showToast } from './api.js';

const $ = (id) => document.getElementById(id);

let _vaultLectures = [];

async function ensureLectures() {
  const data = await apiGet('/api/vault/lectures');
  _vaultLectures = data.lectures || [];
  return _vaultLectures;
}

function groupCourses(lecs) {
  const map = new Map();
  for (const l of lecs) {
    const cid = l.course_id || 'vault-single';
    if (!map.has(cid)) map.set(cid, { id: cid, name: l.course || '单讲目录', lectures: [] });
    map.get(cid).lectures.push(l);
  }
  return [...map.values()];
}

/* =========================== 1. A4 考前速查卡 =========================== */
function renderCsLectures(courseId, preselectLecture = '') {
  const box = $('csLectureList');
  if (!box) return;
  const lecs = _vaultLectures.filter(l => l.course_id === courseId || l.course === courseId);
  if (!lecs.length) {
    box.innerHTML = '<span class="sub">该课程暂无讲次</span>';
    return;
  }
  box.innerHTML = lecs.map(l => {
    const checked = preselectLecture ? (l.id === preselectLecture) : true;
    return `<label class="cs-lec-chip"><input type="checkbox" value="${esc(l.id)}" ${checked ? 'checked' : ''}><span>${esc(l.title)}</span></label>`;
  }).join('');
}

export async function loadCheatsheetPage(params = new URLSearchParams()) {
  const sel = $('csCourse');
  if (!sel) return;
  try {
    const lecs = await ensureLectures();
    const courses = groupCourses(lecs);
    const wantCourse = params.get('course') || $('courseSelect')?.value || sel.value || (courses[0]?.id || '');
    const wantLec = params.get('lecture') || '';
    sel.innerHTML = courses.map(c => `<option value="${esc(c.id)}">${esc(c.name)}（${c.lectures.length} 讲）</option>`).join('');
    const selected = courses.find(c => c.id === wantCourse) || courses.find(c => c.name === wantCourse);
    if (selected) sel.value = selected.id;
    renderCsLectures(sel.value, wantLec);
  } catch (err) {
    showToast('加载课程失败：' + err.message);
  }
}

export function bindCheatsheetPage() {
  $('csCourse')?.addEventListener('change', () => renderCsLectures($('csCourse').value));
  $('csSelectAll')?.addEventListener('click', () => {
    document.querySelectorAll('#csLectureList input[type="checkbox"]').forEach(c => { c.checked = true; });
  });
  $('csSelectNone')?.addEventListener('click', () => {
    document.querySelectorAll('#csLectureList input[type="checkbox"]').forEach(c => { c.checked = false; });
  });
  $('csGenerateBtn')?.addEventListener('click', async () => {
    const cid = $('csCourse')?.value;
    if (!cid) return showToast('请先选择课程');
    const checked = [...document.querySelectorAll('#csLectureList input[type="checkbox"]:checked')].map(c => c.value);
    const layout = $('csLayout')?.value || '3-land';
    const pages = Number($('csPages')?.value || 1);
    const columns = layout.startsWith('2') ? 2 : 3;
    const landscape = layout.endsWith('land');
    const btn = $('csGenerateBtn');
    const box = $('csResult');
    btn.disabled = true;
    btn.textContent = '⏳ 正在抽取并编译 A4 PDF…';
    box.hidden = false;
    box.innerHTML = `<div class="ro-loading">正在检查已有速查卡，按 ${pages} 页排版。首次生成整课可能需要几分钟…</div>`;
    const requestId = crypto.randomUUID();
    const loading = box.querySelector('.ro-loading');
    let polling = false;
    const timer = setInterval(async () => {
      if (polling || !loading.isConnected) return;
      polling = true;
      try {
        const state = await apiGet('/api/tools/cheatsheet-progress?request_id=' + requestId);
        if (state.stage) loading.textContent = state.stage + ' · 已完成 ' + state.done + ' / ' + state.total;
      } catch (_) { /* 进度查询失败不影响生成 */ }
      finally { polling = false; }
    }, 1200);
    try {
      const res = await apiPost('/api/tools/cheatsheet', {
        request_id: requestId,
        course_id: cid,
        lecture_ids: checked.length ? checked : null,
        pages,
        columns,
        landscape,
        include_formulas: Boolean($('csFormulas')?.checked),
        include_pitfalls: Boolean($('csPitfalls')?.checked),
        compile_pdf: true,
      });
      box.innerHTML = `
        <div class="panel-heading">
          <div>
            <h3>${esc(res.course)} · A4 考前速查卡</h3>
            <span class="sub">${res.cached ? '已复用上次成品' : '新生成'} · ${res.pages} 页${res.pages < pages ? '（内容较少，已减少页数）' : ''} · 覆盖 ${res.lectures} 讲 · 抽取核心条目 ${res.items} 条 · 数学片段 ${res.formulas} 处 · 易错提示 ${res.pitfalls} 条</span>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            ${res.compiled && res.pdf_url ? `<a class="btn-link primary" href="${esc(res.pdf_url)}" target="_blank">📄 打开 / 下载 A4 PDF</a>` : ''}
            <a class="btn-link" href="${esc(res.tex_url)}" target="_blank">🧾 下载 LaTeX 源码</a>
          </div>
        </div>
        ${res.skipped?.length ? '<div>已跳过 ' + esc(res.skipped.join('、')) + '</div>' : ''}
        ${res.failed?.length ? '<div class="errbox warn">仅生成部分内容。重新生成可复用已完成讲次，重试失败项。' + esc(res.failed.join('、')) + '</div>' : ''}
        ${res.compile_error ? `<div class="errbox warn">PDF 编译提示：${esc(res.compile_error)}</div>` : ''}
        <details style="margin-top:10px"><summary style="cursor:pointer;color:var(--fg2)">预览生成的 LaTeX 源码</summary>
          <pre class="res pre" style="margin-top:8px;max-height:360px">${esc(res.tex_preview || '')}</pre>
        </details>`;
      showToast(res.failed?.length ? '已生成部分速查卡，请查看失败讲次' : res.cached ? '已复用上次生成的速查卡' : res.compiled ? 'A4 考前速查卡 PDF 已生成' : '已生成速查卡 TeX 源码');
    } catch (err) {
      box.innerHTML = `<div class="ro-err">生成失败：${esc(err.message)}</div>`;
    } finally {
      clearInterval(timer);
      btn.disabled = false;
      btn.textContent = '⚡ 生成 A4 速查卡 PDF';
    }
  });
}

/* =========================== 2. 历年真题反查 + 热力图 =========================== */
function bindExamChart(root, points, total) {
  const items = [...root.querySelectorAll('[data-point]')];
  const center = root.querySelector('.em-donut-center');
  const activate = (index) => {
    const point = points[index];
    root.classList.toggle('em-highlight', Boolean(point));
    items.forEach(el => el.classList.toggle('is-active', Boolean(point) && el.dataset.point === String(index)));
    if (center) {
      center.replaceChildren();
      const strong = document.createElement('strong');
      const label = document.createElement('span');
      strong.textContent = point ? point.name : points.length;
      strong.className = point ? 'em-center-name' : '';
      label.textContent = point ? `${point.question_count} 题 · ${(point.question_count / total * 100).toFixed(1)}%` : '个考点';
      center.append(strong, label);
    }
  };
  items.forEach(el => {
    el.addEventListener('pointerenter', () => activate(el.dataset.point));
    el.addEventListener('pointerleave', () => activate(null));
    el.addEventListener('focus', () => activate(el.dataset.point));
    el.addEventListener('blur', () => activate(null));
    if (!el.classList.contains('heat-row')) {
      const jump = () => {
        const index = el.dataset.point;
        const card = root.querySelector(`#em-point-${index}`);
        const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
        card?.scrollIntoView({behavior:reduce ? 'instant' : 'smooth',block:'center'});
        activate(index);
      };
      el.addEventListener('click', jump);
      if (el.tagName.toLowerCase() === 'path') el.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); jump(); }
      });
    }
  });
}

function renderExamMapResult(res) {
  const out = $('emOutput');
  if (!out) return;
  out.hidden = false;
  const points = res.heatmap_points || [];
  const note = res.point_grouping === 'fallback'
    ? '考点归并失败，请重新分析。'
    : (res.point_grouping === 'section' ? '当前为关键词模式，考点名取自命中的讲义章节标题。' : '');
  $('emHeatMeta').textContent = `${res.course} · ${res.cached ? '已复用模型分析' : '模型分析'} · 共 ${res.question_count} 题，归并为 ${points.length} 个考点，${res.matched_question_count} 题在讲义中找到依据。同一道题可计入多个考点，占比之和可能超过 100%。${note}`;

  const rows = points.map((p, i) => {
    const pct = Math.round((p.intensity || 0) * 100);
    const hotCls = p.intensity >= 0.7 ? 'hot-high' : (p.intensity >= 0.35 ? 'hot-mid' : 'hot-low');
    const lecs = (p.lectures || []).map(l => {
      const evi = (l.sections || []).map(s => `
        <div>
          <strong>${esc(s.section_title)}</strong> <span class="sub">· 第 ${s.questions.join('、')} 题</span>
          ${(s.evidence || []).map(e => `<div class="heat-quote"><b>第 ${e.question} 题</b> ${esc(e.reason)}<br>讲义摘录 · ${esc(e.quote)}</div>`).join('')}
        </div>`).join('');
      return `<div class="heat-lec">
        <div class="heat-lec-head">
          ${l.pdf_url ? `<a class="btn-link" href="${esc(l.pdf_url)}" target="_blank">📄 ${esc(l.lecture_title)}</a>` : `<strong>${esc(l.lecture_title)}</strong>`}
        </div>
        <details class="heat-more"><summary>查看依据</summary><div class="heat-ev">${evi}</div></details>
      </div>`;
    }).join('');
    return `<div class="heat-row" id="em-point-${i}" data-point="${i}">
      <div class="heat-label heat-point"><strong>#${i + 1} ${esc(p.name)}</strong></div>
      <div class="heat-track"><i class="${hotCls}" style="width:${pct}%"></i></div>
      <div class="heat-val">${p.question_count} 题 · ${p.share_pct}%</div>
      ${lecs ? `<details class="heat-courses"><summary>相关讲义 <span class="sub">${p.lectures.length} 讲</span></summary><div class="heat-lecs">${lecs}</div></details>` : '<div class="heat-lec"><span class="badge bad">讲义未覆盖</span> <span class="sub">已扫描讲义中未找到该考点的原文依据</span></div>'}
    </div>`;
  }).join('');
  const total = points.reduce((sum, p) => sum + Math.max(0, Number(p.question_count) || 0), 0);
  let angle = 0;
  const segments = [];
  const legend = points.map((p, i) => {
    const count = Math.max(0, Number(p.question_count) || 0);
    const color = `hsl(${points.length > 1 ? i / (points.length - 1) * 285 : 0} 65% 46%)`;
    const start = angle;
    angle += total ? count / total * 100 : 0;
    const polar = (r, a) => { const t = (a / 100 * 360 - 90) * Math.PI / 180; return [140 + r * Math.cos(t), 140 + r * Math.sin(t)]; };
    const from = polar(108, start), to = polar(108, angle === 100 && start === 0 ? 99.9999 : angle);
    const innerTo = polar(72, angle === 100 && start === 0 ? 99.9999 : angle), innerFrom = polar(72, start);
    const large = angle - start > 50 ? 1 : 0;
    const mid = ((start + angle) / 2 / 100 * 360 - 90) * Math.PI / 180;
    const percent = total ? (count / total * 100).toFixed(1) : '0';
    if (count) segments.push(`<path class="em-sector" data-point="${i}" tabindex="0" role="button" aria-label="${esc(p.name)}，${count} 题，${percent}%，点击定位考点" style="fill:${color};--dx:${Math.cos(mid)*7}px;--dy:${Math.sin(mid)*7}px" d="M ${from} A 108 108 0 ${large} 1 ${to} L ${innerTo} A 72 72 0 ${large} 0 ${innerFrom} Z"><title>${esc(p.name)} · ${count} 题 · ${percent}%</title></path>`);
    return `<button type="button" class="em-donut-key" data-point="${i}"><i style="background:${color}"></i><span>${esc(p.name)}</span><b>${total ? (count / total * 100).toFixed(1) : 0}%</b></button>`;
  }).join('');
  const chart = total ? `<section class="em-distribution">
    <h4>考点分布</h4>
    <p class="sub">按涉及题次数分配，一道题可涉及多个考点。以下占比合计为 100%。</p>
    <div class="em-donut-layout">
      <div class="em-donut"><svg viewBox="0 0 280 280" aria-label="考点分布，可悬浮查看或点击定位">${segments.join('')}</svg><div class="em-donut-center"><strong>${points.length}</strong><span>个考点</span></div></div>
      <div class="em-donut-legend">${legend}</div>
    </div>
  </section>` : '';
  $('emHeatBars').innerHTML = points.length ? `<div class="em-point-grid">${rows}</div>${chart}` : '<div class="ro-empty">暂无热力数据</div>';

  bindExamChart($('emHeatBars'), points, total);
  $('emQuestions').innerHTML = (res.questions || []).map(q => {
    const matches = (q.matches || []).length
      ? q.matches.map(m => `
          <div class="em-match">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <span class="badge ok">${esc(m.lecture_title)}</span>
              <strong>${esc(m.section_title)}</strong>

              ${m.pdf_url ? `<a class="btn-link" style="margin-left:auto;padding:2px 8px;font-size:12px" href="${esc(m.pdf_url)}" target="_blank">📄 看讲义 PDF</a>` : ''}
            </div>
            <p style="margin:6px 0">${esc(m.reason)}</p>
            <div class="sub" style="border-left:3px solid #c9b395;padding-left:10px;overflow-wrap:anywhere">讲义摘录 · ${esc(m.evidence)}</div>
          </div>`).join('')
      : '<div class="sub">当前讲义中没有找到充分依据，所属考点在上方标注为讲义未覆盖</div>';
    return `<details class="exam-q-card">
      <summary class="exam-q-head"><strong>第 ${q.index} 题</strong>${q.point ? ` <span class="badge">${esc(q.point)}</span>` : ''}${q.concept ? ` <strong>${esc(q.concept)}</strong>` : ''}</summary>
      <p class="exam-q-text">${esc(q.question)}</p>
      <div class="em-matches">${matches}</div>
    </details>`;
  }).join('');
  if (typeof window.renderMathInElement === 'function') {
    window.renderMathInElement(out, {
      delimiters: [{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],
      throwOnError:false, trust:false, maxExpand:500, maxSize:10
    });
  }
}

export async function loadExamMapPage(params = new URLSearchParams()) {
  const sel = $('emCourse');
  if (!sel) return;
  try {
    const lecs = await ensureLectures();
    const courses = groupCourses(lecs);
    const wantCourse = params.get('course') || $('courseSelect')?.value || sel.value || (courses[0]?.id || '');
    sel.innerHTML = courses.map(c => `<option value="${esc(c.id)}">${esc(c.name)}（${c.lectures.length} 讲）</option>`).join('');
    if (wantCourse && [...sel.options].some(o => o.value === wantCourse)) sel.value = wantCourse;
  } catch (err) {
    showToast('加载课程失败：' + err.message);
  }
}

export function bindExamMapPage() {
  $('emRunBtn')?.addEventListener('click', async () => {
    const cid = $('emCourse')?.value;
    if (!cid) return showToast('请先选择目标课程');
    const fileInp = $('emFile');
    const file = fileInp?.files?.[0];
    const text = ($('emText')?.value || '').trim();
    if (!file && !text) return showToast('请上传真题文件或粘贴至少一道题目');

    const btn = $('emRunBtn');
    const st = $('emStatus');
    btn.disabled = true;
    $('emOutput').hidden = true;
    st.textContent = '正在从试卷提取并统计考点，然后逐讲扫描全部正文。首次分析可能需要几分钟…';
    try {
      let res;
      if (file) {
        const url = `/api/tools/exam-map/upload?course=${encodeURIComponent(cid)}&filename=${encodeURIComponent(file.name)}`;
        const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: file });
        res = await r.json();
        if (!r.ok) throw new Error(res.error || '上传分析失败');
      } else {
        res = await apiPost('/api/tools/exam-map', { course_id: cid, text });
      }
      renderExamMapResult(res);
      st.textContent = `分析完成：共 ${res.question_count} 题，命中 ${res.matched_question_count} 题`;
    } catch (err) {
      st.textContent = '分析失败：' + err.message;
      showToast(err.message);
    } finally {
      btn.disabled = false;
    }
  });
}
