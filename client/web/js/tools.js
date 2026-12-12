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

/* =========================== 1. 一页 A4 考前速查卡 =========================== */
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
    const columns = layout.startsWith('2') ? 2 : 3;
    const landscape = layout.endsWith('land');
    const btn = $('csGenerateBtn');
    const box = $('csResult');
    btn.disabled = true;
    btn.textContent = '⏳ 正在抽取并编译 A4 PDF…';
    box.hidden = false;
    box.innerHTML = '<div class="ro-loading">正在从讲义源码抽取定理/公式/易错反例并调用 Tectonic 编译 A4 速查卡…</div>';
    try {
      const res = await apiPost('/api/tools/cheatsheet', {
        course_id: cid,
        lecture_ids: checked.length ? checked : null,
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
            <span class="sub">覆盖 ${res.lectures} 讲 · 抽取核心条目 ${res.items} 条 · 展示公式 ${res.formulas} 条 · ⑥b 易错反例 ${res.pitfalls} 条</span>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            ${res.compiled && res.pdf_url ? `<a class="btn-link primary" href="${esc(res.pdf_url)}" target="_blank">📄 打开 / 下载 A4 PDF</a>` : ''}
            <a class="btn-link" href="${esc(res.tex_url)}" target="_blank">🧾 下载 LaTeX 源码</a>
          </div>
        </div>
        ${res.compile_error ? `<div class="errbox warn">PDF 编译提示：${esc(res.compile_error)}</div>` : ''}
        <details style="margin-top:10px"><summary style="cursor:pointer;color:var(--fg2)">预览生成的 LaTeX 源码</summary>
          <pre class="res pre" style="margin-top:8px;max-height:360px">${esc(res.tex_preview || '')}</pre>
        </details>`;
      showToast(res.compiled ? 'A4 考前速查卡 PDF 已生成' : '已生成速查卡 TeX 源码');
    } catch (err) {
      box.innerHTML = `<div class="ro-err">生成失败：${esc(err.message)}</div>`;
    } finally {
      btn.disabled = false;
      btn.textContent = '⚡ 生成 A4 速查卡 PDF';
    }
  });
}

/* =========================== 2. 历年真题反查 + 热力图 =========================== */
function renderExamMapResult(res) {
  const out = $('emOutput');
  if (!out) return;
  out.hidden = false;
  $('emHeatMeta').textContent = `${res.course} · 共解析 ${res.question_count} 道真题，成功反查定位 ${res.matched_question_count} 道`;

  const bars = (res.heatmap_lectures || []).map(h => {
    const pct = Math.max(2, Math.round((h.intensity || 0) * 100));
    const hotCls = h.intensity >= 0.7 ? 'hot-high' : (h.intensity >= 0.35 ? 'hot-mid' : 'hot-low');
    const secs = (h.top_sections || []).map(s => `<span class="badge">${esc(s)}</span>`).join(' ');
    return `<div class="heat-row">
      <div class="heat-label">
        <strong>${esc(h.lecture_title)}</strong>
        ${h.pdf_url ? `<a class="btn-link" style="padding:1px 7px;font-size:11px" href="${esc(h.pdf_url)}" target="_blank">PDF</a>` : ''}
      </div>
      <div class="heat-track"><i class="${hotCls}" style="width:${h.question_hits ? pct : 0}%"></i></div>
      <div class="heat-val">${h.question_hits} 题 · ${h.share_pct}%</div>
      ${secs ? `<div class="heat-secs">${secs}</div>` : ''}
    </div>`;
  }).join('');
  $('emHeatBars').innerHTML = bars || '<div class="ro-empty">暂无热力数据</div>';

  const hotSecs = (res.hot_sections || []).slice(0, 8);
  $('emHotSections').innerHTML = hotSecs.length
    ? `<h4 style="margin:0 0 8px;font-size:13px;color:var(--fg2)">🔥 最高频考点章节 TOP ${hotSecs.length}</h4>
       <div class="hot-sec-grid">${hotSecs.map((s, i) => `
         <div class="hot-sec-chip">
           <span class="badge ok">#${i + 1}</span>
           <strong>${esc(s.section_title)}</strong>
           <span class="sub">${esc(s.lecture_title)} · 命中 ${s.hits} 次</span>
           ${s.pdf_url ? `<a href="${esc(s.pdf_url)}" target="_blank" style="margin-left:auto;font-size:12px">打开 PDF →</a>` : ''}
         </div>`).join('')}</div>`
    : '';

  $('emQuestions').innerHTML = (res.questions || []).map(q => {
    const matches = (q.matches || []).length
      ? q.matches.map(m => `
          <div class="em-match">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <span class="badge ok">${esc(m.lecture_title)}</span>
              <strong>${esc(m.section_title)}</strong>
              <span class="sub">匹配词：${esc((m.matched_terms || []).join(' / '))}</span>
              ${m.pdf_url ? `<a class="btn-link" style="margin-left:auto;padding:2px 8px;font-size:12px" href="${esc(m.pdf_url)}" target="_blank">📄 看讲义 PDF</a>` : ''}
            </div>
          </div>`).join('')
      : '<div class="sub">未在当前课程讲义中找到强匹配章节</div>';
    return `<article class="exam-q-card">
      <div class="exam-q-head"><strong>第 ${q.index} 题</strong></div>
      <p class="exam-q-text">${esc(q.question)}</p>
      <div class="em-matches">${matches}</div>
    </article>`;
  }).join('');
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
    st.textContent = '正在扫描全课讲义并计算真题命中热力图…';
    try {
      let res;
      if (file) {
        const url = `/api/tools/exam-map/upload?course=${encodeURIComponent(cid)}&filename=${encodeURIComponent(file.name)}`;
        const r = await fetch(url, { method: 'POST', body: file });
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
