import { apiGet, apiPost, esc, showToast } from './api.js';

const $ = (id) => document.getElementById(id);
const state = { plans: [], courses: [], planId: null, day: null, month: null, bound: false, formFilled: false };

const KIND = { study: '精读', practice: '做题', review: '二刷', final: '速查' };

function pad(n) { return String(n).padStart(2, '0'); }
function iso(d) { return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`; }
function parseDate(s) { const [y, m, d] = String(s).split('-').map(Number); return new Date(y, m - 1, d); }
function addDays(d, n) { const x = new Date(d); x.setDate(x.getDate() + n); return x; }
function todayIso() { return iso(new Date()); }
function fmtMin(m) {
  m = Math.max(0, Math.round(Number(m) || 0));
  const h = Math.floor(m / 60), r = m % 60;
  return h ? `${h} 小时${r ? ' ' + r + ' 分' : ''}` : `${r} 分钟`;
}
function plan() { return state.plans.find(p => p.id === state.planId) || null; }
function weekdayName(n) { return ['周一', '周二', '周三', '周四', '周五', '周六', '周日'][n - 1] || ''; }
export async function loadPlan() {
  bindPlan();
  const box = $('planList');
  if (!box) return;
  box.innerHTML = '<div class="ro-loading">加载中…</div>';
  try {
    const [data, courses] = await Promise.all([apiGet('/api/plans'), apiGet('/api/courses')]);
    state.plans = data.plans || [];
    state.courses = courses.courses || [];
    const src = $('planSource');
    if (src) {
      src.textContent = data.source === 'demo' ? '示例数据' : (data.source === 'empty' ? '' : '本地计划');
      src.className = 'ro-badge' + (data.source === 'demo' ? ' demo' : '');
    }
    const sel = $('planCourse');
    const cur = sel.value;
    sel.innerHTML = state.courses.map(c => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join('')
      || '<option value="">暂无课程</option>';
    if (cur && state.courses.some(c => c.id === cur)) sel.value = cur;
    if (!state.planId || !plan()) state.planId = state.plans[0]?.id || null;
    const p = plan();
    if (p && !state.month) state.month = parseDate(p.start_date);
    if (!state.day) {
      const first = (p?.tasks || [])[0];
      state.day = first ? first.date : todayIso();
    }
    if (p && !state.formFilled) { fillForm(p); state.formFilled = true; }
    renderPlanList();
    renderPlan();
  } catch (e) {
    box.innerHTML = `<div class="ro-error">${esc(e.message)}</div>`;
  }
}

function renderPlanList() {
  const box = $('planList');
  if (!state.plans.length) {
    box.innerHTML = '<div class="ro-empty">还没有计划，右侧填考试日期生成一个。</div>';
    return;
  }
  box.innerHTML = state.plans.map(p => {
    const s = p.summary || {};
    return `<div class="plan-item ${p.id === state.planId ? 'on' : ''}" data-plan="${esc(p.id)}">
      <div class="t">${esc(p.course || p.course_id)} · ${esc(p.exam_name)}</div>
      <div class="m">${esc(p.exam_date)} · ${s.done_count || 0}/${s.task_count || 0} 完成</div>
      <button class="plan-del" data-del="${esc(p.id)}" title="删除">×</button>
    </div>`;
  }).join('');
}

function fillForm(p) {
  if (!p) return;
  if (p.course_id) $('planCourse').value = p.course_id;
  $('planName').value = p.exam_name || '期中';
  $('planDate').value = p.exam_date || '';
  $('planStart').value = p.start_date || todayIso();
  $('planDaily').value = p.daily_minutes || 120;
  $('planBuffer').value = p.buffer_days ?? 1;
  $('planImportance').value = p.importance || 'all';
  $('planLow').checked = !!p.low_mastery_only;
}

function selectPlan(id) {
  state.planId = id;
  const p = plan();
  if (!p) return;
  state.month = parseDate(p.start_date);
  const first = (p.tasks || [])[0];
  state.day = first ? first.date : todayIso();
  fillForm(p);
  state.formFilled = true;
  renderPlanList();
  renderPlan();
}
function renderPlan() {
  const p = plan();
  const empty = $('planEmpty'), body = $('planBody');
  if (!p) { empty.hidden = false; body.hidden = true; return; }
  empty.hidden = true; body.hidden = false;
  const s = p.summary || {};
  $('planStats').innerHTML = [
    `<div class="stat"><b>${s.days_left ?? '—'}</b><span>距考试（天）</span></div>`,
    `<div class="stat"><b>${s.task_count || 0}</b><span>任务 · 已完成 ${s.done_count || 0}</span></div>`,
    `<div class="stat"><b>${fmtMin(s.total_minutes)}</b><span>总时长 · 每天 ${p.daily_minutes} 分钟</span></div>`,
    `<div class="stat"><b>${s.study_days || 0}</b><span>学习日 · 缓冲 ${p.buffer_days} 天${s.unscheduled_count ? ` · 未排 ${s.unscheduled_count} 项` : ''}</span></div>`,
  ].join('');
  renderCalendar(p);
  renderDay(p);
}

function renderCalendar(p) {
  const base = state.month || parseDate(p.start_date);
  const y = base.getFullYear(), m = base.getMonth();
  $('calTitle').textContent = `${y} 年 ${m + 1} 月`;
  const info = new Map((p.summary?.days || []).map(d => [d.date, d]));
  const first = new Date(y, m, 1);
  const offset = (first.getDay() + 6) % 7;
  const start = addDays(first, -offset);
  const pStart = parseDate(p.start_date), pExam = parseDate(p.exam_date);
  const cells = ['一', '二', '三', '四', '五', '六', '日']
    .map(w => `<div class="cal-w">${w}</div>`);
  for (let i = 0; i < 42; i++) {
    const d = addDays(start, i), key = iso(d), day = info.get(key);
    const cls = ['cal-cell'];
    if (d.getMonth() !== m) cls.push('out');
    if (key === todayIso()) cls.push('today');
    if (key === state.day) cls.push('sel');
    if (day?.exam) cls.push('exam');
    if (day?.buffer) cls.push('buffer');
    if (d < pStart || d > pExam) cls.push('off');
    const ratio = day ? Math.min(100, Math.round(day.minutes / Math.max(1, p.daily_minutes) * 100)) : 0;
    const tag = day?.exam ? '<span class="cal-tag">考试</span>'
      : day?.buffer ? '<span class="cal-tag buffer">缓冲</span>' : '';
    cells.push(`<button type="button" class="${cls.join(' ')}" data-date="${key}">
      <span class="cal-d">${d.getDate()}</span>${tag}
      ${day && day.minutes ? `<span class="cal-bar"><i style="width:${ratio}%"></i></span><span class="cal-m">${day.tasks.length} 项 · ${day.minutes} 分</span>` : ''}
    </button>`);
  }
  $('calGrid').innerHTML = cells.join('');
}
function renderDay(p) {
  const day = (p.summary?.days || []).find(d => d.date === state.day);
  const tasks = day?.tasks || [];
  const d = parseDate(state.day);
  $('dayTitle').textContent = `${state.day} ${weekdayName(d.getDay() === 0 ? 7 : d.getDay())}`;
  $('dayMeta').textContent = tasks.length ? `${tasks.length} 项 · ${fmtMin(day.minutes)}` : '无任务';
  $('dayTasks').innerHTML = tasks.length ? tasks.map(t => `
    <label class="task ${t.done ? 'done' : ''}">
      <input type="checkbox" data-task="${esc(t.id)}" ${t.done ? 'checked' : ''}>
      <span class="task-kind ${esc(t.kind)}">${esc(KIND[t.kind] || t.kind)}</span>
      <span class="task-t">${esc(t.title)}</span>
      ${t.lecture_no ? `<span class="task-src">L${pad(t.lecture_no)}</span>` : ''}
      <span class="task-m">${t.minutes} 分</span>
    </label>`).join('') : '<div class="ro-empty">这天没有安排，休息或补进度。</div>';
}
export function bindPlan() {
  if (state.bound) return;
  state.bound = true;
  if (!$('planForm')) return;
  if (!$('planDate').value) $('planDate').value = iso(addDays(new Date(), 14));
  if (!$('planStart').value) $('planStart').value = todayIso();
  $('planForm').addEventListener('submit', generatePlan);
  $('calPrev').addEventListener('click', () => changeMonth(-1));
  $('calNext').addEventListener('click', () => changeMonth(1));
  $('calGrid').addEventListener('click', (e) => {
    const b = e.target.closest('[data-date]');
    if (!b) return;
    state.day = b.dataset.date;
    const p = plan();
    if (p) renderPlan();
  });
  $('planList').addEventListener('click', (e) => {
    const del = e.target.closest('[data-del]');
    if (del) { e.stopPropagation(); removePlan(del.dataset.del); return; }
    const item = e.target.closest('[data-plan]');
    if (item) selectPlan(item.dataset.plan);
  });
  $('dayTasks').addEventListener('change', (e) => {
    const cb = e.target.closest('input[data-task]');
    if (cb) toggleTask(cb.dataset.task, cb.checked);
  });
  $('planExport').addEventListener('click', exportPlanCsv);
}

function changeMonth(n) {
  const p = plan();
  const base = state.month || (p ? parseDate(p.start_date) : new Date());
  state.month = new Date(base.getFullYear(), base.getMonth() + n, 1);
  if (p) renderCalendar(p);
}

async function generatePlan(e) {
  e.preventDefault();
  const payload = {
    course_id: $('planCourse').value,
    exam_name: $('planName').value.trim() || '期中',
    exam_date: $('planDate').value,
    start_date: $('planStart').value || todayIso(),
    daily_minutes: Number($('planDaily').value) || 120,
    buffer_days: Number($('planBuffer').value) || 0,
    importance: $('planImportance').value,
    low_mastery_only: $('planLow').checked,
  };
  if (!payload.course_id) { showToast('先选一门课程', false); return; }
  if (!payload.exam_date) { showToast('先填考试日期', false); return; }
  const btn = $('planGenerate');
  btn.disabled = true; btn.textContent = '排期中…';
  try {
    const data = await apiPost('/api/plans', payload);
    const p = data.plan;
    state.plans = state.plans.filter(x => x.id !== p.id).concat(p);
    state.planId = p.id;
    state.month = parseDate(p.start_date);
    state.day = (p.summary.days.find(d => d.tasks.length) || {}).date || todayIso();
    state.formFilled = true;
    renderPlanList(); renderPlan();
    showToast('计划已生成');
  } catch (err) {
    showToast(err.message, false);
  } finally {
    btn.disabled = false; btn.textContent = '生成计划';
  }
}
async function toggleTask(id, done) {
  const p = plan();
  if (!p) return;
  const ids = p.tasks.filter(t => t.id === id ? done : t.done).map(t => t.id);
  try {
    const data = await apiPost(`/api/plans/${encodeURIComponent(p.id)}`, { done_ids: ids });
    const idx = state.plans.findIndex(x => x.id === data.plan.id);
    if (idx >= 0) state.plans[idx] = data.plan;
    renderPlanList(); renderPlan();
  } catch (err) {
    showToast(err.message, false);
    renderPlan();
  }
}

async function removePlan(id) {
  if (!confirm('删除这个复习计划？')) return;
  try {
    await apiPost(`/api/plans/${encodeURIComponent(id)}/delete`, {});
    state.plans = state.plans.filter(p => p.id !== id);
    if (state.planId === id) state.planId = state.plans[0]?.id || null;
    const p = plan();
    if (p) state.month = parseDate(p.start_date);
    renderPlanList(); renderPlan();
    showToast('已删除');
  } catch (err) {
    showToast(err.message, false);
  }
}

function exportPlanCsv() {
  const p = plan();
  if (!p) return;
  const head = ['日期', '类型', '任务', '分钟', '完成', '来源讲次', '重要度', '掌握度'];
  const rows = (p.tasks || []).slice()
    .sort((a, b) => a.date.localeCompare(b.date))
    .map(t => [
      t.date, KIND[t.kind] || t.kind, t.title, t.minutes, t.done ? '是' : '否',
      t.lecture_no ? `L${pad(t.lecture_no)}` : '',
      t.importance != null ? Math.round(t.importance * 100) + '%' : '',
      t.mastery != null ? Math.round(t.mastery * 100) + '%' : '',
    ]);
  const csv = [head, ...rows]
    .map(r => r.map(v => `"${String(v ?? '').replace(/"/g, '""')}"`).join(','))
    .join('\r\n');
  const blob = new Blob(['\ufeff' + csv], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `复习计划-${p.course || p.course_id}-${p.exam_date}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}