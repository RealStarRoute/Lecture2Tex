import { loadUsage, bindUsage } from './usage.js';
import { apiGet, esc } from './api.js';
import {
  loadCoursesHub, bindCoursesHub,
  loadKnowledgeHub, bindKnowledgeHub,
  bindGlobalSearch,
} from './hub.js';
import { loadQa, bindQa } from './qa.js';
import { loadPractice, bindPractice } from './practice.js';

const PAGE = {
  courses: 'page-courses',
  knowledge: 'page-knowledge',
  qa: 'page-qa',
  practice: 'page-practice',
  workspace: 'page-workspace',
  usage: 'page-usage',
};

const ALIAS = {
  exam: 'knowledge',
  library: 'courses',
  generate: 'knowledge',
  jobs: 'workspace',
  search: 'courses',
  settings: 'courses',
};

const TITLE = {
  courses: '课程讲义',
  knowledge: '知识中心',
  qa: '有问必答',
  practice: '刷题复盘',
  workspace: '视频加工',
  usage: '用量看板',
};

function currentRoute() {
  const raw = (location.hash || '#/courses').replace(/^#\/?/, '');
  const [nameRaw, qs] = raw.split('?');
  const mapped = ALIAS[nameRaw] || nameRaw;
  return { name: PAGE[mapped] ? mapped : 'courses', params: new URLSearchParams(qs || '') };
}

async function loadGlobalCourseSelect() {
  const sel = document.getElementById('courseSelect');
  if (!sel) return;
  try {
    const data = await apiGet('/api/courses');
    const list = data.courses || [];
    const cur = sel.value;
    sel.innerHTML = '<option value="">全部课程</option>' + list.map(c =>
      `<option value="${esc(c.id)}">${esc(c.name)}</option>`
    ).join('');
    if (cur && [...sel.options].some(o => o.value === cur)) sel.value = cur;
  } catch (_) {}
}

async function applyRoute() {
  const { name, params } = currentRoute();
  document.querySelectorAll('.page').forEach(p => { p.hidden = p.id !== PAGE[name]; });
  document.querySelectorAll('.sidenav a[data-route]').forEach(a => {
    a.classList.toggle('on', a.dataset.route === name);
  });
  document.title = (TITLE[name] || '学习工作台') + ' · Lecture2TeX';

  if (name === 'usage') await loadUsage();
  if (name === 'courses') await loadCoursesHub();
  if (name === 'knowledge') await loadKnowledgeHub(params);
  if (name === 'qa') await loadQa(params);
  if (name === 'practice') await loadPractice(params);
}

function bind() {
  bindUsage();
  bindCoursesHub();
  bindKnowledgeHub();
  bindQa();
  bindPractice();
  bindGlobalSearch();

  document.getElementById('examClose')?.addEventListener('click', () => {
    document.getElementById('examDrawer')?.close();
  });

  document.getElementById('courseSelect')?.addEventListener('change', () => {
    const v = document.getElementById('courseSelect').value;
    const { name } = currentRoute();
    if (name === 'courses') loadCoursesHub();
    if (name === 'knowledge') loadKnowledgeHub(new URLSearchParams(v ? { course: v } : {}));
    if (name === 'qa') {
      const qaSel = document.getElementById('qaCourse');
      if (qaSel && [...qaSel.options].some(o => o.value === v)) qaSel.value = v;
    }
    if (name === 'practice') loadPractice(new URLSearchParams(v ? { course: v } : {}));
  });

  document.addEventListener('keydown', (e) => {
    const tag = (document.activeElement?.tagName || '').toLowerCase();
    if (e.key === '/' && !['input', 'textarea', 'select'].includes(tag)) {
      const gs = document.getElementById('globalSearchInput');
      if (gs) { e.preventDefault(); gs.focus(); }
    }
  });

  window.addEventListener('hashchange', applyRoute);
}

async function init() {
  bind();
  await loadGlobalCourseSelect();
  await applyRoute();
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
else init();
