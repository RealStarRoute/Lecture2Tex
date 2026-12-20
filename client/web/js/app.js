import { loadUsage, bindUsage } from './usage.js';
import { apiGet, esc } from './api.js';
import { loadCloudCourses, loadCoursesHub, bindCoursesHub, bindGlobalSearch } from './hub.js';
import {
  loadCheatsheetPage, bindCheatsheetPage,
  loadExamMapPage, bindExamMapPage,
} from './tools.js';

const PAGE = {
  courses: 'page-courses',
  cheatsheet: 'page-cheatsheet',
  'exam-map': 'page-exam-map',
  workspace: 'page-workspace',
  usage: 'page-usage',
};

const ALIAS = {
  library: 'courses',
  jobs: 'workspace',
  search: 'courses',
  settings: 'courses',
  knowledge: 'courses',
  qa: 'courses',
  practice: 'exam-map',
};

const TITLE = {
  courses: '课程讲义',
  cheatsheet: '考前速查卡',
  'exam-map': '真题热力图',
  workspace: '视频加工',
  usage: '用量看板',
};

let hosted = false;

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
  if (hosted && !['courses', 'workspace'].includes(name)) {
    location.hash = '#/courses';
    return;
  }
  document.querySelectorAll('.page').forEach(p => { p.hidden = p.id !== PAGE[name]; });
  document.querySelectorAll('[data-route]').forEach(a => {
    a.classList.toggle('on', a.dataset.route === name);
  });
  document.title = (TITLE[name] || '课程讲义') + ' · 记学';

  if (name === 'usage') await loadUsage();
  if (name === 'courses') await (hosted ? loadCloudCourses() : loadCoursesHub());
  if (name === 'cheatsheet') await loadCheatsheetPage(params);
  if (name === 'exam-map') await loadExamMapPage(params);
}

const QUOTES = [
  { text: '世界很大，值得去看看它为什么这样转。', author: '理查德·费曼' },
  { text: '好奇心比答案走得更远。', author: '' },
  { text: '在未知面前，困惑不是笨拙，而是理解的起点。', author: '' },
  { text: '今天弄懂一个小问题，就已经比昨天靠近真理一点。', author: '' },
  { text: '真正重要的东西，往往始于一句“为什么会这样呢”。', author: '' },
  { text: '把复杂的事一点点拆开看，万物都有温柔的秩序。', author: '' },
];

let _quoteIndex = -1;
function showQuote(step = 0) {
  const box = document.getElementById('sidebarQuote');
  const txt = document.getElementById('quoteText');
  const aut = document.getElementById('quoteAuthor');
  if (!box || !txt || !aut) return;
  if (_quoteIndex < 0) _quoteIndex = Math.floor(Math.random() * QUOTES.length);
  else if (step) _quoteIndex = (_quoteIndex + step) % QUOTES.length;
  const q = QUOTES[_quoteIndex];
  txt.textContent = q.text;
  aut.textContent = q.author ? `—— ${q.author}` : '';
}

function bind() {
  // WebView2 exposes only the contiguous same-origin history. Jump over all
  // local routes, including hash changes, to restore the teaching page itself.
  document.getElementById('backToPkuLink')?.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey || event.button !== 0) return;
    const nav = window.navigation;
    const first = nav?.entries()[0]?.url || location.href;
    if (new URL(first).searchParams.get('from') !== 'pku') return;
    const steps = (nav?.currentEntry?.index ?? 0) + 1;
    if (steps < 1 || history.length <= steps) return;
    event.preventDefault();
    history.go(-steps);
  });

  bindUsage();
  bindCoursesHub();
  bindCheatsheetPage();
  bindExamMapPage();
  bindGlobalSearch();

  showQuote(0);
  const qBox = document.getElementById('sidebarQuote');
  qBox?.addEventListener('click', () => showQuote(1));
  qBox?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      showQuote(1);
    }
  });

  document.getElementById('courseSelect')?.addEventListener('change', () => {
    const v = document.getElementById('courseSelect').value;
    const { name } = currentRoute();
    if (name === 'courses') loadCoursesHub();
    if (name === 'cheatsheet') loadCheatsheetPage(new URLSearchParams(v ? { course: v } : {}));
    if (name === 'exam-map') loadExamMapPage(new URLSearchParams(v ? { course: v } : {}));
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
  const session = await apiGet('/api/auth/me').catch(() => null);
  hosted = Boolean(session?.hosted_service);
  if (hosted) {
    document.querySelectorAll('[data-route="usage"], [data-route="cheatsheet"], [data-route="exam-map"], .course-pick, .gsearch-wrap, .sidenav a[href="/reader.html"]').forEach(el => {
      el.style.display = 'none';
    });
  }
  bind();
  if (!hosted) await loadGlobalCourseSelect();
  await applyRoute();
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
else init();
