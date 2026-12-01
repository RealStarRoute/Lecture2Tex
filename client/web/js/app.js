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
  document.querySelectorAll('[data-route]').forEach(a => {
    a.classList.toggle('on', a.dataset.route === name);
  });
  document.title = (TITLE[name] || '课程讲义') + ' · 记学';

  if (name === 'usage') await loadUsage();
  if (name === 'courses') await loadCoursesHub();
  if (name === 'knowledge') await loadKnowledgeHub(params);
  if (name === 'qa') await loadQa(params);
  if (name === 'practice') await loadPractice(params);
}

const QUOTES = [
  { text: '世界很大，值得去看看它为什么这样转。', author: '理查德·费曼' },
  { text: '好奇心比答案走得更远。', author: '' },
  { text: '在未知面前，困惑不是笨拙，而是理解的起点。', author: '' },
  { text: '今天弄懂一个小问题，就已经比昨天靠近真理一点。', author: '' },
  { text: '科学就像在暗室里摸索开关，摸索本身也有微光。', author: '' },
  { text: '不必急着看清整座山，先认出脚下这一块石头就够了。', author: '' },
  { text: '凡有所思，皆有所得；慢慢走，路会自己长出来。', author: '' },
  { text: '真正重要的东西，往往始于一句“为什么会这样呢”。', author: '' },
  { text: '生活中没有可怕的东西，只有等待被理解的东西。', author: '玛丽·居里' },
  { text: '仰望星空的时候，记得保持少年般单纯的好奇。', author: '斯蒂芬·霍金' },
  { text: '未知从来不是高墙，而是向远方敞开的旷野。', author: '' },
  { text: '把复杂的事一点点拆开看，万物都有温柔的秩序。', author: '' },
];

let _quoteIndex = -1;
function showQuote(step = 0) {
  const box = document.getElementById('sidebarQuote');
  const txt = document.getElementById('quoteText');
  const aut = document.getElementById('quoteAuthor');
  if (!box || !txt || !aut) return;
  if (_quoteIndex < 0) {
    _quoteIndex = Math.floor(Math.random() * QUOTES.length);
  } else if (step) {
    _quoteIndex = (_quoteIndex + step) % QUOTES.length;
  }
  const q = QUOTES[_quoteIndex];
  txt.textContent = q.text;
  aut.textContent = q.author ? `—— ${q.author}` : '';
}

function bind() {
  bindUsage();
  bindCoursesHub();
  bindKnowledgeHub();
  bindQa();
  bindPractice();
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
