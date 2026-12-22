const assert = require('node:assert/strict');
const test = require('node:test');
const vm = require('node:vm');
const bridge = require('node:fs').readFileSync(process.argv[2] || require.resolve('../web/js/pku_bridge.js'), 'utf8');
const course = 'https://course.pku.edu.cn';
const player = 'https://onlineroomse.pku.edu.cn/player';
const list = course + '/webapps/bb-streammedia-hqy-BBLEARN/videoList.action?course_id=_42_1&mode=view';

function page(url, top, saved, sessionStorage, referrer = '') {
  const events = {};
  const routes = [];
  const location = new URL(url);
  location.replace = target => routes.push(target);
  const on = (name, fn) => { events[name] = fn; };
  const window = { addEventListener: on };
  window.top = top || window;
  if (saved) window.pywebview = { api: { pku_get_last_videolist: async () => saved } };
  const document = {
    referrer, querySelector: () => null, readyState: 'loading', addEventListener: on, getElementById: () => null,
    createElement: () => ({ style: {}, addEventListener: on }),
    body: { appendChild() {} },
  };
  const script = bridge.replace('  function boot() {',
    '  window.openList = takeoverVideoListPage; function boot() {');
  vm.runInNewContext(script, { window, location, document, sessionStorage, URL, XMLHttpRequest: class {}, setTimeout() {} });
  return { events, window, routes };
}

test('嵌套播放器只通知顶层，优先返回当前课程', async () => {
  const outer = page(course + '/playVideo.action?course_id=_42_1', null, course + '/');
  const inner = page(player, outer.window);
  let data;
  outer.window.postMessage = (msg, origin) => { assert.equal(origin, course); data = msg; };
  inner.events.DOMContentLoaded();
  await inner.events.click();
  assert.deepEqual(inner.routes, []);
  const source = inner.window;
  await outer.events.message({ data, source, origin: 'https://example.org' });
  assert.deepEqual(outer.routes, []);
  await outer.events.message({ data, source, origin: new URL(player).origin });
  assert.deepEqual(outer.routes, [list]);
});

test('子页面不启动第二套工具栏', () => {
  const outer = page(course + '/');
  assert.ok(outer.events.DOMContentLoaded);
  assert.equal(page(course + '/', outer.window).events.DOMContentLoaded, undefined);
});

test('独立播放器读取历史实录，缺失时回到顶层首页', async () => {
  for (const saved of [list, 'https://example.org/']) {
    const p = page(player, null, saved);
    p.events.DOMContentLoaded();
    await p.events.click();
    assert.deepEqual(p.routes, [saved === list ? list : course + '/webapps/portal/execute/tabs/tabAction?tab_tab_group_id=_1_1']);
  }
});

test('播放地址只有视频编号，连续切课时即使桌面端只记得首页也返回对应实录', async () => {
  const store = new Map();
  const session = { setItem: store.set.bind(store), getItem: store.get.bind(store) };
  const shell = page(course + '/course', null, null, session);
  for (const target of [list, list.replace('_42_1', '_57_1')]) {
    await shell.window.openList(target, { spaMode: true });
    const outer = page(course + '/playVideo.action?video_id=101', null, course + '/', session);
    const inner = page(player, outer.window);
    let message;
    outer.window.postMessage = data => { message = data; };
    inner.events.DOMContentLoaded();
    await inner.events.click();
    await outer.events.message({ data: message, origin: new URL(player).origin, source: inner.window });
    assert.deepEqual(outer.routes, [target]);
  }
});

test('来源实录优先于过期的会话记录', async () => {
  const outer = page(course + '/playVideo.action', null, course + '/', { getItem: () => '_57_1' }, list);
  await outer.events.message({ data: { type: '__l2t_return_to_videolist__' },
    origin: new URL(player).origin, source: { top: outer.window } });
  assert.deepEqual(outer.routes, [list]);
});
