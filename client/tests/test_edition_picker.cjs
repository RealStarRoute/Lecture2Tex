const assert = require('node:assert/strict');
const test = require('node:test');
const vm = require('node:vm');
const fs = require('node:fs');
const load = path => fs.readFileSync(require.resolve('../web/' + path), 'utf8');
const options = load('js/editions.js');
const bridge = load('js/pku_bridge.js');

function page(storage) {
  const context = {window: {}, localStorage: storage};
  vm.runInNewContext(options, context);
  return context.window.JixueEditions;
}

test('只显示三种讲义配色，默认北大红', () => {
  const api = page();
  assert.equal(api.defaultEdition, 'brief-red');
  const html = api.picker();
  assert.deepEqual([...html.matchAll(/<option value="([^"]+)"/g)].map(x => x[1]),
    ['brief-red','brief-yellow','brief-blue']);
  assert.deepEqual([...html.matchAll(/<option [^>]+>([^<]+)/g)].map(x=>x[1]), ['北大红','荧光黄','湖水蓝']);
  assert.match(html, /value="brief-red" selected/);
  for (const source of [html, bridge, load('js/workspace.js'), load('index.html')]) {
    assert.doesNotMatch(source, /完整讲义|full-(?:red|blue|yellow)/);
  }
  assert.match(bridge, /A4 速查卡/);
  assert.match(bridge, /data-study-sheet/);
  assert.match(bridge, /pku_styled_pdf\(lid, style, edition\)/);
});

test('按课程迁移偏好，生成和导出沿用同一配色', () => {
  const saved = new Map([['__l2t_edition_a','full-blue'], ['__l2t_edition_b','brief-red']]);
  const api = page({getItem: key=>saved.get(key), setItem: (key,value)=>saved.set(key,value)});
  assert.equal(api.preferred('a'), 'brief-blue');
  assert.equal(saved.get('__l2t_edition_a'), 'brief-blue');
  assert.match(api.picker('full-yellow'), /value="brief-yellow" selected/);
  assert.equal(api.remember('a','brief-yellow'), 'brief-yellow');
  assert.equal(api.preferred('a'),'brief-yellow');
  assert.equal(api.preferred('b'),'brief-red');
  assert.equal(api.preferred('new'),'brief-red');
  assert.equal(api.remember('a','sheet-blue'),'brief-red');
  assert.match(bridge, /editions\?\.preferred\(cid\)/);
  assert.match(bridge, /editions\?\.remember\(cid, event\.target\.value\)/);
});

test('存储不可用时仍可选择配色，写入失败不影响读取旧配色', () => {
  const fail = () => { throw Error('storage disabled'); };
  const api = page({getItem: fail, setItem: fail});
  assert.equal(api.preferred('a'),'brief-red');
  assert.equal(api.remember('a','brief-blue'),'brief-blue');
  assert.equal(page({getItem: ()=>'full-yellow',setItem: fail}).preferred('a'),'brief-yellow');
});
