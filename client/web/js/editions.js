// Generation options injected into the teaching site.
(() => {
  const colors = [['red','北大红'], ['yellow','荧光黄'], ['blue','湖水蓝']];
  const defaultEdition = 'brief-red';
  function normalize(value) {
    // Migrate only the lecture version; retain the student's course colour.
    const match = typeof value === 'string' && /^(?:full|brief)-(red|blue|yellow)$/.exec(value);
    return match ? 'brief-' + match[1] : defaultEdition;
  }
  function remember(cid, value) {
    const edition = normalize(value);
    try { localStorage.setItem('__l2t_edition_' + cid, edition); } catch (_) {}
    return edition;
  }
  function preferred(cid) {
    let saved;
    try { saved = localStorage.getItem('__l2t_edition_' + cid); } catch (_) {}
    const edition = normalize(saved);
    if (saved && saved !== edition) remember(cid, edition);
    return edition;
  }
  window.JixueEditions = {
    defaultEdition, preferred, remember,
    picker(selected) {
      const current = normalize(selected);
      const options = colors.map(([color,label]) => {
        const id = 'brief-' + color;
        return '<option value="'+id+'"'+(current===id?' selected':'')+'>'+label+'</option>';
      }).join('');
      return '<label style="display:inline-flex;align-items:center;gap:6px;font-size:13px">讲义配色' +
        '<select class="l2t-btn" data-edition title="高密度单栏，配色不改变讲义内容。">' +
        options+'</select></label>';
    }
  };
})();
