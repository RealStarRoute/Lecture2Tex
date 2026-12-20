// Generation options injected into the teaching site.
(() => {
  const versions = [['full','完整讲义'], ['brief','精简讲义']];
  const colors = [['red','北大红'], ['yellow','荧光黄'], ['blue','湖水蓝']];
  window.JixueEditions = {
    defaultEdition: 'full-red',
    picker(selected) {
      const groups = versions.map(([mode,title]) => '<optgroup label="'+title+'">' +
        colors.map(([color,label]) => {
          const id = mode+'-'+color;
          return '<option value="'+id+'" '+(selected===id?'selected':'')+'>'+title+' · '+label+'</option>';
        }).join('')+'</optgroup>').join('');
      return '<label style="display:inline-flex;align-items:center;gap:6px;font-size:13px">生成样式' +
        '<select class="l2t-btn" data-edition title="完整讲义始终保留，所选副本另存到导出目录。精简版保留主干知识与题目。">' +
        groups+'</select></label>';
    }
  };
})();
