# ⑦ TeX to PDF

本地 Tectonic 编译前会检查讲义，默认在临时副本中应用确定性的排版修复。原稿及内容校验报告的指纹保持不变，断点续跑和首次编译共用这套规则。

- 在 `\texttt{…}` 中单独为裸箭头命令加上 `\ensuremath{…}`，保留已有数学环境、嵌套宏和代码示例。
- 加载 `graphicx` 时，实测 `center` 中独立的普通 `tabular` 表格宽度。窄表保持原尺寸，超过行宽且不超过行宽 1.35 倍的表格等比例缩小。更宽或结构复杂的表格留给质检，避免过度缩小。
- 中文模板的圈号交给中文字体排印，缺失的勾号和暂停标识用等价符号呈现。对纯文字箭头流程图，按行宽等比例缩放。
- 横向越界达到 30 pt 时质检仍会拦截，日志中的源码行号会一并写入 `pdf_check.json`。质检失败时保留上一份合格 PDF。

## 输入 / 输出

| | |
|---|---|
| 输入 | `<V>/notes.tex`（或显式给的任意 .tex） |
| 输出 | `<V>/build/YYYY-MM-DD.pdf`（优先使用讲次目录日期，可用 `--pdf-name` 指定） |
| 输出 | `<V>/build/notes.log`（默认保留，`--no-logs` 可关） |

## 怎么跑

```bash
source ~/ChallengeCup/env.sh
cd ~/ChallengeCup/Lecture2Tex

# 传工作目录：默认找 <V>/notes.tex
$PY steps/07_tex_to_pdf/tex_to_pdf.py data/1

# 传具体文件
$PY steps/07_tex_to_pdf/tex_to_pdf.py data/1/notes.tex

# 自定义输出目录 / 引擎
$PY steps/07_tex_to_pdf/tex_to_pdf.py data/1 --outdir data/1/build --engine ~/bin/tectonic
```

## 引擎

解析顺序：`--engine` → `$TECTONIC` → `~/bin/tectonic` → `/tmp/tectonic` → `PATH`。

本机（2026-10-20）已把 **tectonic 0.15.0** 放到 `~/bin/tectonic`。
第一次编译会拉取宏包（本仓库用到 ctex、ocgx2、hyperref、adjustbox 等），
之后走本地缓存。

## 失败时看哪里

- 退出码 1：TeX 编译失败；stderr 会打印最后几行，`build/notes.log` 里有
  `!` 开头的错误；
- 退出码 2：找不到引擎或输入文件；
- 详情见编译日志和 `build/pdf_check.json`。默认不注释出错行，不会以删掉内容的方式强行编译。

## 为什么单独一步

- ⑥ 可以在没有 TeX 的机器上跑（只调 API + 写文本）；
- ⑦ 可以在不联网的机器上跑（只编译）；
- 出问题时能一眼分清是「内容/格式生成错了」还是「编译环境坏了」。

## 2026-11-20 追加

- **`$$…\tag{N}$$` 无损修复**：⑥ 偶尔把 `\tag` 写进 `$$…$$`（amsmath 不允许），
  autoheal 会整条注释公式（data/3/7 一次丢 12 条推导公式）。编译前把单行
  `$$…\tag{N}$$` 转成 `\begin{equation}…\tag{N}\end{equation}`（公式与编号
  无损保留）；对 autoheal 已注释的同类行撤销注释并转换。多行公式仍走 autoheal。
- 资源错误（`tikz.sty not found` 等）联网重试；tectonic 缓存缺宏包时先
  `--only-cached` 再在线重试一次。
