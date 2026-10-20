# ⑧ Text to PDF —— 本地编译，内容/格式零改动

> 路线图第 7 项（校验与编译）。**状态：已接入默认链路（2026-10-20）。**

## 运行目标

把 ⑦ 产出的 notes.tex **原样**编译成 notes.pdf：

- 不调 API；
- 不改写、不修复、不重排；
- 只做「找引擎 → 编译 → 报错误码/日志」。

这就是「本地编译就够了，格式和内容相较于 tex 没有任何的转化」的字面实现。

## 输入 / 输出

| | |
|---|---|
| 输入 | `<V>/notes.tex`（或显式给的任意 .tex） |
| 输出 | `<V>/build/notes.pdf`（默认；可用 `--outdir` 改） |
| 输出 | `<V>/build/notes.log`（默认保留，`--no-logs` 可关） |

## 怎么跑

```bash
source ~/ChallengeCup/env.sh
cd ~/ChallengeCup/Lecture2Tex

# 传工作目录：默认找 <V>/notes.tex
$PY steps/08_text_to_pdf/text_to_pdf.py data/1

# 传具体文件
$PY steps/08_text_to_pdf/text_to_pdf.py data/1/notes.tex

# 自定义输出目录 / 引擎
$PY steps/08_text_to_pdf/text_to_pdf.py data/1 --outdir data/1/build --engine ~/bin/tectonic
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
- **本步不会尝试修 TeX**。要修排版/公式，回 ⑦ 或 ⑤。

## 为什么单独一步

- ⑦ 可以在没有 TeX 的机器上跑（只调 API + 写文本）；
- ⑧ 可以在不联网的机器上跑（只编译）；
- 出问题时能一眼分清是「内容/格式生成错了」还是「编译环境坏了」。
