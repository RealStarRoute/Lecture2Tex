# ⑥ assemble — 按时间戳把图形资源并进 fuse.json（已实现）

> 2026-10-16 步骤重排：本目录由「OCR/ASR 调优」改为
> **⑥ 根据时间戳嵌入非文本图形资源**。旧调优说明归档在
> `archive/tuneOcrAsr_README.md`。

状态：**已实现**（2026-10-19）。入口 `assemble_figures.py`，`run.sh` 在 ④.5 互证之后
自动调用（有 `pictures.json` 才做；纯公式板是 no-op）。实现方式与旧方案不同：
**不碰 .tex**，而是把图作为 `kind: "figure"` 的块按时间戳插进 `fuse.json`，
档1 渲染 `\includegraphics`、档2 原样保留——两端都自然消费，不需要
`% >>> FIG` 幂等标记。

职责：把 `04_pictures` 筛出的最终图形（`<V>/pictures.json` + `<V>/pictures/`
真图，经 `--prune` 后目录里只有真图和一份 manifest）按时间戳对齐到
notes.tex 的片段窗；无时间映射时附文末「板书图（未定位到片段）」节。

入口约定（实现时沿用）：`steps/06_assemble/assemble_figures.py <workdir>`

上一版实现（`emit_figures.py`，git 历史 208d754，实现 ⑥ 时直接参考）的教训：

- `extract_pictures.py` 的 `t_picked=None` 且第 1 步不持久化
  board_state→时间映射，内联对齐跑不到——图全部附文末；
- 插入须挂在 `build_tex` 之后、tectonic 之前（notes.tex 先存在）；
- 插入块要幂等：`% >>> FIG <fid> ... % <<< FIG <fid>` 标记，重跑只替换不重复。

## 实现说明（2026-10-19）

```
python steps/06_assemble/assemble_figures.py <工作目录> [--dry-run]
```
- 时间按可信度取：`t_picked` → `t_first` → `source_image` 去 `boards.json`
  查该板的 `t_done`（现行 04 的图都带 `source_image`，所以这条是主力）；
  都没有 → 进「板书图（未定位到片段）」附录节（不静默丢）。
- 插块：`{kind: "figure", image: "pictures/fig_XXXX.png", t, t_span,
  time_quality, board, bbox, text: 图注}`，按时间排进该节的块序列。
- **幂等**：每次先摘掉已有的 figure 块再重插，重复跑不会叠加
  （`meta.assemble.removed_previous` 记录摘掉几个）。
- 下游：`07_tier1_tex` 用 `\includegraphics` 排版（需 `graphicx`，已加）；
  `08_tier2_llm` **不把图交给模型改写**，在节末确定性排出来，保证路径不被改错。
- 回归：`steps/06_assemble/tests/test_assemble.py`（4 条：按板时间归节 / 时间轴
  有序 / 幂等 / 没有 pictures.json 时 no-op）。
