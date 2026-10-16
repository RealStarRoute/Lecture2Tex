# ⑥ assemble — 根据时间戳嵌入非文本图形资源（未实现，占位）

> 2026-10-16 步骤重排：本目录由「OCR/ASR 调优」改为
> **⑥ 根据时间戳嵌入非文本图形资源**。旧调优说明归档在
> `archive/tuneOcrAsr_README.md`。

状态：**未实现**。`run.sh` 第 6 步打印占位提示后跳过，流水线不受影响。

职责：把 `04_pictures` 筛出的最终图形（`<V>/pictures.json` + `<V>/pictures/`
真图，经 `--prune` 后目录里只有真图和一份 manifest）按时间戳对齐到
notes.tex 的片段窗；无时间映射时附文末「板书图（未定位到片段）」节。

入口约定（实现时沿用）：`steps/06_assemble/assemble_figures.py <workdir>`

上一版实现（`emit_figures.py`，git 历史 208d754，实现 ⑥ 时直接参考）的教训：

- `extract_pictures.py` 的 `t_picked=None` 且第 1 步不持久化
  board_state→时间映射，内联对齐跑不到——图全部附文末；
- 插入须挂在 `build_tex` 之后、tectonic 之前（notes.tex 先存在）；
- 插入块要幂等：`% >>> FIG <fid> ... % <<< FIG <fid>` 标记，重跑只替换不重复。
