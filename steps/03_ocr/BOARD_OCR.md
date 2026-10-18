# Whole-board OCR

`board_ocr.py` is the entry point for complete blackboard images. It treats a
large mathematical expression as the unit of recognition. The old
`ocr_lines.py` pipeline is independent and is not required here.

## Pipeline overview

The production path is now one complete-board request per image:

```text
whole board image → OpenAI-compatible API (default)
                  → --OCRlocal: local PaddleOCR-VL
```

`tiles`, `hybrid`, and `spotting` remain diagnostic or detail-first modes.
They are not used by the default `run.sh` path.

```
image ─ spotting（元素框 + 文字提示）
      ├ group_nearby_regions（按列重叠/同行近距做连通分组）
      ├ split_oversized_groups（整板式巨组按成员间隙递归二分）
      └ 逐区域 recognize：
           formula（原图）→ 失败则 formula（CLAHE 增强）
           → 与 ocr 竞争（仅当分数低）
           └ repair_latex（array 列宽修复）+ 诊断打分
```

## First check: region coverage

Run this before loading the 0.9B parameter model:

```bash
python steps/03_ocr/board_ocr.py data/test/big_math_object \
  --dry-run --outdir data/test/big_math_object/board_ocr_dry \
  --save-crops
```

For every image the command writes:

* `<name>.regions.png` — the large overlapping regions drawn on the board;
* `<name>.board_ocr.json` — the region coordinates and provenance;
* `<name>.crops/` — optional crops for visual inspection.

The default tile layout contains the complete board plus overlapping wide
regions. The overlap keeps a matrix, determinant, or equation system intact
when it is close to a tile boundary.

## Recognition

With the Linux environment that contains PyTorch and the local model cache:

```bash
python steps/03_ocr/board_ocr.py data/test/big_math_object \
  --mode hybrid --task auto --outdir data/test/big_math_object/board_ocr
```

`auto` tries the `formula` task first, retries a structurally broken result on
an enhanced crop, and only then lets ordinary `ocr` compete. Recognition is
sequential to keep output deterministic and GPU memory bounded.

The JSON output has one record per large region:

```json
{
  "schema_version": 1,
  "image": "1.png",
  "regions": [
    {
      "id": "r001",
      "bbox": [0, 0, 1276, 427],
      "kind": "matrix",
      "task": "formula",
      "text": "...",
      "latex": "...",
      "diagnostics": {
        "balanced": true,
        "truncated": false
      },
      "needs_review": false
    }
  ]
}
```

## Spotting mode

PaddleOCR-VL can emit normalized `<|LOC_n|>` coordinates with its spotting
task. The parser is intentionally tolerant and falls back to tiles if no
valid coordinate groups are returned:

```bash
python steps/03_ocr/board_ocr.py data/test/big_math_object \
  --mode hybrid --task auto
```

Hybrid mode keeps one full-board context crop because spotting may split the
elements of a matrix or equation system. The raw spotting output is retained
in the JSON for debugging.

For iteration, a saved spotting response can be reused without spending model
time on detection again:

```bash
python steps/03_ocr/board_ocr.py data/test/big_math_object/1.png \
  --mode spotting --spotting-raw spotting.txt --task formula
```

`--detect-only` runs spotting and writes boxes without recognition. Use
`--no-full` when measuring only the overlapping crops. The spotting pass has a
separate `--spotting-max-new-tokens` limit (768 by default); formula regions
use `--max-new-tokens` (2048 by default).

区域识别支持两个后端：`--ocr-backend local` 使用本地 PaddleOCR-VL，
`--ocr-backend api` 使用 `api_config.json` 配置的 OpenAI 兼容视觉接口。
全链路 `run.sh` 默认使用 `--OCRapi` + `--mode whole`，每张整板只发送一次
API；`--OCRlocal` 可切换为本地整图识别。需要细节优先时，才显式使用
`--mode tiles`；`spotting`/`hybrid` 会额外加载本地 spotting 模型。
Wide, short video boards keep their native spotting resolution; only small
near-square crops are upscaled. This avoids multiplying the spotting tensor
by four on every board.

## What is validated

The postprocessor checks balanced braces, brackets, parentheses and LaTeX
environments, and flags truncated output. It also classifies common structures
(`matrix`, `determinant`, `linear_system`, `piecewise_function`) from the
recognized text. These checks are conservative: a record marked
`needs_review` is retained rather than silently discarded.

Two further failure classes are detected and repaired:

* **Repetition breakdown** — the model sometimes degenerates on oversized
  regions (`\cdots\cdots\cdots` × 24). `_REPEAT_RE` flags any macro repeated
  6+ times consecutively; such results are marked `repetition` in diagnostics,
  penalized in candidate scoring, and force both the enhanced retry and
  `needs_review`.
* **Narrow array specs** — the model often writes `\begin{array}{cc}` with
  3–4 `&` per row (XeTeX "Extra alignment tab"). `repair_latex` widens the
  column spec to match the top-level `&` count per row, recursing into
  nested environments; the repair runs on every candidate before scoring.

## Splitting oversized groups

Prose-style boards (Chinese narration plus chained equations) link into a
single whole-board group. The model cannot read such a region in one pass and
repetition-breaks. `split_oversized_groups` (default on, `--no-split-oversized`
to disable) only bisects a near-full-board group (over 60%) by a clean
member-center gap, balancing the resulting child boxes so an internal
equation gutter is not mistaken for a board-level split. It keeps half-board
formula chains intact. Split pieces keep their member
provenance (`parent`, `members`) and inherit the spotting text hints.

The splitter now only breaks groups covering more than 60% of the board and
keeps a larger lower margin around each grouped spotting box. This preserves
continuous half-board derivations and faint determinant continuation rows.

## Quality evaluation

Current boundary regression on the four human-reviewed boards produces
`3/3/2/2` grouped regions for `1/2/3/4`. The lower margins retain the two
determinant bottoms in `1.png`, the lower continuation of the second block in
`2.png`, the complete left derivation in `3.png`, and the complete lower-left
derivation in `4.png`.

Two companion scripts close the loop (no model load needed):

```bash
# spotting 框覆盖核对：有墨无框 = 漏检
python steps/03_ocr/board_coverage.py data/test/big_math_object \
  data/test/big_math_object/run_v1

# LaTeX 编译评测：tectonic 渲染每条公式，与手写 crop 并排出对照图
python steps/03_ocr/board_eval.py data/test/big_math_object/run_v1
```

`board_eval.py` writes `<outdir>_review/` with `*_pair.png` side-by-side
images and a `summary.md` table (balanced / truncated / compile per region).
If `tectonic` is not on `PATH`, pass its executable explicitly, for example
`--tectonic /home/lenovo/bin/tectonic` inside WSL, or set the `TECTONIC`
environment variable. A missing executable now produces a short actionable
error instead of aborting with a Python traceback.

## Historical model quality (previous cached run)

Three iterations over the same cached spotting data (v1 baseline → v2 split
+ column repair → v3 delimiter/CJK repair):

| metric | v1 | v3 |
|---|---|---|
| regions | 11 (2 whole-board monsters) | 18 (all ≤ 24% of board) |
| tectonic compile | 5/9 | **18/18** |
| balanced braces | 7/9 | **18/18** (literal `\{` no longer miscounted) |
| truncated | 0/9 | 0/18 |
| spotting coverage (ink missed) | 0 | 0 |
| `needs_review` | 3 | **0** |

Remaining content-level errors are model-side chalk misreads (e.g. 不妨设 →
不预设, 线性表出 → 线性走出) and are visible in the review pairs; they need
the 05_refine OCR × ASR cross-validation pass, not post-processing.

