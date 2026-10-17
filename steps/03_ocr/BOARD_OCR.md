# Whole-board OCR

`board_ocr.py` is the entry point for complete blackboard images. It treats a
large mathematical expression as the unit of recognition. The old
`ocr_lines.py` pipeline is independent and is not required here.

## Pipeline overview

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
separate `--spotting-max-new-tokens` limit (1024 by default); formula regions
use `--max-new-tokens` (2048 by default).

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
to disable) recursively bisects any group larger than 35% of the board by the
largest member-center gap — preferring the column gutter over line gaps —
until every piece is under 22% of the board. Split pieces keep their member
provenance (`parent`, `members`) and inherit the spotting text hints.

## Quality evaluation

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

## Measured results (data/test/big_math_object, 4 boards)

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

