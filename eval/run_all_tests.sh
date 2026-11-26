#!/usr/bin/env bash
# 一键运行 Lecture2Tex 全链路单元测试（01 / 04 / 05 / 06 / 07 / webui）与脚本语法检查。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$HOME/venvs/scinote/bin/python}"
[[ -x "$PY" ]] || PY="$(command -v python3)"

echo "=== bash -n run.sh ==="
bash -n run.sh && echo "OK"

run_suite() {
  local name="$1" start="$2" top="$3"
  echo "=== $name ==="
  "$PY" -m unittest discover -s "$start" -p 'test_*.py' -t "$top"
}

echo "=== pipeline_dag ==="
"$PY" -m unittest test_pipeline_dag

run_suite "01_wholeboard_capture" "steps/01_wholeboard_capture" "steps/01_wholeboard_capture"
run_suite "03_ocr" "steps/03_ocr" "steps/03_ocr"
run_suite "04_pictures" "steps/04_pictures" "steps/04_pictures"
run_suite "05_refine" "steps/05_refine/tests" "steps/05_refine/tests"
run_suite "06_json_to_tex" "steps/06_json_to_tex" "steps/06_json_to_tex"
run_suite "07_tex_to_pdf" "steps/07_tex_to_pdf/tests" "steps/07_tex_to_pdf/tests"

echo "=== client (queue + integration + reader + vault) ==="
(cd client && "$PY" -m unittest tests.test_queue tests.test_integration tests.test_reader tests.test_vault tests.test_qa_and_hub)

echo "✅ 全部核心测试套件通过"
