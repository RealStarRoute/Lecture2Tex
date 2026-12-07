#!/usr/bin/env bash
# 一键运行 Lecture2Tex 全链路单元测试（DAG / 01–07 + 06b / client）与脚本语法检查。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$HOME/venvs/scinote/bin/python}"
[[ -x "$PY" ]] || PY="$(command -v python3)"

echo "=== bash syntax check ==="
bash -n run.sh
bash -n eval/run_all_tests.sh
bash -n deploy/deploy_cloud.sh
echo "OK"

run_suite() {
  local name="$1" start="$2" top="$3"
  echo "=== $name ==="
  "$PY" -m unittest discover -s "$start" -p 'test_*.py' -t "$top"
}

echo "=== pipeline_dag ==="
"$PY" -m unittest test_pipeline_dag

run_suite "01_wholeboard_capture" "steps/01_wholeboard_capture" "steps/01_wholeboard_capture"
run_suite "02_asr" "steps/02_asr" "steps/02_asr"
run_suite "03_ocr" "steps/03_ocr" "steps/03_ocr"
run_suite "04_pictures" "steps/04_pictures" "steps/04_pictures"
run_suite "05_refine" "steps/05_refine/tests" "steps/05_refine/tests"
run_suite "06_json_to_tex" "steps/06_json_to_tex" "steps/06_json_to_tex"

echo "=== 06b_content_review ==="
"$PY" -m unittest discover -s "steps/06b_content_review/tests" -p 'test_core.py' -t "steps/06b_content_review/tests"
"$PY" -m unittest discover -s "steps/06b_content_review/tests" -p 'test_local_patch.py' -t "steps/06b_content_review/tests"
"$PY" -m unittest discover -s "steps/06b_content_review/tests" -p 'test_pipeline.py' -t "steps/06b_content_review/tests"
"$PY" -m unittest discover -s "steps/06b_content_review/tests" -p 'test_sympy_check.py' -t "steps/06b_content_review/tests"
if command -v tectonic >/dev/null 2>&1 || [[ -x "$HOME/bin/tectonic" ]]; then
  "$PY" -m unittest discover -s "steps/06b_content_review/tests" -p 'test_run_sh.py' -t "steps/06b_content_review/tests"
else
  echo "  [skip] 06b_content_review/tests/test_run_sh.py（未检测到 tectonic）"
fi

run_suite "07_tex_to_pdf" "steps/07_tex_to_pdf/tests" "steps/07_tex_to_pdf/tests"

echo "=== client ==="
(cd client && "$PY" -m unittest \
  tests.test_auth \
  tests.test_exam_extract \
  tests.test_integration \
  tests.test_knowledge_generate \
  tests.test_practice \
  tests.test_qa_and_hub \
  tests.test_queue \
  tests.test_reader \
  tests.test_readonly \
  tests.test_review \
  tests.test_routes_sse \
  tests.test_usage \
  tests.test_vault \
  tests.test_browser_queue \
  tests.test_browser_review)

echo "✅ 全部核心测试套件通过"
