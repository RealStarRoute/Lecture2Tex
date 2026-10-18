#!/usr/bin/env python3
r"""⑤ 的正式入口：``python steps/05_refine/tune_ocr_asr.py <workdir>``.

实现放在 ``fuse.py`` / ``ingest.py`` / ``align.py`` / ``llm.py``。这个文件只做
入口转发，保证上游 README 的入口约定不变。
"""
from fuse import main

if __name__ == "__main__":
    raise SystemExit(main())
