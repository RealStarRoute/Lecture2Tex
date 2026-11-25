# -*- coding: utf-8 -*-
"""上传目录的简单清理：只删除长时间未完成的临时分块/半截文件。"""
from __future__ import annotations

import os
import time
from pathlib import Path

STALE_SECONDS = 24 * 3600


def cleanup_stale_uploads(dest_dir: Path, max_age: float = STALE_SECONDS) -> int:
    if not dest_dir.is_dir():
        return 0
    cutoff = time.time() - max_age
    removed = 0
    for p in dest_dir.iterdir():
        if not (p.name.startswith(".upload-") or p.name.startswith(".chunk-")):
            continue
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                removed += 1
        except OSError:
            pass
    return removed
