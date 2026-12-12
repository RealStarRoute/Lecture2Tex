"""客户端和质量评分卡共用的讲义 PDF 路径解析。"""
import re
from pathlib import Path

_DATE_PDF_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:_\d+)?$")


def find_notes_pdf(work: Path) -> Path | None:
    """查找 work/build/ 下按日期命名的讲义 PDF，向下兼容 build/notes.pdf。"""
    build_dir = work / "build"
    if build_dir.is_dir():
        hints = [work.name]
        if work.name in ("_audio_notes", "audio-only") and work.parent != work:
            hints.append(work.parent.name)
        for h in hints:
            if _DATE_PDF_RE.match(h):
                cand = build_dir / f"{h}.pdf"
                if cand.is_file():
                    return cand
        date_pdfs = [
            p for p in build_dir.glob("*.pdf")
            if p.is_file() and _DATE_PDF_RE.match(p.stem)
        ]
        if date_pdfs:
            date_pdfs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return date_pdfs[0]
        legacy = build_dir / "notes.pdf"
        if legacy.is_file():
            return legacy
    root_legacy = work / "notes.pdf"
    if root_legacy.is_file():
        return root_legacy
    return None
