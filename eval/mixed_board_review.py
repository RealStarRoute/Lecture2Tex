"""将独立人工时间标注与 boards / fuse 结果对照。仅供离线评测，不被采集器导入。"""
import argparse
import base64
import json
import re
from html import escape
from pathlib import Path


def labels(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        m = re.search(r"(\d+)min(?:(\d+)s)?", line)
        if m:
            yield int(m[1])*60 + int(m[2] or 0), line.strip()


def report(root, annotations, output, end):
    boards = json.loads((root/"boards.json").read_text())["boards"]
    blocks = [b for sec in json.loads((root/"fuse.json").read_text())["sections"]
              for b in sec["blocks"]]
    rows = [b for b in boards if b.get("cause")=="mixed_delta"]
    marks = list(labels(annotations))
    notes = []
    hits = 0
    used = set()
    def image(name):
        path = (root/name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            return ""
        data = base64.b64encode(path.read_bytes()).decode()
        return f'<img alt="现场画面" src="data:image/png;base64,{data}">'
    def clock(t):
        t = round(t)
        return f"{t//60:02d}:{t%60:02d}"
    def card(row):
        name = row["image"]
        used.add(name)
        evidence = [b for b in blocks if b.get("board")==name]
        roles = {h.get("role") for b in evidence for h in (b.get("teaching") or {}).values()}
        tags = {"emphasis_candidate":"重点候选","derivation":"补充推导","question":"课堂提问",
                "supplement":"补充内容","spelling":"术语写法"}
        tags = " · ".join(sorted(tags.get(k,k) for k in roles if k)) or "未形成独立文字块"
        if any(b.get("kind")=="figure" for b in evidence):
            tags += " · 已附原图"
        raw = root/"board_ocr"/(Path(name).stem+".board_ocr.json")
        text = " ".join(str(r.get("text") or "") for r in json.loads(raw.read_text())["regions"]) if raw.exists() else ""
        return f'<article><b>{clock(row["t_start"])} – {clock(row["t_done"])}</b>　{escape(tags)}{image(name)}<details><summary>查看 OCR 原文（未校正）</summary><pre>{escape(text)}</pre></details></article>'
    for i,(t,label) in enumerate(marks):
        transition = "收回" in label or "切换双黑板" in label
        start,stop = t-15,min(t+90,marks[i+1][0]-15 if i+1<len(marks) else end)
        group = [r for r in rows if start<=r["t_start"]<stop]
        if not transition:
            hits += bool(group)
        section = f'<section><h2>{clock(t)}　{"转场检查" if transition else "书写事件"}</h2><p>{escape(label)}</p>'
        if transition:
            section += f"<p>转场后至 {clock(end)}，同屏增量分支新增 {sum(t<=r['t_start']<end for r in rows)} 个片段。</p>"
        else:
            slides = list(dict.fromkeys(r.get("slide") for r in group if r.get("slide")))
            section += '<details><summary>同屏投影截图</summary><div class="grid">' + ''.join(image(s) for s in slides)+'</div></details>'
            section += '<div class="grid">'+(''.join(card(r) for r in group) or "未命中")+'</div>'
        notes.append(section+"</section>")
    remaining = [card(r) for r in rows if r["image"] not in used]
    if remaining:
        notes.append('<section><h2>标注窗口外的片段</h2><div class="grid">'+''.join(remaining)+'</div></section>')
    total = sum("收回" not in s and "切换双黑板" not in s for t,s in marks)
    header = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>混合授课 · 板书对照</title><style>
    body{{background:#f4f4ed;color:#193330;font:16px/1.7 system-ui;margin:4% auto;width:min(94%,1080px)}}
    section{{border-top:1px solid #97aaa5;padding:18px 0}}article{{background:white;padding:16px;border-radius:10px}}
    h1{{line-height:1.3}}h2,b,summary{{color:#11675d}}summary{{cursor:pointer}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
    img{{display:block;max-width:100%;max-height:265px;margin:12px auto}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:16px;margin:15px 0}}
    </style><header>LECTURE2TEX　/　线性代数 A　·　09.07</header><h1>同屏板书与人工标注对照</h1>
    <p>书写时段命中 <b>{hits} / {total}</b>　　局部截图 <b>{len(rows)}</b>　　观察截止 <b>{clock(end)}</b></p>
    <p>逐秒扫描，按每条标注前 15 秒到后 90 秒内有无局部候选计数。重叠窗口在下一条标注前 15 秒截断。命中只代表时间接近。请对照截图判断内容，不能据此推算文字准确率。标注仅用于核对，本课也用于调试。</p>
    <p>已知误读包括坐标变换中的分式、下标、箭头和图形。展开可查看本地模型原始输出。截图时间是系统选取的观察区间，可能晚于落笔。此页含课堂画面，仅供本地核对。</p>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(header+"".join(notes)+"</html>",encoding="utf-8")
    print(hits,total,len(rows),len(remaining),output)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("workdir",type=Path)
    ap.add_argument("labels",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--end",type=float,required=True)
    args=ap.parse_args()
    report(args.workdir,args.labels,args.output,args.end)
