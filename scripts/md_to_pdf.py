#!/usr/bin/env python3
"""md_to_pdf.py — 把 Markdown 报告渲染成 PDF（中文 + 表格 + 本地图片）。

本机没有 pandoc / wkhtmltopdf / LibreOffice，用 Python `markdown` 转 HTML，
再用 Microsoft Edge 的 headless `--print-to-pdf` 打印。

用法：
    .venv\\Scripts\\python.exe scripts/md_to_pdf.py 报告.md [-o 报告.pdf]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

import markdown

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

CSS = """
@page { size: A4; margin: 15mm 13mm 16mm 13mm; }
* { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  font-family: "Microsoft YaHei", "微软雅黑", "Segoe UI", "PingFang SC", sans-serif;
  font-size: 10.5pt; line-height: 1.65; color: #1a1a1a; margin: 0;
}
h1 { font-size: 17pt; border-bottom: 2.5px solid #2c5f8d; padding-bottom: 6px;
     margin: 0 0 14px 0; color: #1a3d5c; }
h2 { font-size: 14pt; border-bottom: 1px solid #c8d6e2; padding-bottom: 4px;
     margin: 20px 0 9px 0; color: #1a3d5c; page-break-after: avoid; }
h3 { font-size: 12pt; margin: 15px 0 6px 0; color: #24506f; page-break-after: avoid; }
h4 { font-size: 11pt; margin: 12px 0 5px 0; color: #24506f; page-break-after: avoid; }
p { margin: 6px 0; }
ul, ol { margin: 6px 0; padding-left: 22px; }
li { margin: 3px 0; }
table { border-collapse: collapse; width: 100%; margin: 9px 0; font-size: 9.5pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #b9c8d6; padding: 4px 7px; text-align: left;
         vertical-align: top; }
th { background: #e8eff6; font-weight: 600; }
tr:nth-child(even) td { background: #fafcfe; }
code { background: #f2f4f7; padding: 1px 4px; border-radius: 3px;
       font-family: Consolas, "Courier New", monospace; font-size: 9.5pt; }
pre { background: #f6f8fa; border: 1px solid #dde3ea; border-radius: 4px;
      padding: 8px 10px; overflow-x: auto; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 9pt; line-height: 1.5; }
blockquote { margin: 9px 0; padding: 7px 12px; background: #fff8e6;
             border-left: 4px solid #e0a800; page-break-inside: avoid; }
blockquote p { margin: 4px 0; }
blockquote table { background: #fff; }
img { max-width: 100%; height: auto; display: block; margin: 8px auto;
      page-break-inside: avoid; }
hr { border: none; border-top: 1px solid #d5dde5; margin: 16px 0; }
strong { color: #000; }
"""

HTML_TMPL = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>{title}</title><style>{css}</style></head>
<body>{body}</body></html>"""


def find_edge() -> str:
    for p in EDGE_CANDIDATES:
        if pathlib.Path(p).is_file():
            return p
    raise SystemExit("[md_to_pdf] 找不到 msedge.exe")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("md", type=pathlib.Path)
    ap.add_argument("-o", "--out", type=pathlib.Path, default=None)
    ap.add_argument("--keep-html", action="store_true", help="保留中间 HTML")
    args = ap.parse_args()

    md_path = args.md.resolve()
    if not md_path.is_file():
        raise SystemExit(f"[md_to_pdf] 找不到 {md_path}")
    out = (args.out or md_path.with_suffix(".pdf")).resolve()
    base = md_path.parent

    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list", "md_in_html"],
    )

    # 本地图片 -> 绝对 file:/// URI，避免依赖 HTML 所在位置
    def _abs(m: re.Match) -> str:
        src = m.group(1)
        if re.match(r"^[a-z]+://", src) or src.startswith("data:"):
            return m.group(0)
        p = (base / src).resolve()
        return f'src="{p.as_uri()}"' if p.is_file() else m.group(0)

    body, n_img = re.subn(r'src="([^"]+)"', _abs, body)

    html = HTML_TMPL.format(title=md_path.stem, css=CSS, body=body)
    html_path = md_path.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")

    edge = find_edge()
    with tempfile.TemporaryDirectory() as udd:
        cmd = [
            edge, "--headless", "--disable-gpu", "--no-first-run",
            "--no-pdf-header-footer", "--virtual-time-budget=8000",
            f"--user-data-dir={udd}",
            f"--print-to-pdf={out}", html_path.as_uri(),
        ]
        r = subprocess.run(cmd, capture_output=True, timeout=180)
    if not out.is_file():
        # Edge 在 Windows 上按本地代码页输出，用 errors='replace' 避免解码异常掩盖真实错误
        sys.stderr.write(r.stdout.decode("utf-8", "replace")[-2000:])
        sys.stderr.write(r.stderr.decode("utf-8", "replace")[-2000:])
        raise SystemExit("[md_to_pdf] Edge 未生成 PDF")

    data = out.read_bytes()
    pages = data.count(b"/Type /Page") - data.count(b"/Type /Pages")
    print(f"[md_to_pdf] {md_path.name} -> {out.name}")
    print(f"[md_to_pdf] 图片 {n_img} 张 | PDF {len(data)/1024:.0f} KB | 约 {max(pages,1)} 页")
    if not args.keep_html:
        html_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
