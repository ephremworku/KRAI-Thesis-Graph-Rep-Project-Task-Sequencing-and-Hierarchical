"""Minimal Markdown -> DOCX converter for REPORT.md.

Handles: #/##/### headings, paragraphs, '- ' bullet lists, '|' tables,
horizontal rules, and **bold** inline spans. Good enough for this report.

Usage:  python tools/md_to_docx.py REPORT.md REPORT.docx
"""
import re
import sys

from docx import Document
from docx.shared import Pt


def add_runs(paragraph, text: str) -> None:
    """Add text to a paragraph, rendering **bold** spans."""
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        run = paragraph.add_run(part)
        if i % 2 == 1:  # odd parts are the bold captures
            run.bold = True


def convert(md_path: str, docx_path: str) -> None:
    with open(md_path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    i = 0
    table_buffer: list[list[str]] = []

    def flush_table() -> None:
        nonlocal table_buffer
        if not table_buffer:
            return
        rows = [r for r in table_buffer if not re.match(r"^\s*\|?[\s:|-]+\|?\s*$", r)]
        cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
        if cells:
            t = doc.add_table(rows=len(cells), cols=len(cells[0]))
            t.style = "Light Grid Accent 1"
            for ri, row in enumerate(cells):
                for ci, val in enumerate(row):
                    if ci < len(t.rows[ri].cells):
                        cell = t.rows[ri].cells[ci]
                        cell.paragraphs[0].clear()
                        add_runs(cell.paragraphs[0], val)
                        if ri == 0:
                            for run in cell.paragraphs[0].runs:
                                run.bold = True
        doc.add_paragraph()
        table_buffer = []

    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("|"):
            table_buffer.append(line)
            i += 1
            continue
        else:
            flush_table()

        if not line.strip():
            i += 1
            continue
        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=1)
        elif line.strip() in ("---", "***", "___"):
            doc.add_paragraph().add_run("_" * 40)
        elif line.lstrip().startswith(("- ", "* ")):
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, line.lstrip()[2:])
        elif re.match(r"^\d+\.\s", line.strip()):
            p = doc.add_paragraph(style="List Number")
            add_runs(p, re.sub(r"^\d+\.\s", "", line.strip()))
        else:
            p = doc.add_paragraph()
            add_runs(p, line)
        i += 1

    flush_table()
    doc.save(docx_path)
    print(f"Wrote {docx_path}")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "REPORT.md"
    dst = sys.argv[2] if len(sys.argv) > 2 else "REPORT.docx"
    convert(src, dst)
