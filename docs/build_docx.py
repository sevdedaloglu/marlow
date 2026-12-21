"""Turn docs/REPORT.md into a Word file. One-off formatter for this report."""

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
lines = (ROOT / "REPORT.md").read_text(encoding="utf-8").splitlines()

doc = Document()
section = doc.sections[0]
section.top_margin = Cm(1.8)
section.bottom_margin = Cm(1.8)
section.left_margin = Cm(1.9)
section.right_margin = Cm(1.9)
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")


def add_runs(paragraph, text, size=11, bold=False, italic=False, color=None):
    pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            run = paragraph.add_run(text[pos : match.start()])
            run.bold = bold
            run.italic = italic
            run.font.size = Pt(size)
            run.font.name = "Calibri"
            if color:
                run.font.color.rgb = color
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
            run.italic = italic
        else:
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.italic = italic
        run.font.size = Pt(size if token.startswith("**") else size - 1)
        if token.startswith("**"):
            run.font.name = "Calibri"
        if color:
            run.font.color.rgb = color
        pos = match.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        run.bold = bold
        run.italic = italic
        run.font.size = Pt(size)
        run.font.name = "Calibri"
        if color:
            run.font.color.rgb = color


def shade_header(cell):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    shd = tc_pr.makeelement(qn("w:shd"), {qn("w:fill"): "1F4E79", qn("w:val"): "clear"})
    tc_pr.append(shd)


def add_table(rows):
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            if r == 0:
                add_runs(paragraph, value, size=10, bold=True, color=RGBColor(255, 255, 255))
                shade_header(cell)
            else:
                add_runs(paragraph, value, size=10)
    doc.add_paragraph()


i = 0
while i < len(lines):
    line = lines[i]
    if not line.strip():
        i += 1
        continue
    image_match = re.match(r"!\[(.*)]\((.*)\)", line.strip())
    if image_match:
        picture = ROOT / image_match.group(2)
        doc.add_picture(str(picture), width=Cm(15.6))
        caption = doc.add_paragraph()
        caption.paragraph_format.space_after = Pt(12)
        add_runs(caption, image_match.group(1), size=10, italic=True, color=RGBColor(0x44, 0x44, 0x44))
        i += 1
        continue
    if line.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            cells = [cell.strip() for cell in lines[i].strip().strip("|").split("|")]
            if not all(set(cell) <= set("-: ") for cell in cells):
                rows.append(cells)
            i += 1
        add_table(rows)
        continue
    if line.startswith("# "):
        doc.add_heading(line[2:].strip(), level=0)
        i += 1
        continue
    if line.startswith("## "):
        doc.add_heading(line[3:].strip(), level=1)
        i += 1
        continue
    if line.startswith("### "):
        doc.add_heading(line[4:].strip(), level=2)
        i += 1
        continue
    if line.startswith("> "):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(1)
        paragraph.paragraph_format.space_after = Pt(8)
        add_runs(paragraph, line[2:].strip(), italic=True)
        i += 1
        continue
    if line.startswith("- "):
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(4)
        add_runs(paragraph, line[2:].strip())
        i += 1
        continue
    chunk = [line.strip()]
    i += 1
    while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "-", ">", "!")):
        chunk.append(lines[i].strip())
        i += 1
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_runs(paragraph, " ".join(chunk))

out_repo = ROOT / "REPORT.docx"
out_downloads = Path(r"C:\Users\Sevde\Downloads\Marlow_Report.docx")
doc.save(out_repo)
doc.save(out_downloads)
print(out_repo)
print(out_downloads)
