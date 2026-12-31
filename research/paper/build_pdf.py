"""Build the private research manuscript as a typeset PDF."""

from html import escape
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "pdf" / "aurelian-research.pdf"


def inline(value):
    value = escape(value)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    return re.sub(r"(https://\S+)", lambda m: '<link href="' + m[1] + '">' + m[1] + "</link>", value)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    body = ParagraphStyle("ResearchBody", fontName="Times-Roman", fontSize=10.2, leading=13.4,
                          spaceAfter=8, textColor=colors.HexColor("#243138"), alignment=TA_LEFT,
                          allowWidows=0, allowOrphans=0)
    heading = ParagraphStyle("ResearchHeading", parent=body, fontName="Helvetica-Bold", fontSize=13,
                             leading=17, spaceBefore=13, spaceAfter=7, keepWithNext=True)
    title = ParagraphStyle("ResearchTitle", parent=heading, fontSize=32, leading=36, spaceBefore=12)
    subtitle = ParagraphStyle("ResearchSubtitle", parent=heading, fontName="Times-Roman", fontSize=20, leading=24)
    small = ParagraphStyle("ResearchSmall", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#52616a"))
    cell = ParagraphStyle("ResearchCell", parent=body, fontName="Helvetica", fontSize=8, leading=10, spaceAfter=0)
    story = []
    lines = (ROOT / "manuscript.md").read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            if line[level:].strip() == "References":
                story.append(PageBreak())
            style = title if level == 1 else subtitle if level == 2 else heading
            story.append(Paragraph(inline(line[level:].strip()), style))
        elif line.startswith("!["):
            match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
            caption, path = match.groups()
            image_path = ROOT / path
            w, h = ImageReader(str(image_path)).getSize()
            scale = min(475/w, 245/h)
            story.append(Spacer(1, 7))
            story.append(Image(str(image_path), width=w*scale, height=h*scale))
            story.append(Paragraph(inline(caption), small))
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                parts = [s.strip() for s in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[-: ]+", s) for s in parts):
                    rows.append([Paragraph(inline(s), cell) for s in parts])
                i += 1
            widths = [190] + [(475-190)/(len(rows[0])-1)]*(len(rows[0])-1)
            table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e1ece8")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, 0), .7, colors.HexColor("#23695c")),
                ("LINEBELOW", (0, 1), (-1, -1), .25, colors.HexColor("#dbe2df")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]))
            story.extend([Spacer(1, 4), table, Spacer(1, 9)])
            continue
        else:
            paragraph = [line]
            while i+1 < len(lines) and lines[i+1].strip() and not lines[i+1].lstrip().startswith(("#", "|", "![")):
                i += 1
                paragraph.append(lines[i].strip())
            text = " ".join(paragraph)
            story.append(Paragraph(inline(text), small if re.match(r"\[\d+\]", text) else body))
        i += 1

    def page(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#23695c"))
        canvas.line(60, 805, 535, 805)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#52616a"))
        canvas.drawString(60, 817, "AURELIAN  |  PRIVATE RESEARCH DRAFT")
        canvas.drawString(60, 30, "30 December 2026  |  Evidence and release review pending")
        canvas.drawRightString(535, 30, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(OUT), pagesize=(595.28, 841.89), leftMargin=60, rightMargin=60,
                            topMargin=49, bottomMargin=50, title="Aurelian research manuscript",
                            author="Aurelian project")
    doc.build(story, onFirstPage=page, onLaterPages=page)
    print(OUT)


if __name__ == "__main__":
    main()
