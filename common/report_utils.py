"""Small ReportLab wrapper shared by both PDF reports (DRY).

Features: title page, numbered headings, paragraphs, bullet lists, captioned
DataFrame tables, captioned figures, LaTeX-style equations rendered with
matplotlib mathtext, real code snippets and page numbers in the footer.
"""
from __future__ import annotations

import inspect
import io
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak,  # noqa: E402
                                Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 2 * cm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN
BITS_BLUE = colors.HexColor("#1f3c88")


def _register_fonts() -> None:
    """Register DejaVu fonts (bundled with matplotlib) so Greek/maths glyphs render."""
    if "DejaVu" in pdfmetrics.getRegisteredFontNames():
        return
    font_dir = Path(font_manager.findfont("DejaVu Sans")).parent
    for name, file in (("DejaVu", "DejaVuSans.ttf"), ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
                       ("DejaVu-Oblique", "DejaVuSans-Oblique.ttf"),
                       ("DejaVuMono", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold",
                                  italic="DejaVu-Oblique", boldItalic="DejaVu-Bold")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName="DejaVu", fontSize=9.5,
                          leading=13.5, alignment=TA_JUSTIFY, spaceAfter=5)
    return {
        "body": body,
        "small": ParagraphStyle("small", parent=body, fontSize=7.5, leading=9.5, alignment=0),
        "cell": ParagraphStyle("cell", parent=body, fontSize=7.5, leading=9, alignment=0,
                               spaceAfter=0),
        "caption": ParagraphStyle("caption", parent=body, fontSize=8.5, alignment=TA_CENTER,
                                  textColor=colors.HexColor("#333333"), spaceBefore=3,
                                  spaceAfter=10, fontName="DejaVu-Oblique"),
        "h1": ParagraphStyle("h1", parent=body, fontName="DejaVu-Bold", fontSize=14, leading=18,
                             textColor=BITS_BLUE, spaceBefore=12, spaceAfter=6, alignment=0,
                             keepWithNext=1),
        "h2": ParagraphStyle("h2", parent=body, fontName="DejaVu-Bold", fontSize=11, leading=14,
                             textColor=BITS_BLUE, spaceBefore=8, spaceAfter=4, alignment=0,
                             keepWithNext=1),
        "title": ParagraphStyle("title", parent=body, fontName="DejaVu-Bold", fontSize=20,
                                leading=26, alignment=TA_CENTER, textColor=BITS_BLUE),
        "center": ParagraphStyle("center", parent=body, alignment=TA_CENTER, fontSize=11,
                                 leading=16),
        "code": ParagraphStyle("code", fontName="DejaVuMono", fontSize=7, leading=8.6,
                               backColor=colors.HexColor("#f4f4f4"), borderPadding=4,
                               spaceBefore=4, spaceAfter=8),
    }


def format_value(value: object, decimals: int = 2) -> str:
    """Human-friendly table formatting (thousand separators, fixed decimals)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.{decimals}f}"
    return str(value)


class ReportBuilder:
    """Accumulates flowables and writes an A4 PDF with numbered sections."""

    def __init__(self, output_pdf: Path, running_title: str):
        _register_fonts()
        self.output_pdf = Path(output_pdf)
        self.running_title = running_title
        self.styles = _styles()
        self.story: list = []
        self._section = 0
        self._subsection = 0
        self._table_no = 0
        self._figure_no = 0

    # ----------------------------------------------------------- structure
    def title_page(self, title: str, subtitle: str, details: Sequence[tuple[str, str]]) -> None:
        s = self.styles
        self.story += [Spacer(1, 3 * cm),
                       Paragraph("BIRLA INSTITUTE OF TECHNOLOGY AND SCIENCE, PILANI", s["center"]),
                       Paragraph("Work Integrated Learning Programmes Division", s["center"]),
                       Spacer(1, 1.5 * cm), Paragraph(title, s["title"]), Spacer(1, 0.5 * cm),
                       Paragraph(subtitle, s["center"]), Spacer(1, 2 * cm)]
        table = Table([[Paragraph(f"<b>{k}</b>", s["body"]), Paragraph(v, s["body"])]
                       for k, v in details], colWidths=[5 * cm, 10 * cm])
        table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                                   ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8edf7")),
                                   ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        self.story += [table, PageBreak()]

    def section(self, title: str) -> None:
        self._section += 1
        self._subsection = 0
        self.story.append(Paragraph(f"{self._section}. {title}", self.styles["h1"]))

    def subsection(self, title: str) -> None:
        self._subsection += 1
        self.story.append(Paragraph(f"{self._section}.{self._subsection} {title}",
                                    self.styles["h2"]))

    def page_break(self) -> None:
        self.story.append(PageBreak())

    # ------------------------------------------------------------- content
    def paragraph(self, text: str, style: str = "body") -> None:
        self.story.append(Paragraph(text, self.styles[style]))

    def bullets(self, items: Iterable[str]) -> None:
        self.story.append(ListFlowable(
            [ListItem(Paragraph(item, self.styles["body"]), leftIndent=12) for item in items],
            bulletType="bullet", start="•", leftIndent=12, bulletFontName="DejaVu"))

    def equation(self, latex: str, fontsize: int = 13) -> None:
        """Render a mathtext expression (without surrounding $) as a centred image."""
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${latex}$", fontsize=fontsize)
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=True)
        plt.close(fig)
        buffer.seek(0)
        width_px, height_px = ImageReader(buffer).getSize()
        buffer.seek(0)
        width, height = width_px * 72 / 300, height_px * 72 / 300
        scale = min(1.0, CONTENT_WIDTH / width)
        image = Image(buffer, width=width * scale, height=height * scale)
        image.hAlign = "CENTER"
        self.story += [Spacer(1, 2), image, Spacer(1, 6)]

    def code(self, source: str | Callable, max_lines: int = 60) -> None:
        """Insert a code snippet; functions/classes are pulled with ``inspect`` (always in sync)."""
        text = inspect.getsource(source) if callable(source) else source
        lines = text.rstrip().splitlines()
        if len(lines) > max_lines:
            lines = lines[:max_lines] + ["    ... (truncated - see source file)"]
        self.story.append(Preformatted("\n".join(lines), self.styles["code"]))

    def _keep_together(self, flowables: list) -> None:
        """Add flowables as one block, pulling in a directly preceding heading.

        ReportLab's keepWithNext does not chain into KeepTogether blocks, so a heading
        followed by a table/figure could be orphaned at the bottom of a page.
        """
        if self.story and isinstance(self.story[-1], Paragraph) and \
                self.story[-1].style.name in ("h1", "h2"):
            flowables = [self.story.pop()] + flowables
        self.story.append(KeepTogether(flowables))

    def table(self, frame: pd.DataFrame, caption: str, col_widths: Sequence[float] | None = None,
              decimals: int | dict[str, int] = 2, font_size: float = 7.5) -> None:
        """Captioned table built from a DataFrame (cells wrap automatically)."""
        self._table_no += 1
        style = ParagraphStyle("tcell", parent=self.styles["cell"], fontSize=font_size,
                               leading=font_size + 1.6)
        header_style = ParagraphStyle("thead", parent=style, fontName="DejaVu-Bold",
                                      textColor=colors.white)

        def fmt(column: str, value: object) -> str:
            d = decimals.get(column, 2) if isinstance(decimals, dict) else decimals
            return format_value(value, d)

        data = [[Paragraph(str(c), header_style) for c in frame.columns]]
        data += [[Paragraph(fmt(c, v), style) for c, v in zip(frame.columns, row)]
                 for row in frame.itertuples(index=False)]
        widths = col_widths or [CONTENT_WIDTH / len(frame.columns)] * len(frame.columns)
        table = Table(data, colWidths=widths, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BITS_BLUE),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5fb")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        caption_par = Paragraph(f"Table {self._table_no}: {caption}", self.styles["caption"])
        if len(frame) <= 25:
            self._keep_together([table, caption_par])
        else:
            self.story += [table, caption_par]

    def figure(self, path: Path, caption: str, width: float = CONTENT_WIDTH,
               max_height: float = 18 * cm) -> None:
        self._figure_no += 1
        width_px, height_px = ImageReader(str(path)).getSize()
        height = width * height_px / width_px
        if height > max_height:
            width, height = width * max_height / height, max_height
        image = Image(str(path), width=width, height=height)
        self._keep_together([image, Paragraph(f"Figure {self._figure_no}: {caption}",
                                              self.styles["caption"])])

    # --------------------------------------------------------------- output
    def _footer(self, canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("DejaVu", 7.5)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(MARGIN, 1.1 * cm, self.running_title)
        canvas.drawRightString(PAGE_WIDTH - MARGIN, 1.1 * cm, f"Page {doc.page}")
        canvas.line(MARGIN, 1.45 * cm, PAGE_WIDTH - MARGIN, 1.45 * cm)
        canvas.restoreState()

    def build(self) -> Path:
        self.output_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(str(self.output_pdf), pagesize=A4, leftMargin=MARGIN,
                                rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=2 * cm,
                                title=self.running_title, author="Team 137",
                                creationDate=datetime.now())
        doc.build(self.story, onFirstPage=self._footer, onLaterPages=self._footer)
        return self.output_pdf


def execution_evidence_section(report: ReportBuilder, context: dict,
                               screenshot_dir: Path | None) -> None:
    """Shared 'Execution evidence' section: printed header + screenshots (or PENDING note)."""
    report.paragraph("The notebook prints the following header in its first cell; the values "
                     "below are copied programmatically from <i>results/execution_context.json"
                     "</i> written by that cell (nothing is typed by hand).")
    rows = [("Execution timestamp", context["execution_timestamp"]),
            ("Virtual Machine ID", context["virtual_machine_id"]),
            ("Team number", str(context["team_number"])),
            ("Random seed", str(context["random_seed"])),
            ("Python / platform", f"{context['python_version']} / {context['platform']}")]
    report.table(pd.DataFrame(rows, columns=["Item", "Value"]), "Execution header of the notebook run",
                 col_widths=[4.5 * cm, CONTENT_WIDTH - 4.5 * cm])
    screenshots = sorted(screenshot_dir.glob("*.png")) if screenshot_dir and screenshot_dir.is_dir() else []
    if screenshots:
        for shot in screenshots:
            report.figure(shot, f"Prayogshala execution screenshot ({shot.stem})", max_height=11 * cm)
    else:
        report.paragraph("<b>Prayogshala screenshots: PENDING.</b> This version of the report was "
                         "generated from a local execution, which is <i>not</i> equivalent to the "
                         "required Prayogshala run. After re-running the notebook inside "
                         "Prayogshala, place the timestamped screenshots in "
                         "<i>Final_Submission/Execution_Evidence/</i> and re-run the last notebook "
                         "cell; the screenshots and the Prayogshala VM ID are then embedded here "
                         "automatically.")
