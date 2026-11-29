"""Rapport PDF avec ReportLab. Le texte est échappé ; seuls les caractères Latin-1 sont garantis."""
from __future__ import annotations

import io
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.lib import colors

MAX_TABLE_ROWS = 40
MAX_TABLE_COLS = 8
CELL_MAX = 28
IMAGE_WIDTH = 16 * cm


def _cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)[:CELL_MAX]


def _table_flowables(frame, caption: str, styles) -> list:
    shown = frame.iloc[:MAX_TABLE_ROWS, :MAX_TABLE_COLS]
    header = [str(c)[:CELL_MAX] for c in shown.columns]
    rows = [[_cell(v) for v in row] for row in shown.itertuples(index=False)]
    table = Table([header] + rows, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F6FA")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]))
    items = [Paragraph(f"<b>{escape(caption)}</b>", styles["Caption"]), table]
    if len(frame) > MAX_TABLE_ROWS or frame.shape[1] > MAX_TABLE_COLS:
        items.append(Paragraph(
            escape(f"Tableau tronqué à {MAX_TABLE_ROWS} lignes et {MAX_TABLE_COLS} colonnes ; "
                   "la version complète est disponible en CSV ou Excel."),
            styles["Caption"],
        ))
    items.append(Spacer(1, 0.3 * cm))
    return items


def build_pdf(report, figures_png: list[tuple[str, bytes]], figures_requested: bool) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
        title=report.title,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Caption", parent=styles["Normal"], fontSize=9, spaceAfter=4))

    story = [
        Paragraph(escape(report.title), styles["Title"]),
        Paragraph(escape(f"Jeu de données : {report.dataset_name} · Généré le {report.generated_at}"), styles["Normal"]),
        Spacer(1, 0.5 * cm),
    ]
    for section in report.sections:
        story.append(Paragraph(escape(section.title), styles["Heading2"]))
        for paragraph in section.paragraphs:
            story.append(Paragraph(escape(paragraph), styles["Normal"]))
        for table in section.tables:
            story.extend(_table_flowables(table.frame, table.caption, styles))

    if figures_requested:
        story.append(PageBreak())
        story.append(Paragraph("Graphiques sélectionnés", styles["Heading2"]))
        if figures_png:
            for title, png in figures_png:
                width, height = ImageReader(io.BytesIO(png)).getSize()
                story.append(Paragraph(escape(title), styles["Caption"]))
                story.append(Image(io.BytesIO(png), width=IMAGE_WIDTH, height=IMAGE_WIDTH * height / width))
                story.append(Spacer(1, 0.4 * cm))
        else:
            story.append(Paragraph(
                "Graphiques non inclus : installez kaleido (voir les instructions d'installation) pour exporter les images.",
                styles["Normal"],
            ))

    doc.build(story)
    return buffer.getvalue()