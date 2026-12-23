"""Technical PDF report generation with ReportLab and dynamic Index of Figures page numbers."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from src.anomaly_detector import AnomalyResult
from src.data_processor import ParameterMetadata
from src.statistics_analyzer import ParameterStatistics, format_number


BORDER_COLOR = colors.black


@dataclass
class SeriesReportData:
    """Statistics and anomaly results for an individual Y-series inside a multi-parameter figure."""

    y_meta: ParameterMetadata
    stats: ParameterStatistics
    anomalies: list[AnomalyResult]
    rows_plotted: int = 0
    dropped_invalid_rows: int = 0
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None


@dataclass
class ReportGraphItem:
    """All data required to render a single figure page in the PDF."""

    figure_number: int
    title: str
    graph_type: str
    x_meta: ParameterMetadata
    y_meta: ParameterMetadata
    image_bytes: bytes
    stats: ParameterStatistics
    analysis_paragraph: str
    anomalies: list[AnomalyResult]
    range_description: str
    rows_plotted: int = 0
    dropped_invalid_rows: int = 0
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None
    negative_x_count: int = 0
    bar_count_warning: str | None = None
    extra_series: list[SeriesReportData] = field(default_factory=list)


class _FigurePageMarker(Flowable):
    """Zero-height flowable that records the displayed page number on which a figure starts."""

    def __init__(self, figure_number: int, page_registry: dict[int, int]):
        super().__init__()
        self.figure_number = figure_number
        self.page_registry = page_registry
        self.width = 0
        self.height = 0

    def draw(self) -> None:
        # Display page numbers start at 1 on the Index page (doc.page == 2)
        if hasattr(self, "_doctemplate") and self._doctemplate is not None:
            self.page_registry[self.figure_number] = max(1, self._doctemplate.page - 1)
        elif hasattr(self, "canv") and self.canv is not None:
            self.page_registry[self.figure_number] = max(1, self.canv.getPageNumber() - 1)


class _ReportDocTemplate(BaseDocTemplate):
    """Custom BaseDocTemplate handling Cover Page vs Content Pages and page numbering."""

    def __init__(
        self,
        buffer: io.BytesIO,
        dataset_filename: str,
        generated_str: str,
        page_registry: dict[int, int],
        total_pages_ref: dict[str, int],
        **kwargs: Any,
    ):
        super().__init__(buffer, **kwargs)
        self.dataset_filename = dataset_filename
        self.generated_str = generated_str
        self.page_registry = page_registry
        self.total_pages_ref = total_pages_ref

        frame_cover = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="cover_frame",
        )
        frame_content = Frame(
            self.leftMargin,
            self.bottomMargin + 6 * mm,
            self.width,
            self.height - 8 * mm,
            id="content_frame",
        )

        self.addPageTemplates(
            [
                PageTemplate(id="Cover", frames=[frame_cover], onPage=self._draw_cover_chrome),
                PageTemplate(id="Content", frames=[frame_content], onPage=self._draw_content_chrome),
            ]
        )

    def afterFlowable(self, flowable: Flowable) -> None:
        if isinstance(flowable, _FigurePageMarker):
            self.page_registry[flowable.figure_number] = max(1, self.page - 1)

    def _draw_cover_chrome(self, canvas: Any, doc: Any) -> None:
        # Plain white cover page with no page number or color bars
        return

    def _draw_content_chrome(self, canvas: Any, doc: Any) -> None:
        canvas.saveState()
        page_w, _ = A4
        display_page = max(1, doc.page - 1)
        canvas.setFillColor(colors.black)
        canvas.setFont("Helvetica", 9.5)
        canvas.drawCentredString(page_w / 2.0, 10 * mm, str(display_page))
        canvas.restoreState()


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_project": ParagraphStyle(
            "cover_project",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=24,
            textColor=colors.black,
            alignment=TA_LEFT,
            spaceAfter=8,
        ),
        "cover_report": ParagraphStyle(
            "cover_report",
            parent=base["Heading2"],
            fontName="Helvetica",
            fontSize=14,
            leading=19,
            textColor=colors.black,
            alignment=TA_LEFT,
            spaceAfter=18,
        ),
        "section_title": ParagraphStyle(
            "section_title",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.black,
            spaceAfter=10,
        ),
        "section_title_center": ParagraphStyle(
            "section_title_center",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.black,
            alignment=TA_CENTER,
            spaceAfter=10,
        ),
        "figure_title": ParagraphStyle(
            "figure_title",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=colors.black,
            spaceAfter=6,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.8,
            leading=12,
            textColor=colors.black,
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=8,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.4,
            leading=13.5,
            textColor=colors.black,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "table_hdr_center": ParagraphStyle(
            "table_hdr_center",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.8,
            leading=11.5,
            textColor=colors.black,
            alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "table_cell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=11,
            textColor=colors.black,
            alignment=TA_LEFT,
        ),
        "table_cell_center": ParagraphStyle(
            "table_cell_center",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=11,
            textColor=colors.black,
            alignment=TA_CENTER,
        ),
        "table_cell_right": ParagraphStyle(
            "table_cell_right",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=11,
            textColor=colors.black,
            alignment=TA_RIGHT,
        ),
    }


def _scaled_image(image_bytes: bytes, max_width: float, max_height: float) -> Image:
    """Create a ReportLab Image proportionally scaled to fit within max_width x max_height."""
    img_buf = io.BytesIO(image_bytes)
    img = Image(img_buf)
    orig_w = float(img.imageWidth or 1)
    orig_h = float(img.imageHeight or 1)
    scale = min(max_width / orig_w, max_height / orig_h)
    img.drawWidth = orig_w * scale
    img.drawHeight = orig_h * scale
    img.hAlign = "CENTER"
    return img


def _build_story(
    dataset_filename: str,
    analysis_dt: datetime,
    items: list[ReportGraphItem],
    page_map: dict[int, int],
    page_registry_out: dict[int, int],
    doc_width: float,
) -> list[Any]:
    """Assemble the complete ReportLab flowable story for a single pass."""
    styles = _build_styles()
    story: list[Any] = []
    date_str = analysis_dt.strftime("%Y-%m-%d %H:%M:%S")

    # ------------------------------------------------------------------
    # COVER PAGE (unnumbered)
    # ------------------------------------------------------------------
    story.append(Spacer(1, 34 * mm))
    story.append(
        Paragraph(
            "Analysis of Process Parameters Trends During Test",
            styles["cover_project"],
        )
    )
    story.append(
        Paragraph(
            "Process Parameter Analysis Report",
            styles["cover_report"],
        )
    )

    rule_line = Table([[""]], colWidths=[45 * mm], rowHeights=[1.2])
    rule_line.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.black),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    rule_line.hAlign = "LEFT"
    story.append(rule_line)
    story.append(Spacer(1, 20 * mm))

    meta_rows = [
        [
            Paragraph("<b>Uploaded Dataset Filename</b>", styles["table_cell"]),
            Paragraph(escape(dataset_filename), styles["table_cell"]),
        ],
        [
            Paragraph("<b>Date of Analysis</b>", styles["table_cell"]),
            Paragraph(escape(date_str), styles["table_cell"]),
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[56 * mm, doc_width - 56 * mm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(meta_table)

    # Switch to Content template (numbered starting at 1 on Index page)
    story.append(NextPageTemplate("Content"))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 1 (Content): INDEX OF FIGURES
    # ------------------------------------------------------------------
    story.append(Paragraph("Index of Figures", styles["section_title_center"]))
    story.append(Spacer(1, 5 * mm))

    idx_header = [
        Paragraph("Figure No.", styles["table_hdr_center"]),
        Paragraph("Figure Description", styles["table_hdr_center"]),
        Paragraph("Page No.", styles["table_hdr_center"]),
    ]
    idx_rows: list[list[Any]] = [idx_header]
    for item in items:
        page_num = page_map.get(item.figure_number)
        page_str = str(page_num) if page_num is not None else "..."
        idx_rows.append(
            [
                Paragraph(f"Figure {item.figure_number}", styles["table_cell_center"]),
                Paragraph(escape(item.title), styles["table_cell_center"]),
                Paragraph(page_str, styles["table_cell_center"]),
            ]
        )

    idx_table = Table(
        idx_rows,
        colWidths=[28 * mm, doc_width - 56 * mm, 28 * mm],
        repeatRows=1,
    )
    idx_table.hAlign = "CENTER"
    idx_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(idx_table)

    # ------------------------------------------------------------------
    # SUBSEQUENT PAGES: INDIVIDUAL FIGURE & STATISTICS TABLE
    # ------------------------------------------------------------------
    for item in items:
        story.append(PageBreak())
        story.append(_FigurePageMarker(item.figure_number, page_registry_out))
        story.append(
            Paragraph(
                f"Figure {item.figure_number}: {escape(item.title)}",
                styles["figure_title"],
            )
        )

        fig_img = _scaled_image(item.image_bytes, max_width=doc_width, max_height=100 * mm)
        story.append(fig_img)
        if item.extra_series:
            y_desc = ", ".join(
                f"{escape(s_meta.report_name)} [{escape(s_meta.unit)}]"
                for s_meta in [item.y_meta] + [es.y_meta for es in item.extra_series]
            )
        else:
            y_desc = f"{escape(item.y_meta.report_name)} [{escape(item.y_meta.unit)}]"
        story.append(
            Paragraph(
                f"Figure {item.figure_number}: {escape(item.title)} "
                f"({y_desc} vs. "
                f"{escape(item.x_meta.report_name)} [{escape(item.x_meta.unit)}], "
                f"{escape(item.graph_type)}; {escape(item.range_description)}).",
                styles["caption"],
            )
        )
        story.append(Spacer(1, 3 * mm))

        if not item.extra_series:
            s = item.stats
            y_u = s.y_unit
            x_u = s.x_unit
            roc_text = (
                f"Avg: {format_number(s.roc_mean)} {s.roc_unit} | "
                f"Peak: {format_number(s.roc_max_signed)} {s.roc_unit} "
                f"(at {item.x_meta.report_name} = {format_number(s.roc_max_at_x)} {x_u})"
                if s.roc_applicable
                else "Not applicable (zero X-axis difference)"
            )
            anom_text = (
                f"{len(item.anomalies)} reading(s) flagged \u2014 Potential abnormal variation detected \u2013 Engineering review required."
                if item.anomalies
                else "No potential abnormal variations detected."
            )

            detail_rows = [
                [
                    Paragraph("<b>Parameter</b>", styles["table_cell"]),
                    Paragraph(escape(item.y_meta.report_name), styles["table_cell"]),
                    Paragraph("<b>Unit</b>", styles["table_cell"]),
                    Paragraph(escape(y_u), styles["table_cell"]),
                ],
                [
                    Paragraph("<b>Minimum Value</b>", styles["table_cell"]),
                    Paragraph(
                        f"{format_number(s.min_val)} {escape(y_u)} "
                        f"(at {format_number(s.min_at_x)} {escape(x_u)})",
                        styles["table_cell"],
                    ),
                    Paragraph("<b>Maximum Value</b>", styles["table_cell"]),
                    Paragraph(
                        f"{format_number(s.max_val)} {escape(y_u)} "
                        f"(at {format_number(s.max_at_x)} {escape(x_u)})",
                        styles["table_cell"],
                    ),
                ],
                [
                    Paragraph("<b>Average Value</b>", styles["table_cell"]),
                    Paragraph(f"{format_number(s.mean_val)} {escape(y_u)}", styles["table_cell"]),
                    Paragraph("<b>Standard Deviation</b>", styles["table_cell"]),
                    Paragraph(f"{format_number(s.std_val)} {escape(y_u)}", styles["table_cell"]),
                ],
                [
                    Paragraph("<b>Range (Max \u2212 Min)</b>", styles["table_cell"]),
                    Paragraph(f"{format_number(s.value_range)} {escape(y_u)}", styles["table_cell"]),
                    Paragraph("<b>Trend Observation</b>", styles["table_cell"]),
                    Paragraph(escape(s.trend_direction.capitalize()), styles["table_cell"]),
                ],
                [
                    Paragraph("<b>Rate of Change</b>", styles["table_cell"]),
                    Paragraph(escape(roc_text), styles["table_cell"]),
                    Paragraph("", styles["table_cell"]),
                    Paragraph("", styles["table_cell"]),
                ],
                [
                    Paragraph("<b>Abnormal Variation</b>", styles["table_cell"]),
                    Paragraph(escape(anom_text), styles["table_cell"]),
                    Paragraph("", styles["table_cell"]),
                    Paragraph("", styles["table_cell"]),
                ],
            ]

            col_w = [34 * mm, (doc_width / 2) - 34 * mm, 36 * mm, (doc_width / 2) - 36 * mm]
            detail_table = Table(detail_rows, colWidths=col_w)
            detail_table.setStyle(
                TableStyle(
                    [
                        ("SPAN", (1, 4), (3, 4)),
                        ("SPAN", (1, 5), (3, 5)),
                        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(detail_table)
        else:
            multi_hdr = [
                Paragraph("<b>Parameter</b>", styles["table_hdr_center"]),
                Paragraph("<b>Unit</b>", styles["table_hdr_center"]),
                Paragraph("<b>Min</b>", styles["table_hdr_center"]),
                Paragraph("<b>Max</b>", styles["table_hdr_center"]),
                Paragraph("<b>Average</b>", styles["table_hdr_center"]),
                Paragraph("<b>Std. Dev.</b>", styles["table_hdr_center"]),
                Paragraph("<b>Avg RoC</b>", styles["table_hdr_center"]),
                Paragraph("<b>Anomalies</b>", styles["table_hdr_center"]),
            ]
            multi_rows: list[list[Any]] = [multi_hdr]
            all_series_stats = [
                (item.y_meta, item.stats, item.anomalies),
            ] + [(es.y_meta, es.stats, es.anomalies) for es in item.extra_series]
            for s_meta, s_stat, s_anom in all_series_stats:
                roc_cell = (
                    f"{format_number(s_stat.roc_mean)} {s_stat.roc_unit}"
                    if s_stat.roc_applicable and s_stat.roc_mean is not None
                    else "N/A"
                )
                multi_rows.append(
                    [
                        Paragraph(escape(s_meta.report_name), styles["table_cell"]),
                        Paragraph(escape(s_stat.y_unit), styles["table_cell_center"]),
                        Paragraph(format_number(s_stat.min_val), styles["table_cell_right"]),
                        Paragraph(format_number(s_stat.max_val), styles["table_cell_right"]),
                        Paragraph(format_number(s_stat.mean_val), styles["table_cell_right"]),
                        Paragraph(format_number(s_stat.std_val), styles["table_cell_right"]),
                        Paragraph(escape(roc_cell), styles["table_cell_center"]),
                        Paragraph(str(len(s_anom)), styles["table_cell_center"]),
                    ]
                )
            m_widths = [32 * mm, 16 * mm, 20 * mm, 20 * mm, 20 * mm, 20 * mm, doc_width - 148 * mm, 20 * mm]
            multi_table = Table(multi_rows, colWidths=m_widths, repeatRows=1)
            multi_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("LEFTPADDING", (0, 0), (-1, -1), 4),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(multi_table)

    return story


def generate_pdf_report(
    dataset_filename: str,
    items: list[ReportGraphItem],
    all_anomalies: list[AnomalyResult] | None = None,
    analysis_dt: datetime | None = None,
) -> bytes:
    """Generate the multi-page technical PDF report with accurate dynamic page numbers.

    Cover page is unnumbered; Index of Figures starts at page 1, followed by Figure 1 at page 2, etc.
    """
    if not items:
        raise ValueError("At least one generated graph is required to create the PDF report.")

    dt = analysis_dt or datetime.now()
    generated_str = dt.strftime("%Y-%m-%d %H:%M")

    left_margin = 16 * mm
    right_margin = 16 * mm
    top_margin = 18 * mm
    bottom_margin = 18 * mm
    doc_width = A4[0] - left_margin - right_margin

    page_map: dict[int, int] = {}
    total_pages_ref: dict[str, int] = {"count": 0}
    final_pdf_bytes = b""

    # Up to 3 passes guarantees convergence even if Index wraps onto multiple pages
    for _pass in range(3):
        buffer = io.BytesIO()
        new_registry: dict[int, int] = {}
        doc = _ReportDocTemplate(
            buffer,
            dataset_filename=dataset_filename,
            generated_str=generated_str,
            page_registry=new_registry,
            total_pages_ref=total_pages_ref,
            pagesize=A4,
            leftMargin=left_margin,
            rightMargin=right_margin,
            topMargin=top_margin,
            bottomMargin=bottom_margin,
            title="Process Parameter Analysis Report",
            author="Process Parameter Analysis System",
        )
        story = _build_story(
            dataset_filename=dataset_filename,
            analysis_dt=dt,
            items=items,
            page_map=page_map,
            page_registry_out=new_registry,
            doc_width=doc_width,
        )
        doc.build(story)
        final_count = doc.page
        final_pdf_bytes = buffer.getvalue()

        converged = (new_registry == page_map) and (total_pages_ref["count"] == final_count)
        page_map = new_registry
        total_pages_ref["count"] = final_count
        if converged and _pass >= 1:
            break

    return final_pdf_bytes
