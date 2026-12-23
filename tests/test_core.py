"""Comprehensive unit and integration tests for Process Parameter Analysis System."""

from __future__ import annotations

import base64
import io
import re
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.anomaly_detector import (
    AnomalyConfig,
    STANDARD_ANOMALY_MESSAGE,
    detect_abnormal_variations,
)
from src.data_processor import (
    DatasetValidationError,
    UNSPECIFIED_UNIT,
    filter_parameter_pair,
    parse_uploaded_dataset,
)
from src.pdf_report import ReportGraphItem, generate_pdf_report
from src.statistics_analyzer import compute_statistics, generate_analysis_paragraph
from src.visualizer import GRAPH_TYPES, GraphRenderConfig, render_parameter_graph, suggest_graph_title


def _make_sample_csv_bytes() -> bytes:
    """Create a realistic two-header-row CSV with duplicates, missing units, and non-uniform Time."""
    rows = [
        ["Time", "TOFP2A", "TOBI", "POBO", "POBTI", "POBTI", "ROBTP", "Status", "NoUnitParam", ""],
        ["s", "K", "K", "bar", "bar", "bar", "rpm", "", "", ""],
        [-2, 290.0, 295.0, 1.0, 2.0, 2.5, 1000, "OK", 10.0, ""],
        [0, 292.0, 296.0, 1.5, 2.2, 2.7, 1500, "OK", 12.0, ""],
        [1, 296.0, 298.0, 2.5, 2.6, 3.1, 2400, "OK", 15.0, ""],
        [3, 304.0, 301.0, 4.5, 3.4, 3.9, 3600, "WARN", 18.0, ""],
        [3, 306.0, 302.0, 4.8, 3.5, 4.0, 3700, "OK", 19.0, ""],  # Duplicate X value
        [6, 350.0, 310.0, 8.0, 5.2, 5.8, 5200, "OK", 25.0, ""],  # Sudden jump in TOFP2A
        [10, 312.0, 308.0, 6.0, 4.1, 4.6, 4800, "OK", 21.0, ""],
    ]
    buf = io.StringIO()
    for r in rows:
        buf.write(",".join(str(x) for x in r) + "\n")
    return buf.getvalue().encode("utf-8")


def _make_sample_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "TestRun1"
    rows = [
        ["Time", "TOFP2A", "POBO", "POBTI", "POBTI"],
        ["s", "K", "bar", "bar", ""],
        [0, 300.0, 1.2, 2.1, 3.1],
        [2, 305.0, 2.4, 2.5, 3.5],
        [5, 315.0, 4.2, 3.0, 4.1],
        [10, 320.0, 5.0, 3.4, 4.5],
    ]
    for r in rows:
        ws.append(r)

    ws2 = wb.create_sheet("Calibration")
    ws2.append(["Time", "Temp"])
    ws2.append(["s", "K"])
    ws2.append([0, 293.15])
    ws2.append([1, 294.15])

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def test_csv_two_row_header_and_duplicates_and_unspecified_unit() -> None:
    parsed = parse_uploaded_dataset(_make_sample_csv_bytes(), "sample_test.csv")
    assert parsed.total_raw_rows == 7
    # Numeric parameters: Time, TOFP2A, TOBI, POBO, POBTI#1, POBTI#2, ROBTP, NoUnitParam (8)
    assert len(parsed.numeric_parameters) == 8
    assert len(parsed.non_numeric_columns) == 1  # Status
    assert parsed.non_numeric_columns[0].original_name == "Status"

    # Check duplicate POBTI channels preserved independently
    pobti_cols = [p for p in parsed.numeric_parameters if p.original_name == "POBTI"]
    assert len(pobti_cols) == 2
    assert pobti_cols[0].channel_number == 1
    assert pobti_cols[1].channel_number == 2
    assert pobti_cols[0].col_id != pobti_cols[1].col_id
    assert "Channel 1" in pobti_cols[0].dropdown_label
    assert "Channel 2" in pobti_cols[1].dropdown_label

    # Verify channel data was not overwritten
    ch1_vals = parsed.dataframe[pobti_cols[0].col_id].tolist()
    ch2_vals = parsed.dataframe[pobti_cols[1].col_id].tolist()
    assert ch1_vals[0] == pytest.approx(2.0)
    assert ch2_vals[0] == pytest.approx(2.5)

    # Check unspecified unit handling
    no_unit = [p for p in parsed.numeric_parameters if p.original_name == "NoUnitParam"][0]
    assert no_unit.is_unit_missing is True
    assert no_unit.unit == UNSPECIFIED_UNIT
    assert UNSPECIFIED_UNIT in no_unit.dropdown_label


def test_excel_parsing_and_sheet_selection() -> None:
    xlsx_bytes = _make_sample_xlsx_bytes()
    parsed1 = parse_uploaded_dataset(xlsx_bytes, "test_run.xlsx")
    assert parsed1.sheet_name == "TestRun1"
    assert parsed1.available_sheets == ["TestRun1", "Calibration"]
    assert len(parsed1.numeric_parameters) == 5

    parsed2 = parse_uploaded_dataset(xlsx_bytes, "test_run.xlsx", sheet_name="Calibration")
    assert parsed2.sheet_name == "Calibration"
    assert len(parsed2.numeric_parameters) == 2


def test_invalid_datasets_raise_validation_error() -> None:
    with pytest.raises(DatasetValidationError):
        parse_uploaded_dataset(b"", "empty.csv")

    with pytest.raises(DatasetValidationError):
        parse_uploaded_dataset(b"Time,Temp\ns,K\n", "only_headers.csv")

    with pytest.raises(DatasetValidationError):
        parse_uploaded_dataset(b"a,b\n1,2\n3,4\n", "bad.txt")


def test_range_filtering_x_and_y_axis() -> None:
    parsed = parse_uploaded_dataset(_make_sample_csv_bytes(), "sample_test.csv")
    x_col = parsed.numeric_parameters[0].col_id  # Time
    y_col = parsed.numeric_parameters[1].col_id  # TOFP2A

    # X-axis range filter [0, 6]
    res_x = filter_parameter_pair(
        parsed, x_col, y_col, range_axis="X-axis", apply_range=True, start_value=0, end_value=6
    )
    assert len(res_x.x_values) == 5
    assert res_x.x_values.min() >= 0
    assert res_x.x_values.max() <= 6

    # Y-axis range filter [295, 315]
    res_y = filter_parameter_pair(
        parsed, x_col, y_col, range_axis="Y-axis", apply_range=True, start_value=295, end_value=315
    )
    assert all(295 <= v <= 315 for v in res_y.y_values)

    # Invalid range: start > end
    with pytest.raises(DatasetValidationError):
        filter_parameter_pair(
            parsed, x_col, y_col, range_axis="X-axis", apply_range=True, start_value=10, end_value=2
        )

    # Empty filtered dataset
    with pytest.raises(DatasetValidationError):
        filter_parameter_pair(
            parsed, x_col, y_col, range_axis="X-axis", apply_range=True, start_value=100, end_value=200
        )


def test_statistics_non_uniform_rate_of_change_and_zero_dx() -> None:
    parsed = parse_uploaded_dataset(_make_sample_csv_bytes(), "sample_test.csv")
    x_meta = parsed.numeric_parameters[0]  # Time (s)
    y_meta = parsed.numeric_parameters[1]  # TOFP2A (K)
    filtered = filter_parameter_pair(parsed, x_meta.col_id, y_meta.col_id)

    stats = compute_statistics(filtered.x_values, filtered.y_values, x_meta, y_meta)
    assert stats.count == 7
    assert stats.min_val == pytest.approx(290.0)
    assert stats.max_val == pytest.approx(350.0)
    assert stats.value_range == pytest.approx(60.0)
    assert stats.mean_val == pytest.approx(np.mean(filtered.y_values))
    assert stats.std_val == pytest.approx(np.std(filtered.y_values, ddof=1))
    assert stats.roc_applicable is True
    assert stats.roc_unit == "K/s"
    assert stats.zero_dx_count == 1  # Row at t=3 -> t=3
    # Steepest rate: (350 - 306) / (6 - 3) = 44 / 3 = 14.6667 K/s
    assert stats.roc_max_abs == pytest.approx(44.0 / 3.0)


def test_abnormal_variation_detection_all_three_methods() -> None:
    parsed = parse_uploaded_dataset(_make_sample_csv_bytes(), "sample_test.csv")
    x_meta = parsed.numeric_parameters[0]
    y_meta = parsed.numeric_parameters[1]  # TOFP2A
    filtered = filter_parameter_pair(parsed, x_meta.col_id, y_meta.col_id)

    cfg = AnomalyConfig(
        enable_threshold=True,
        upper_threshold=320.0,
        lower_threshold=291.0,
        enable_sudden_change=True,
        sudden_change_threshold=20.0,
        enable_std_deviation=True,
        std_multiplier=1.8,
    )
    anomalies = detect_abnormal_variations(
        filtered.x_values,
        filtered.y_values,
        x_meta,
        y_meta,
        config=cfg,
        graph_index=1,
        graph_title="TOFP2A Variation with Time",
    )
    methods_found = {a.method for a in anomalies}
    assert "User-Defined Threshold" in methods_found
    assert "Sudden Change Detection" in methods_found
    assert "Statistical Deviation" in methods_found
    assert all(STANDARD_ANOMALY_MESSAGE in a.reason for a in anomalies)


def test_all_graph_types_render_and_pdf_has_dynamic_index_pages() -> None:
    parsed = parse_uploaded_dataset(_make_sample_csv_bytes(), "sample_test.csv")
    x_meta = parsed.numeric_parameters[0]

    items: list[ReportGraphItem] = []
    all_anomalies = []

    for i, gtype in enumerate(GRAPH_TYPES, start=1):
        y_meta = parsed.numeric_parameters[i]
        filtered = filter_parameter_pair(parsed, x_meta.col_id, y_meta.col_id)
        stats = compute_statistics(filtered.x_values, filtered.y_values, x_meta, y_meta)
        anomalies = detect_abnormal_variations(
            filtered.x_values,
            filtered.y_values,
            x_meta,
            y_meta,
            AnomalyConfig(enable_sudden_change=True, sudden_change_threshold=20.0),
            graph_index=i,
            graph_title=suggest_graph_title(x_meta, y_meta),
        )
        narrative = generate_analysis_paragraph(stats, x_meta, y_meta, anomalies)
        assert y_meta.report_name in narrative
        assert str(stats.count) in narrative

        title = suggest_graph_title(x_meta, y_meta)
        img_bytes = render_parameter_graph(
            filtered.x_values,
            filtered.y_values,
            GraphRenderConfig(
                graph_index=i,
                title=title,
                x_meta=x_meta,
                y_meta=y_meta,
                graph_type=gtype,
                color="#4776A8",
            ),
        )
        assert img_bytes[:8] == b"\x89PNG\r\n\x1a\n"

        items.append(
            ReportGraphItem(
                figure_number=i,
                title=title,
                graph_type=gtype,
                x_meta=x_meta,
                y_meta=y_meta,
                image_bytes=img_bytes,
                stats=stats,
                analysis_paragraph=narrative,
                anomalies=anomalies,
                range_description="full dataset",
            )
        )
        all_anomalies.extend(anomalies)

    pdf_bytes = generate_pdf_report(
        dataset_filename="sample_test.csv",
        items=items,
        all_anomalies=all_anomalies,
        analysis_dt=datetime(2026, 12, 23, 1, 0, 0),
    )
    assert pdf_bytes[:5] == b"%PDF-"
    assert len(pdf_bytes) > 20_000

    page_texts = _extract_pdf_page_texts(pdf_bytes)
    # 1 Cover + 1 Index + 4 Figures = exactly 6 pages (no summary page, no trailing blank page)
    assert len(page_texts) == 6
    assert "Analysis of Process Parameters Trends During Test" in page_texts[0]
    assert "Process Parameter Analysis Report" in page_texts[0]
    assert "sample_test.csv" in page_texts[0]
    assert "Uploaded Dataset Filename" in page_texts[0]
    assert "Date of Analysis" in page_texts[0]
    for removed_cover in [
        "ENGINEERING TEST EVALUATION",
        "This report presents automated parameter visualization",
        "Project Title",
        "Report Title",
        "Number of Graphs Generated",
        "Potential Abnormal Variations",
    ]:
        assert removed_cover not in page_texts[0]

    # Index page (physical page 2, displayed page 1) lists Figures 1..4 on displayed pages 2..5
    assert "Index of Figures" in page_texts[1]
    assert "List of generated parameter trend visualizations" not in page_texts[1]
    for fig_no, display_page in [(1, 2), (2, 3), (3, 4), (4, 5)]:
        assert f"Figure {fig_no}" in page_texts[1]
        assert str(display_page) in page_texts[1]
        fig_text = page_texts[display_page]  # index 2..5 corresponds to display pages 2..5
        assert f"Figure {fig_no}:" in fig_text
        assert "Analysis and Calculation Details" not in fig_text
        assert fig_text.lstrip().startswith(str(display_page))

    # Cover unnumbered; Index numbered 1; no "Page X of Y"; no Summary sections
    assert page_texts[1].lstrip().startswith("1")
    all_pdf_text = "\n".join(page_texts)
    assert not re.search(r"Page \d+ of \d+", all_pdf_text)
    assert "Overall Statistical Summary" not in all_pdf_text
    assert "Abnormal Variation Summary" not in all_pdf_text


def _extract_pdf_page_texts(pdf_bytes: bytes) -> list[str]:
    """Extract readable text strings per page from ReportLab ASCII85+Flate PDF streams."""
    streams = re.findall(rb"stream\r?\n(.*?)endstream", pdf_bytes, flags=re.DOTALL)
    page_texts: list[str] = []
    for raw_stream in streams:
        data = raw_stream.strip()
        try:
            if data.endswith(b"~>"):
                data = base64.a85decode(data[:-2], adobe=False, ignorechars=b" \r\n\t")
            decoded = zlib.decompress(data).decode("latin-1", errors="ignore")
        except Exception:
            try:
                decoded = zlib.decompress(raw_stream).decode("latin-1", errors="ignore")
            except Exception:
                continue
        if decoded.lstrip().startswith("1 0 0 1 0 0 cm") and ("Tj" in decoded or "TJ" in decoded):
            literals = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", decoded)
            cleaned = "".join(literals).replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
            if cleaned.strip():
                page_texts.append(cleaned)
    return page_texts


def test_pdf_no_anomalies_message_and_large_figure_count_dynamic_index() -> None:
    sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "test_process_parameters.csv"
    parsed = parse_uploaded_dataset(sample_path.read_bytes(), sample_path.name)
    x_meta = parsed.numeric_parameters[0]  # Time (s)

    items: list[ReportGraphItem] = []
    for i in range(1, 4):
        y_meta = parsed.numeric_parameters[i]
        filtered = filter_parameter_pair(parsed, x_meta.col_id, y_meta.col_id)
        stats = compute_statistics(filtered.x_values, filtered.y_values, x_meta, y_meta)
        title = suggest_graph_title(x_meta, y_meta)
        narrative = generate_analysis_paragraph(stats, x_meta, y_meta, [])
        img_bytes = render_parameter_graph(
            filtered.x_values,
            filtered.y_values,
            GraphRenderConfig(
                graph_index=i,
                title=title,
                x_meta=x_meta,
                y_meta=y_meta,
                graph_type="Line Graph",
                color="#4776A8",
            ),
        )
        items.append(
            ReportGraphItem(
                figure_number=i,
                title=title,
                graph_type="Line Graph",
                x_meta=x_meta,
                y_meta=y_meta,
                image_bytes=img_bytes,
                stats=stats,
                analysis_paragraph=narrative,
                anomalies=[],
                range_description="full dataset",
            )
        )

    pdf_bytes = generate_pdf_report(
        dataset_filename=sample_path.name,
        items=items,
        all_anomalies=[],
        analysis_dt=datetime(2026, 12, 23, 1, 0, 0),
    )
    page_texts = _extract_pdf_page_texts(pdf_bytes)
    # 1 Cover + 1 Index + 3 Figures = 5 pages
    assert len(page_texts) == 5
    assert "Index of Figures" in page_texts[1]
    assert "Figure 3" in page_texts[1]
    assert "Figure 3:" in page_texts[4]
    assert page_texts[4].lstrip().startswith("4")
    assert "No potential abnormal variations detected." in page_texts[4]


def test_streamlit_apptest_end_to_end_generation() -> None:
    from streamlit.testing.v1 import AppTest

    # Before dataset upload: Fields & Properties + Graphs count must render in disabled state
    empty_at = AppTest.from_file("app.py").run(timeout=30)
    assert len(empty_at.exception) == 0
    assert [n for n in empty_at.number_input if n.key == "preview_num_graphs_input"][0].disabled is True
    assert [t for t in empty_at.text_input if t.key == "preview_title_input"][0].disabled is True
    assert [s for s in empty_at.selectbox if s.key == "preview_x_select"][0].disabled is True
    assert [s for s in empty_at.selectbox if s.key == "preview_y_select"][0].disabled is True
    assert [b for b in empty_at.button if b.key == "generate_graphs_btn"][0].disabled is True

    sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "test_process_parameters.csv"
    parsed = parse_uploaded_dataset(sample_path.read_bytes(), sample_path.name)

    at = AppTest.from_file("app.py")
    at.session_state["parsed_dataset"] = parsed
    at.session_state["dataset_signature"] = (sample_path.name, sample_path.stat().st_size, None)
    at.session_state["num_graphs"] = 2
    at.run(timeout=30)
    assert len(at.exception) == 0
    assert len(at.sidebar) == 0
    assert "Process Parameter Analysis System" in at.title[0].value

    # Exactly 5 tabs: 3 center workspace tabs + 2 right config tabs (no PDF Report or Parameters tab)
    tab_labels = [t.label for t in at.tabs]
    assert len(tab_labels) == 5
    for expected in [
        "Visualizations",
        "Statistical Analysis",
        "Abnormal Variations",
        "Fields",
        "Properties",
    ]:
        assert any(expected in lbl for lbl in tab_labels)
    assert not any("Parameters" in lbl or "PDF Report" in lbl for lbl in tab_labels)
    assert all("<div" not in m.value for m in at.markdown)

    # Left pane quick-assign buttons and external search boxes must be removed
    assert not any(b.key and b.key.startswith("assign_") for b in at.button)
    assert not any(t.key in {"left_param_search", "g_1_x_search", "g_1_y_search"} for t in at.text_input)

    # Graphs st.number_input (in Fields & Properties) and icon-only Download button checks
    num_input = [n for n in at.number_input if n.key == "num_graphs_input"][0]
    dl_disabled = [b for b in at.button if b.key == "top_download_pdf_disabled"][0]
    assert num_input.value == 2
    assert num_input.min == 1
    assert num_input.max == 20
    assert dl_disabled.label == ""
    assert dl_disabled.disabled is True
    assert dl_disabled.help == "Download PDF report"
    num_input.set_value(1).run(timeout=30)
    assert at.session_state["num_graphs"] == 1
    [n for n in at.number_input if n.key == "num_graphs_input"][0].set_value(2).run(timeout=30)
    assert at.session_state["num_graphs"] == 2

    # Graph Title defaults to '<Y> vs <X>' for defaulted Time (s) and TOBI (K)
    title_input = [t for t in at.text_input if t.key == "g_1_title_input"][0]
    assert title_input.value == "TOBI vs Time"
    assert title_input.placeholder == "Enter the name"

    # X-axis defaults to Time (col_0), Y-axis defaults to TOBI (col_2), Color defaults to Blue (#0000FF)
    x_select = [s for s in at.selectbox if s.key == "g_1_x_select"][0]
    y_select = [s for s in at.selectbox if s.key == "g_1_y_select"][0]
    color_picker = [c for c in at.color_picker if c.key == "g_1_color_picker"][0]
    assert x_select.value == "col_0"
    assert y_select.value == "col_2"
    assert color_picker.value.lower() == "#0000ff"

    # Clearing Y-axis (leaving only X-axis) and clicking Generate shows an error
    y_select.set_value(None).run(timeout=30)
    assert [t for t in at.text_input if t.key == "g_1_title_input"][0].value == ""
    gen_btn = [b for b in at.button if b.key == "generate_graphs_btn"][0]
    gen_btn.click().run(timeout=30)
    assert len(at.exception) == 0
    bundle_err = at.session_state["generated_bundle"]
    assert bundle_err is not None
    assert any("Y-axis" in err for err in bundle_err["errors"])
    assert any("Y-axis" in e.value for e in at.error)

    # Select TOFP2A (col_1) as Y-axis for Graph 1 -> auto-fills Graph Title in '<Y> vs <X>' format
    y_select = [s for s in at.selectbox if s.key == "g_1_y_select"][0]
    y_select.select("col_1").run(timeout=30)
    assert [t for t in at.text_input if t.key == "g_1_title_input"][0].value == "TOFP2A vs Time"

    switcher = [r for r in at.radio if r.key == "active_graph_switcher"][0]
    switcher.set_value(2).run(timeout=30)
    x2 = [s for s in at.selectbox if s.key == "g_2_x_select"][0]
    x2.select("col_0").run(timeout=30)
    y2 = [s for s in at.selectbox if s.key == "g_2_y_select"][0]
    y2.select("col_6").run(timeout=30)
    assert [t for t in at.text_input if t.key == "g_2_title_input"][0].value == "POBO vs Time"

    gen_btn = [b for b in at.button if b.key == "generate_graphs_btn"][0]
    gen_btn.click().run(timeout=30)

    assert len(at.exception) == 0
    bundle = at.session_state["generated_bundle"]
    assert bundle is not None
    assert len(bundle["items"]) == 2
    assert bundle["errors"] == []
    assert bundle["pdf_bytes"] is not None
    assert bundle["pdf_bytes"][:5] == b"%PDF-"
    assert not any("**Analysis:**" in m.value for m in at.markdown)
    # Checks line & negative time notice rendered below plotted graphs
    assert any("Rows plotted:" in c.value for c in at.caption)
    assert any("Negative Time values detected" in i.value for i in at.info)

    # Multi-parameter overlay on Graph 1: add POBO (col_6, bar) alongside TOFP2A (col_1, K)
    switcher = [r for r in at.radio if r.key == "active_graph_switcher"][0]
    switcher.set_value(1).run(timeout=30)
    extra_y_ms = [m for m in at.multiselect if m.key == "g_1_extra_y_select"][0]
    extra_y_ms.select("col_6").run(timeout=30)
    assert [t for t in at.text_input if t.key == "g_1_title_input"][0].value == "TOFP2A & POBO vs Time"
    assert len([c for c in at.checkbox if c.key == "g_1_dual_y"]) == 1

    [b for b in at.button if b.key == "generate_graphs_btn"][0].click().run(timeout=30)
    assert len(at.exception) == 0
    multi_bundle = at.session_state["generated_bundle"]
    assert len(multi_bundle["items"][0].extra_series) == 1
    assert multi_bundle["pdf_bytes"][:5] == b"%PDF-"
    assert any("Compare series — Rows plotted:" in c.value for c in at.caption)


def test_visualizer_row_order_time_sorting_and_plain_matplotlib_specs() -> None:
    import matplotlib.image as mpimg
    from src.visualizer import ExtraSeriesData, _prepare_line_order

    parsed = parse_uploaded_dataset(_make_sample_csv_bytes(), "sample_test.csv")
    time_meta = parsed.numeric_parameters[0]  # Time (s)
    temp_meta = parsed.numeric_parameters[1]  # TOFP2A (K)
    press_meta = parsed.numeric_parameters[3]  # POBO (bar)

    # Out-of-order time must sort (x, y) pairs together by time
    t_unsorted = np.array([10.0, -2.0, 5.0, 0.0])
    y_paired = np.array([100.0, 20.0, 50.0, 10.0])
    px, py = _prepare_line_order(t_unsorted, y_paired, time_meta)
    assert px.tolist() == [-2.0, 0.0, 5.0, 10.0]
    assert py.tolist() == [20.0, 10.0, 50.0, 100.0]

    # Non-time X-axis must preserve exact original row order
    non_time_x = np.array([300.0, 290.0, 295.0, 280.0])
    y_vals = np.array([1.0, 2.0, 3.0, 4.0])
    px2, py2 = _prepare_line_order(non_time_x, y_vals, temp_meta)
    assert px2.tolist() == [300.0, 290.0, 295.0, 280.0]
    assert py2.tolist() == [1.0, 2.0, 3.0, 4.0]

    # Verify default figsize=(8, 6) at dpi=150 produces 1200x900 PNG
    png_bytes = render_parameter_graph(
        t_unsorted,
        y_paired,
        GraphRenderConfig(
            graph_index=1,
            title="TOFP2A vs Time",
            x_meta=time_meta,
            y_meta=temp_meta,
            graph_type="Line Graph",
            color="#0000FF",
        ),
    )
    arr = mpimg.imread(io.BytesIO(png_bytes), format="png")
    assert arr.shape[:2] == (900, 1200)

    # Verify multi-parameter dual-axis rendering succeeds cleanly
    multi_png = render_parameter_graph(
        t_unsorted,
        y_paired,
        GraphRenderConfig(
            graph_index=1,
            title="TOFP2A & POBO vs Time",
            x_meta=time_meta,
            y_meta=temp_meta,
            graph_type="Line Graph",
            color="#0000FF",
        ),
        extra_series=[
            ExtraSeriesData(
                x_values=t_unsorted,
                y_values=np.array([1.0, 2.0, 3.0, 4.0]),
                y_meta=press_meta,
                color="#D62728",
            )
        ],
        dual_axis=True,
    )
    assert multi_png[:8] == b"\x89PNG\r\n\x1a\n"


def test_removing_uploaded_file_via_cross_clears_state() -> None:
    from app import _process_upload

    sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "test_process_parameters.csv"
    parsed = parse_uploaded_dataset(sample_path.read_bytes(), sample_path.name)

    at = AppTest.from_file("app.py") if False else None  # noqa: F841
    app_at = __import__("streamlit.testing.v1", fromlist=["AppTest"]).AppTest.from_file("app.py")
    app_at.session_state["parsed_dataset"] = parsed
    app_at.session_state["dataset_signature"] = (sample_path.name, sample_path.stat().st_size, None)
    app_at.session_state["uploaded_via_widget"] = True
    app_at.run(timeout=30)

    # Because uploaded_via_widget=True and file_uploader widget has no file (None),
    # _process_upload(None) clears the dataset cleanly.
    assert app_at.session_state["parsed_dataset"] is None
    assert app_at.session_state["dataset_signature"] is None
    assert app_at.session_state["generated_bundle"] is None
    assert callable(_process_upload)
