"""Process Parameter Analysis System — Streamlined 3-Pane Studio Application."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from src.anomaly_detector import (
    AnomalyConfig,
    AnomalyResult,
    detect_abnormal_variations,
)
from src.data_processor import (
    DatasetValidationError,
    ParsedDataset,
    filter_parameter_pair,
    parse_uploaded_dataset,
)
from src.pdf_report import ReportGraphItem, SeriesReportData, generate_pdf_report
from src.statistics_analyzer import (
    compute_statistics,
    format_number,
    generate_analysis_paragraph,
)
from src.ui_theme import inject_theme
from src.visualizer import (
    DEFAULT_PALETTE,
    GRAPH_TYPES,
    ExtraSeriesData,
    GraphRenderConfig,
    is_time_like,
    render_parameter_graph,
    suggest_graph_title,
    suggest_multi_graph_title,
)


st.set_page_config(
    page_title="Process Parameter Analysis System",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "dataset_signature": None,
        "parsed_dataset": None,
        "upload_error": None,
        "uploaded_via_widget": False,
        "num_graphs": 1,
        "active_graph_idx": 1,
        "graph_configs": {},
        "generated_bundle": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_graph_widget_keys() -> None:
    for key in list(st.session_state.keys()):
        if key.startswith("g_"):
            del st.session_state[key]


def _parse_optional_float(raw_text: str, field_label: str) -> float | None:
    cleaned = (raw_text or "").strip()
    if cleaned == "":
        return None
    try:
        value = float(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"{field_label} must be a valid numeric value (received '{cleaned}')."
        ) from exc
    if pd.isna(value):
        raise ValueError(f"{field_label} cannot be NaN.")
    return value


def _select_default_axes(dataset: ParsedDataset, graph_idx: int) -> tuple[str, str]:
    """Default to Time (s) on X-axis and a process parameter (e.g. TOBI) on Y-axis."""
    params = dataset.numeric_parameters
    time_candidates = [p for p in params if is_time_like(p)]
    x_meta = time_candidates[0] if time_candidates else params[0]

    other_params = [p for p in params if p.col_id != x_meta.col_id]
    if not other_params:
        return x_meta.col_id, x_meta.col_id

    if graph_idx == 1:
        tobi_matches = [p for p in other_params if p.original_name.strip().upper() == "TOBI"]
        y_meta = tobi_matches[0] if tobi_matches else other_params[0]
    else:
        y_meta = other_params[(graph_idx - 1) % len(other_params)]
    return x_meta.col_id, y_meta.col_id


def _default_graph_config(
    graph_idx: int,
    dataset: ParsedDataset | None = None,
) -> dict[str, Any]:
    if dataset is not None:
        x_default, y_default = _select_default_axes(dataset, graph_idx)
        suggested = suggest_graph_title(
            dataset.get_param(x_default),
            dataset.get_param(y_default),
        )
    else:
        x_default = None
        y_default = None
        suggested = ""

    return {
        "x_col_id": x_default,
        "y_col_id": y_default,
        "extra_y_col_ids": [],
        "enable_dual_y": True,
        "last_x_col_id": x_default,
        "last_y_group": (y_default,) if y_default is not None else (),
        "title": suggested,
        "last_suggested_title": suggested,
        "graph_type": "Line Graph",
        "color": DEFAULT_PALETTE[0],
        "range_axis": "X-axis",
        "start_range": "",
        "end_range": "",
        "enable_threshold": False,
        "upper_threshold": "",
        "lower_threshold": "",
        "enable_sudden_change": False,
        "sudden_change_threshold": "",
        "enable_std_deviation": False,
        "std_multiplier": "3.0",
    }


def _ensure_graph_config(dataset: ParsedDataset, graph_idx: int) -> dict[str, Any]:
    configs: dict[int, dict[str, Any]] = st.session_state["graph_configs"]
    valid_ids = {p.col_id for p in dataset.numeric_parameters}
    if graph_idx not in configs:
        configs[graph_idx] = _default_graph_config(graph_idx, dataset=dataset)
    else:
        cfg = configs[graph_idx]
        if cfg.get("x_col_id") is not None and cfg.get("x_col_id") not in valid_ids:
            cfg["x_col_id"] = None
        if cfg.get("y_col_id") is not None and cfg.get("y_col_id") not in valid_ids:
            cfg["y_col_id"] = None
        cfg["extra_y_col_ids"] = [
            cid
            for cid in cfg.get("extra_y_col_ids", [])
            if cid in valid_ids and cid != cfg.get("y_col_id")
        ]
    return configs[graph_idx]


def _process_upload(uploaded_file: Any) -> None:
    if uploaded_file is None:
        if st.session_state.get("uploaded_via_widget"):
            st.session_state["parsed_dataset"] = None
            st.session_state["dataset_signature"] = None
            st.session_state["upload_error"] = None
            st.session_state["graph_configs"] = {}
            st.session_state["generated_bundle"] = None
            st.session_state["active_graph_idx"] = 1
            st.session_state["uploaded_via_widget"] = False
            _clear_graph_widget_keys()
            st.rerun()
        return

    st.session_state["uploaded_via_widget"] = True
    file_size = getattr(uploaded_file, "size", None)
    base_sig = (uploaded_file.name, file_size)
    current_sig = st.session_state.get("dataset_signature")

    if current_sig is None or current_sig[:2] != base_sig:
        with st.spinner("Uploading and processing dataset..."):
            raw_bytes = uploaded_file.getvalue()
            if file_size is None:
                base_sig = (uploaded_file.name, len(raw_bytes))
            upload_succeeded = False
            try:
                parsed = parse_uploaded_dataset(raw_bytes, uploaded_file.name)
                st.session_state["parsed_dataset"] = parsed
                st.session_state["dataset_signature"] = (
                    uploaded_file.name,
                    base_sig[1],
                    parsed.sheet_name,
                )
                st.session_state["upload_error"] = None
                st.session_state["graph_configs"] = {}
                st.session_state["generated_bundle"] = None
                st.session_state["active_graph_idx"] = 1
                _clear_graph_widget_keys()
                upload_succeeded = True
            except DatasetValidationError as exc:
                st.session_state["parsed_dataset"] = None
                st.session_state["dataset_signature"] = base_sig + (None,)
                st.session_state["upload_error"] = str(exc)
                st.session_state["generated_bundle"] = None
            except Exception:
                st.session_state["parsed_dataset"] = None
                st.session_state["dataset_signature"] = base_sig + (None,)
                st.session_state["upload_error"] = (
                    "Unable to read the uploaded file. Please verify the file format."
                )
                st.session_state["generated_bundle"] = None
            if upload_succeeded:
                st.rerun()


def _render_top_toolbar() -> None:
    """Render the Navy Blue top toolbar with title and round white Download icon button."""
    with st.container(key="studio_top_bar", border=True):
        t_title, t_controls = st.columns([4.5, 0.5], vertical_alignment="center")
        with t_title:
            st.title(":material/monitoring: Process Parameter Analysis System")
        with t_controls:
            with st.container(key="header_controls"):
                bundle = st.session_state.get("generated_bundle")
                if bundle and bundle.get("pdf_bytes"):
                    dt: datetime = bundle["generated_at"]
                    stem = bundle["dataset_filename"].rsplit(".", 1)[0].replace(" ", "_")
                    st.download_button(
                        label="",
                        icon=":material/download:",
                        data=bundle["pdf_bytes"],
                        file_name=f"Process_Parameter_Analysis_Report_{stem}_{dt.strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        type="secondary",
                        help="Download PDF report",
                        key="top_download_pdf_btn",
                    )
                else:
                    st.button(
                        "",
                        icon=":material/download:",
                        disabled=True,
                        type="secondary",
                        help="Download PDF report",
                        key="top_download_pdf_disabled",
                    )


def _render_left_data_pane() -> None:
    """Left pane dedicated cleanly to uploading/removing the dataset."""
    with st.container(key="left_pane_card", border=True):
        st.subheader(":material/cloud_upload: Upload Dataset")
        with st.container(key="left_pane_scroll", border=False):
            uploaded_file = st.file_uploader(
                "Upload Dataset",
                type=["csv", "xlsx", "xls"],
                key="dataset_uploader",
                label_visibility="collapsed",
            )
            _process_upload(uploaded_file)

            if st.session_state.get("upload_error"):
                st.error(st.session_state["upload_error"])


def _render_right_fields_pane(dataset: ParsedDataset | None) -> bool:
    """Right pane for Graph Fields & Properties configuration (disabled until dataset is uploaded)."""
    generate_clicked = False
    is_disabled = dataset is None

    with st.container(key="right_pane_card", border=True):
        st.subheader(":material/tune: Fields & Properties")

        if dataset is not None:
            num_graphs = int(
                st.number_input(
                    "Graphs",
                    min_value=1,
                    max_value=20,
                    value=int(st.session_state["num_graphs"]),
                    step=1,
                    key="num_graphs_input",
                )
            )
            st.session_state["num_graphs"] = num_graphs
            if int(st.session_state["active_graph_idx"]) > num_graphs:
                st.session_state["active_graph_idx"] = num_graphs

            if num_graphs > 1:
                graph_options = list(range(1, num_graphs + 1))
                if num_graphs <= 4:
                    active_idx = int(
                        st.radio(
                            "Configure Graph",
                            options=graph_options,
                            index=graph_options.index(int(st.session_state["active_graph_idx"])),
                            format_func=lambda i: f"Graph {i}",
                            horizontal=True,
                            key="active_graph_switcher",
                        )
                    )
                else:
                    active_idx = int(
                        st.selectbox(
                            "Configure Graph",
                            options=graph_options,
                            index=graph_options.index(int(st.session_state["active_graph_idx"])),
                            format_func=lambda i: f"Graph {i}",
                            key="active_graph_switcher_select",
                        )
                    )
                st.session_state["active_graph_idx"] = active_idx
            else:
                st.session_state["active_graph_idx"] = 1

            idx = int(st.session_state["active_graph_idx"])
            cfg = _ensure_graph_config(dataset, idx)

            params = dataset.numeric_parameters
            col_id_to_label = {p.col_id: p.dropdown_label for p in params}
            col_ids = [p.col_id for p in params]

            title_widget_key = f"g_{idx}_title_input"
            x_select_key = f"g_{idx}_x_select"
            y_select_key = f"g_{idx}_y_select"
            extra_y_key = f"g_{idx}_extra_y_select"
            dual_y_key = f"g_{idx}_dual_y"
            key_prefix = f"g_{idx}_"

            # Keep extra_y list clean if primary Y changed
            raw_x = st.session_state.get(x_select_key, cfg["x_col_id"])
            pending_x = raw_x if raw_x in col_ids else None
            raw_y = st.session_state.get(y_select_key, cfg["y_col_id"])
            pending_y = raw_y if raw_y in col_ids else None

            if extra_y_key in st.session_state:
                st.session_state[extra_y_key] = [
                    cid
                    for cid in st.session_state[extra_y_key]
                    if cid in col_ids and cid != pending_y
                ]
            else:
                st.session_state[extra_y_key] = [
                    cid for cid in cfg.get("extra_y_col_ids", []) if cid in col_ids and cid != pending_y
                ]

            pending_extra_y = st.session_state[extra_y_key] if pending_y is not None else []
            pending_y_group = (
                tuple([pending_y] + pending_extra_y) if pending_y is not None else ()
            )

            # Auto-fill Graph Title as "<Y> vs <X>" (or "<Y1> & <Y2> vs <X>") when X or Y selection changes
            if pending_x != cfg.get("last_x_col_id") or pending_y_group != cfg.get("last_y_group"):
                current_title = st.session_state.get(title_widget_key, cfg["title"])
                if pending_x is not None and pending_y_group:
                    y_metas = [dataset.get_param(cid) for cid in pending_y_group]
                    new_suggested = suggest_multi_graph_title(
                        dataset.get_param(pending_x),
                        y_metas,
                    )
                    if current_title.strip() == "" or current_title == cfg.get("last_suggested_title", ""):
                        cfg["title"] = new_suggested
                        st.session_state[title_widget_key] = new_suggested
                    cfg["last_suggested_title"] = new_suggested
                else:
                    if current_title == cfg.get("last_suggested_title", ""):
                        cfg["title"] = ""
                        st.session_state[title_widget_key] = ""
                    cfg["last_suggested_title"] = ""
                cfg["last_x_col_id"] = pending_x
                cfg["last_y_group"] = pending_y_group

            if title_widget_key not in st.session_state:
                st.session_state[title_widget_key] = cfg["title"]
            if f"{key_prefix}type_select" not in st.session_state:
                st.session_state[f"{key_prefix}type_select"] = cfg["graph_type"]
            if f"{key_prefix}color_picker" not in st.session_state:
                st.session_state[f"{key_prefix}color_picker"] = cfg["color"]
            if dual_y_key not in st.session_state:
                st.session_state[dual_y_key] = cfg.get("enable_dual_y", True)
            if x_select_key not in st.session_state or (
                st.session_state[x_select_key] is not None
                and st.session_state[x_select_key] not in col_ids
            ):
                st.session_state[x_select_key] = (
                    cfg["x_col_id"] if cfg["x_col_id"] in col_ids else None
                )
            if y_select_key not in st.session_state or (
                st.session_state[y_select_key] is not None
                and st.session_state[y_select_key] not in col_ids
            ):
                st.session_state[y_select_key] = (
                    cfg["y_col_id"] if cfg["y_col_id"] in col_ids else None
                )
            if f"{key_prefix}range_axis" not in st.session_state:
                st.session_state[f"{key_prefix}range_axis"] = cfg["range_axis"]
            if f"{key_prefix}start_range" not in st.session_state:
                st.session_state[f"{key_prefix}start_range"] = cfg["start_range"]
            if f"{key_prefix}end_range" not in st.session_state:
                st.session_state[f"{key_prefix}end_range"] = cfg["end_range"]
        else:
            st.number_input(
                "Graphs",
                min_value=1,
                max_value=20,
                value=1,
                step=1,
                disabled=True,
                key="preview_num_graphs_input",
            )
            idx = 1
            cfg = _default_graph_config(1)
            col_id_to_label = {}
            col_ids = []
            key_prefix = "preview_"
            title_widget_key = "preview_title_input"
            x_select_key = "preview_x_select"
            y_select_key = "preview_y_select"
            extra_y_key = "preview_extra_y_select"
            dual_y_key = "preview_dual_y"

        tab_fields, tab_props = st.tabs(
            [":material/view_column: Fields", ":material/settings: Properties"]
        )

        with tab_fields:
            cfg["title"] = st.text_input(
                ":material/title: Graph Title",
                key=title_widget_key,
                placeholder="Enter the name",
                disabled=is_disabled,
            )

            t_col, c_col = st.columns([1.8, 0.9])
            with t_col:
                cfg["graph_type"] = st.selectbox(
                    ":material/bar_chart: Graph Type",
                    options=list(GRAPH_TYPES),
                    key=f"{key_prefix}type_select",
                    disabled=is_disabled,
                )
            with c_col:
                cfg["color"] = st.color_picker(
                    ":material/palette: Color",
                    value=cfg["color"] if is_disabled else None,
                    key=f"{key_prefix}color_picker",
                    disabled=is_disabled,
                ) if is_disabled else st.color_picker(
                    ":material/palette: Color",
                    key=f"{key_prefix}color_picker",
                )

            selected_x = st.selectbox(
                ":material/swap_horiz: x-axis *",
                options=col_ids,
                index=None,
                format_func=lambda cid: col_id_to_label[cid],
                placeholder="Select X-axis parameter",
                key=x_select_key,
                disabled=is_disabled,
            )

            selected_y = st.selectbox(
                ":material/show_chart: y-axis *",
                options=col_ids,
                index=None,
                format_func=lambda cid: col_id_to_label[cid],
                placeholder="Select Y-axis parameter",
                key=y_select_key,
                disabled=is_disabled,
            )

            extra_y_options = [cid for cid in col_ids if cid != selected_y]
            selected_extra_y = st.multiselect(
                ":material/playlist_add: Compare Y-axis (Optional)",
                options=extra_y_options,
                format_func=lambda cid: col_id_to_label[cid],
                placeholder="Add more Y parameters...",
                key=extra_y_key,
                disabled=is_disabled or selected_y is None,
            )

            cfg["x_col_id"] = selected_x
            cfg["y_col_id"] = selected_y
            cfg["extra_y_col_ids"] = list(selected_extra_y) if selected_y is not None else []

            if dataset is not None and cfg["extra_y_col_ids"]:
                distinct_units = {
                    dataset.get_param(cid).unit for cid in [selected_y] + cfg["extra_y_col_ids"]
                }
                if len(distinct_units) == 2:
                    cfg["enable_dual_y"] = st.checkbox(
                        "Dual Y-axis (separate scales by unit)",
                        key=dual_y_key,
                    )

            st.divider()
            cfg["range_axis"] = st.selectbox(
                "Range Parameter",
                options=["X-axis", "Y-axis"],
                key=f"{key_prefix}range_axis",
                disabled=is_disabled,
            )
            rc1, rc2 = st.columns(2)
            with rc1:
                cfg["start_range"] = st.text_input(
                    "Start Range",
                    placeholder="Optional",
                    key=f"{key_prefix}start_range",
                    disabled=is_disabled,
                )
            with rc2:
                cfg["end_range"] = st.text_input(
                    "End Range",
                    placeholder="Optional",
                    key=f"{key_prefix}end_range",
                    disabled=is_disabled,
                )

            if dataset is not None:
                target_col_id = selected_x if cfg["range_axis"] == "X-axis" else selected_y
                if target_col_id is not None:
                    target_series = pd.to_numeric(
                        dataset.dataframe[target_col_id],
                        errors="coerce",
                    ).dropna()
                    target_meta = dataset.get_param(target_col_id)
                    if not target_series.empty:
                        st.caption(
                            f"Available: {format_number(float(target_series.min()))} to "
                            f"{format_number(float(target_series.max()))} {target_meta.unit}"
                        )

        with tab_props:
            st.caption(f"Graph {idx} — Abnormal Variation Detection")
            y_unit_suffix = (
                f" ({dataset.get_param(cfg['y_col_id']).unit})"
                if dataset is not None and cfg["y_col_id"] is not None
                else ""
            )

            if dataset is not None:
                if f"{key_prefix}en_thresh" not in st.session_state:
                    st.session_state[f"{key_prefix}en_thresh"] = cfg["enable_threshold"]
                if f"{key_prefix}upper_thresh" not in st.session_state:
                    st.session_state[f"{key_prefix}upper_thresh"] = cfg["upper_threshold"]
                if f"{key_prefix}lower_thresh" not in st.session_state:
                    st.session_state[f"{key_prefix}lower_thresh"] = cfg["lower_threshold"]
                if f"{key_prefix}en_sudden" not in st.session_state:
                    st.session_state[f"{key_prefix}en_sudden"] = cfg["enable_sudden_change"]
                if f"{key_prefix}sudden_val" not in st.session_state:
                    st.session_state[f"{key_prefix}sudden_val"] = cfg["sudden_change_threshold"]
                if f"{key_prefix}en_std" not in st.session_state:
                    st.session_state[f"{key_prefix}en_std"] = cfg["enable_std_deviation"]
                if f"{key_prefix}std_k" not in st.session_state:
                    st.session_state[f"{key_prefix}std_k"] = cfg["std_multiplier"]

            cfg["enable_threshold"] = st.checkbox(
                "Threshold Limits",
                key=f"{key_prefix}en_thresh",
                disabled=is_disabled,
            )
            cfg["upper_threshold"] = st.text_input(
                f"Upper Limit{y_unit_suffix}",
                disabled=is_disabled or not cfg["enable_threshold"],
                key=f"{key_prefix}upper_thresh",
            )
            cfg["lower_threshold"] = st.text_input(
                f"Lower Limit{y_unit_suffix}",
                disabled=is_disabled or not cfg["enable_threshold"],
                key=f"{key_prefix}lower_thresh",
            )

            cfg["enable_sudden_change"] = st.checkbox(
                "Sudden Change",
                key=f"{key_prefix}en_sudden",
                disabled=is_disabled,
            )
            cfg["sudden_change_threshold"] = st.text_input(
                f"Change Threshold{y_unit_suffix}",
                disabled=is_disabled or not cfg["enable_sudden_change"],
                key=f"{key_prefix}sudden_val",
            )

            cfg["enable_std_deviation"] = st.checkbox(
                "Statistical Deviation",
                key=f"{key_prefix}en_std",
                disabled=is_disabled,
            )
            cfg["std_multiplier"] = st.text_input(
                "Sigma Multiplier (k)",
                value=cfg["std_multiplier"] if is_disabled else None,
                disabled=is_disabled or not cfg["enable_std_deviation"],
                key=f"{key_prefix}std_k",
            ) if is_disabled else st.text_input(
                "Sigma Multiplier (k)",
                disabled=not cfg["enable_std_deviation"],
                key=f"{key_prefix}std_k",
            )

        st.divider()
        generate_clicked = st.button(
            "Generate Graphs",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
            disabled=is_disabled,
            key="generate_graphs_btn",
        )

    return generate_clicked


def _run_generation_pipeline(dataset: ParsedDataset, num_graphs: int) -> None:
    items: list[ReportGraphItem] = []
    all_anomalies: list[AnomalyResult] = []
    errors: list[str] = []

    for idx in range(1, num_graphs + 1):
        cfg = _ensure_graph_config(dataset, idx)
        x_col_id = cfg.get("x_col_id")
        y_col_id = cfg.get("y_col_id")

        if x_col_id is None and y_col_id is None:
            errors.append(
                f"Graph {idx}: Please select both X-axis and Y-axis parameters before generating."
            )
            continue
        if x_col_id is not None and y_col_id is None:
            errors.append(
                f"Graph {idx}: Please select a Y-axis parameter. Plotting requires both X-axis and Y-axis."
            )
            continue
        if x_col_id is None and y_col_id is not None:
            errors.append(
                f"Graph {idx}: Please select an X-axis parameter. Plotting requires both X-axis and Y-axis."
            )
            continue

        x_meta = dataset.get_param(x_col_id)
        y_meta = dataset.get_param(y_col_id)
        extra_y_ids: list[str] = [
            cid for cid in cfg.get("extra_y_col_ids", []) if cid != y_col_id
        ]
        all_y_metas = [y_meta] + [dataset.get_param(cid) for cid in extra_y_ids]
        title = (cfg["title"] or "").strip() or suggest_multi_graph_title(x_meta, all_y_metas)

        try:
            start_val = _parse_optional_float(cfg["start_range"], f"Graph {idx} Start Range")
            end_val = _parse_optional_float(cfg["end_range"], f"Graph {idx} End Range")
            apply_range = (start_val is not None) or (end_val is not None)

            filtered = filter_parameter_pair(
                dataset=dataset,
                x_col_id=x_meta.col_id,
                y_col_id=y_meta.col_id,
                range_axis=cfg["range_axis"],
                apply_range=apply_range,
                start_value=start_val,
                end_value=end_val,
            )

            upper_lim = (
                _parse_optional_float(cfg["upper_threshold"], f"Graph {idx} Upper Limit")
                if cfg["enable_threshold"]
                else None
            )
            lower_lim = (
                _parse_optional_float(cfg["lower_threshold"], f"Graph {idx} Lower Limit")
                if cfg["enable_threshold"]
                else None
            )
            if (
                cfg["enable_threshold"]
                and upper_lim is not None
                and lower_lim is not None
                and lower_lim > upper_lim
            ):
                raise ValueError(
                    f"Graph {idx}: Lower Limit ({lower_lim:g}) cannot exceed Upper Limit ({upper_lim:g})."
                )
            if cfg["enable_threshold"] and upper_lim is None and lower_lim is None:
                raise ValueError(
                    f"Graph {idx}: Enter at least an Upper or Lower Limit, or disable Threshold Limits."
                )

            sudden_lim = (
                _parse_optional_float(
                    cfg["sudden_change_threshold"], f"Graph {idx} Change Threshold"
                )
                if cfg["enable_sudden_change"]
                else None
            )
            if cfg["enable_sudden_change"] and (sudden_lim is None or sudden_lim <= 0):
                raise ValueError(f"Graph {idx}: Change Threshold must be positive.")

            std_k = (
                _parse_optional_float(cfg["std_multiplier"], f"Graph {idx} Sigma Multiplier")
                if cfg["enable_std_deviation"]
                else None
            )
            if cfg["enable_std_deviation"] and (std_k is None or std_k <= 0):
                raise ValueError(f"Graph {idx}: Sigma Multiplier must be positive.")

            anom_cfg = AnomalyConfig(
                enable_threshold=cfg["enable_threshold"],
                upper_threshold=upper_lim,
                lower_threshold=lower_lim,
                enable_sudden_change=cfg["enable_sudden_change"],
                sudden_change_threshold=sudden_lim,
                enable_std_deviation=cfg["enable_std_deviation"],
                std_multiplier=std_k,
            )

            stats = compute_statistics(
                filtered.x_values,
                filtered.y_values,
                x_meta=x_meta,
                y_meta=y_meta,
            )
            anomalies = detect_abnormal_variations(
                filtered.x_values,
                filtered.y_values,
                x_meta=x_meta,
                y_meta=y_meta,
                config=anom_cfg,
                graph_index=idx,
                graph_title=title,
            )
            analysis_text = generate_analysis_paragraph(
                stats=stats,
                x_meta=x_meta,
                y_meta=y_meta,
                anomalies=anomalies,
            )

            fig_num = len(items) + 1

            def _align_anomalies(anom_list: list[AnomalyResult]) -> list[AnomalyResult]:
                return [
                    AnomalyResult(
                        graph_index=fig_num,
                        graph_title=a.graph_title,
                        parameter_col_id=a.parameter_col_id,
                        parameter_name=a.parameter_name,
                        parameter_unit=a.parameter_unit,
                        x_parameter_name=a.x_parameter_name,
                        x_parameter_unit=a.x_parameter_unit,
                        x_value=a.x_value,
                        y_value=a.y_value,
                        method=a.method,
                        reason=a.reason,
                        row_position=a.row_position,
                    )
                    for a in anom_list
                ]

            aligned_anomalies = _align_anomalies(anomalies)
            all_fig_anomalies: list[AnomalyResult] = list(aligned_anomalies)

            # Build extra Y-series data (preserving exact row data and independent validity counts)
            primary_color = (cfg["color"] or "#0000FF").upper()
            extra_palette = [c for c in DEFAULT_PALETTE if c.upper() != primary_color]
            if not extra_palette:
                extra_palette = list(DEFAULT_PALETTE)

            extra_plot_series: list[ExtraSeriesData] = []
            extra_report_series: list[SeriesReportData] = []
            max_bar_count = len(filtered.x_values)
            neg_x_count = (
                int((filtered.x_values < 0).sum()) if is_time_like(x_meta) else 0
            )

            for e_idx, extra_cid in enumerate(extra_y_ids):
                extra_meta = dataset.get_param(extra_cid)
                if cfg["range_axis"] == "X-axis":
                    extra_filtered = filter_parameter_pair(
                        dataset=dataset,
                        x_col_id=x_meta.col_id,
                        y_col_id=extra_meta.col_id,
                        range_axis="X-axis",
                        apply_range=apply_range,
                        start_value=start_val,
                        end_value=end_val,
                    )
                    ex_vals = extra_filtered.x_values
                    ey_vals = extra_filtered.y_values
                    e_dropped = extra_filtered.dropped_invalid_rows
                else:
                    # Pair (X, extra Y) over the primary Y-filtered row subset
                    sub_df = dataset.dataframe.loc[filtered.df_filtered.index]
                    pair_df = pd.DataFrame(
                        {
                            "x": pd.to_numeric(sub_df[x_meta.col_id], errors="coerce"),
                            "y": pd.to_numeric(sub_df[extra_meta.col_id], errors="coerce"),
                        }
                    ).replace([float("inf"), float("-inf")], float("nan"))
                    valid_m = pair_df["x"].notna() & pair_df["y"].notna()
                    e_dropped = int((~valid_m).sum())
                    pair_df = pair_df.loc[valid_m]
                    if pair_df.empty:
                        raise DatasetValidationError(
                            f"No valid paired readings for {extra_meta.dropdown_label} in the filtered range."
                        )
                    ex_vals = pair_df["x"].to_numpy(dtype=float)
                    ey_vals = pair_df["y"].to_numpy(dtype=float)

                e_stats = compute_statistics(ex_vals, ey_vals, x_meta=x_meta, y_meta=extra_meta)
                e_anoms = _align_anomalies(
                    detect_abnormal_variations(
                        ex_vals,
                        ey_vals,
                        x_meta=x_meta,
                        y_meta=extra_meta,
                        config=anom_cfg,
                        graph_index=idx,
                        graph_title=title,
                    )
                )
                all_fig_anomalies.extend(e_anoms)
                max_bar_count = max(max_bar_count, len(ex_vals))
                if is_time_like(x_meta):
                    neg_x_count = max(neg_x_count, int((ex_vals < 0).sum()))

                series_color = extra_palette[e_idx % len(extra_palette)]
                extra_plot_series.append(
                    ExtraSeriesData(
                        x_values=ex_vals,
                        y_values=ey_vals,
                        y_meta=extra_meta,
                        color=series_color,
                    )
                )
                extra_report_series.append(
                    SeriesReportData(
                        y_meta=extra_meta,
                        stats=e_stats,
                        anomalies=e_anoms,
                        rows_plotted=len(ex_vals),
                        dropped_invalid_rows=e_dropped,
                        x_min=float(ex_vals.min()),
                        x_max=float(ex_vals.max()),
                        y_min=float(ey_vals.min()),
                        y_max=float(ey_vals.max()),
                    )
                )

            render_cfg = GraphRenderConfig(
                graph_index=idx,
                title=title,
                x_meta=x_meta,
                y_meta=y_meta,
                graph_type=cfg["graph_type"],
                color=cfg["color"],
            )
            image_bytes = render_parameter_graph(
                filtered.x_values,
                filtered.y_values,
                config=render_cfg,
                extra_series=extra_plot_series,
                dual_axis=bool(cfg.get("enable_dual_y", True)),
            )

            range_desc = (
                f"{filtered.range_axis} filtered [{format_number(filtered.start_value)} to {format_number(filtered.end_value)}]"
                if filtered.range_applied
                else f"full dataset ({filtered.total_paired_rows} points)"
            )

            x_min_val = float(filtered.x_values.min())
            x_max_val = float(filtered.x_values.max())
            y_min_val = float(filtered.y_values.min())
            y_max_val = float(filtered.y_values.max())
            bar_warning = (
                f"Bar Graph has {max_bar_count} bars (> 50). "
                "Bar graphs are intended for categories or small datasets; consider Line Graph or Scatter Plot."
                if cfg["graph_type"] == "Bar Graph" and max_bar_count > 50
                else None
            )

            items.append(
                ReportGraphItem(
                    figure_number=fig_num,
                    title=title,
                    graph_type=cfg["graph_type"],
                    x_meta=x_meta,
                    y_meta=y_meta,
                    image_bytes=image_bytes,
                    stats=stats,
                    analysis_paragraph=analysis_text,
                    anomalies=aligned_anomalies,
                    range_description=range_desc,
                    rows_plotted=len(filtered.x_values),
                    dropped_invalid_rows=filtered.dropped_invalid_rows,
                    x_min=x_min_val,
                    x_max=x_max_val,
                    y_min=y_min_val,
                    y_max=y_max_val,
                    negative_x_count=neg_x_count,
                    bar_count_warning=bar_warning,
                    extra_series=extra_report_series,
                )
            )
            all_anomalies.extend(all_fig_anomalies)
        except (DatasetValidationError, ValueError) as exc:
            errors.append(f"Graph {idx} ({title}): {exc}")
        except Exception as exc:
            errors.append(f"Graph {idx} ({title}): Unable to generate visualization ({exc}).")

    pdf_bytes: bytes | None = None
    pdf_error: str | None = None
    now_dt = datetime.now()
    if items:
        try:
            pdf_bytes = generate_pdf_report(
                dataset_filename=dataset.filename,
                items=items,
                all_anomalies=all_anomalies,
                analysis_dt=now_dt,
            )
        except Exception as exc:
            pdf_error = f"Unable to prepare the downloadable report ({exc})."

    st.session_state["generated_bundle"] = {
        "items": items,
        "all_anomalies": all_anomalies,
        "errors": errors,
        "pdf_bytes": pdf_bytes,
        "pdf_error": pdf_error,
        "generated_at": now_dt,
        "dataset_filename": dataset.filename,
    }


def _render_center_canvas(dataset: ParsedDataset | None) -> None:
    """Fixed center tabbed workspace with 3 equally spaced tabs and internal scrolling."""
    with st.container(key="center_pane_card", border=True):
        tab_viz, tab_stats, tab_anom = st.tabs(
            [
                ":material/bar_chart: Visualizations",
                ":material/analytics: Statistical Analysis",
                ":material/warning: Abnormal Variations",
            ]
        )

        bundle = st.session_state.get("generated_bundle")

        with tab_viz:
            _render_visualizations_grid(dataset, bundle)

        with tab_stats:
            _render_statistical_analysis(bundle)

        with tab_anom:
            _render_abnormal_variations(bundle)


def _render_figure_checks(item: ReportGraphItem) -> None:
    """Display exact plotted row counts, invalid-row notice, min/max bounds, and warnings."""
    x_min_s = f"{item.x_min:g}" if item.x_min is not None else "N/A"
    x_max_s = f"{item.x_max:g}" if item.x_max is not None else "N/A"
    y_min_s = f"{item.y_min:g}" if item.y_min is not None else "N/A"
    y_max_s = f"{item.y_max:g}" if item.y_max is not None else "N/A"

    st.caption(
        f"Rows plotted: {item.rows_plotted}  |  Invalid/missing rows: {item.dropped_invalid_rows}  |  "
        f"{item.x_meta.report_name} ({item.x_meta.unit}): [{x_min_s}, {x_max_s}]  |  "
        f"{item.y_meta.report_name} ({item.y_meta.unit}): [{y_min_s}, {y_max_s}]"
    )
    for es in item.extra_series:
        ey_min_s = f"{es.y_min:g}" if es.y_min is not None else "N/A"
        ey_max_s = f"{es.y_max:g}" if es.y_max is not None else "N/A"
        st.caption(
            f"Compare series — Rows plotted: {es.rows_plotted}  |  Invalid/missing rows: {es.dropped_invalid_rows}  |  "
            f"{es.y_meta.report_name} ({es.y_meta.unit}): [{ey_min_s}, {ey_max_s}]"
        )
    if item.negative_x_count > 0:
        st.info(
            f"Negative {item.x_meta.report_name} values detected ({item.negative_x_count} row(s), "
            f"min: {x_min_s} {item.x_meta.unit}) and kept unchanged."
        )
    if item.bar_count_warning:
        st.warning(item.bar_count_warning)


def _render_visualizations_grid(
    dataset: ParsedDataset | None,
    bundle: dict[str, Any] | None,
) -> None:
    if dataset is None:
        st.info("Upload a dataset in the left panel to begin.")
        return

    if bundle is None:
        st.info(
            "Select X-axis and Y-axis parameters in Fields & Properties, then click Generate Graphs."
        )
        return

    for err in bundle.get("errors", []):
        st.error(err)

    items: list[ReportGraphItem] = bundle.get("items", [])
    if not items:
        return

    if len(items) == 1:
        item = items[0]
        with st.container(border=True):
            st.subheader(f"Figure {item.figure_number}: {item.title}")
            st.image(item.image_bytes, width="stretch")
            _render_figure_checks(item)
        return

    # 2-column dashboard grid for 2+ graphs
    for row_start in range(0, len(items), 2):
        cols = st.columns(2, gap="medium")
        for offset in range(2):
            pos = row_start + offset
            if pos >= len(items):
                break
            item = items[pos]
            with cols[offset]:
                with st.container(border=True):
                    st.subheader(f"Figure {item.figure_number}: {item.title}")
                    st.image(item.image_bytes, width="stretch")
                    _render_figure_checks(item)


def _render_statistical_analysis(bundle: dict[str, Any] | None) -> None:
    if bundle is None:
        st.info("Generate graphs to view statistical analysis.")
        return

    for err in bundle.get("errors", []):
        st.error(err)

    items: list[ReportGraphItem] = bundle.get("items", [])
    if not items:
        return

    for item in items:
        series_list = [(item.y_meta, item.stats)] + [
            (es.y_meta, es.stats) for es in item.extra_series
        ]
        for s_meta, s in series_list:
            y_u = s.y_unit
            roc_avg = (
                f"{format_number(s.roc_mean)} {s.roc_unit}"
                if s.roc_applicable and s.roc_mean is not None
                else "N/A"
            )
            roc_peak = (
                f"{format_number(s.roc_max_signed)} {s.roc_unit}"
                if s.roc_applicable and s.roc_max_signed is not None
                else "N/A"
            )

            st.subheader(f"Figure {item.figure_number}: {s_meta.report_name} ({y_u})")
            row1 = st.columns(4, gap="small")
            row1[0].metric("Minimum", f"{format_number(s.min_val)} {y_u}")
            row1[1].metric("Maximum", f"{format_number(s.max_val)} {y_u}")
            row1[2].metric("Average", f"{format_number(s.mean_val)} {y_u}")
            row1[3].metric("Standard Deviation", f"{format_number(s.std_val)} {y_u}")

            row2 = st.columns(3, gap="small")
            row2[0].metric("Range", f"{format_number(s.value_range)} {y_u}")
            row2[1].metric("Average Rate of Change", roc_avg)
            row2[2].metric("Peak Rate of Change", roc_peak)

    st.subheader("Consolidated Statistical Summary")
    summary_rows = []
    for item in items:
        series_list = [(item.y_meta, item.stats)] + [
            (es.y_meta, es.stats) for es in item.extra_series
        ]
        for s_meta, s in series_list:
            summary_rows.append(
                {
                    "Figure": f"Figure {item.figure_number}",
                    "Parameter": s_meta.report_name,
                    "Unit": s.y_unit,
                    "Minimum": format_number(s.min_val),
                    "Maximum": format_number(s.max_val),
                    "Average": format_number(s.mean_val),
                    "Standard Deviation": format_number(s.std_val),
                    "Range": format_number(s.value_range),
                    "Average Rate of Change": (
                        f"{format_number(s.roc_mean)} {s.roc_unit}"
                        if s.roc_applicable and s.roc_mean is not None
                        else "N/A"
                    ),
                    "Peak Rate of Change": (
                        f"{format_number(s.roc_max_signed)} {s.roc_unit}"
                        if s.roc_applicable and s.roc_max_signed is not None
                        else "N/A"
                    ),
                }
            )
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)


def _render_abnormal_variations(bundle: dict[str, Any] | None) -> None:
    st.subheader("Abnormal Variation Results")
    if bundle is None:
        st.info("Generate graphs to inspect abnormal variation screening.")
        return

    for err in bundle.get("errors", []):
        st.error(err)

    if not bundle.get("items"):
        return

    all_anomalies: list[AnomalyResult] = bundle.get("all_anomalies", [])
    if not all_anomalies:
        st.success(
            "No potential abnormal variations were identified using the selected detection settings."
        )
        return

    st.warning(
        f"{len(all_anomalies)} potential abnormal variation(s) detected – Engineering review required."
    )

    rows = [
        {
            "Parameter": f"{a.parameter_name} ({a.parameter_unit})",
            "Measurement Value": f"{format_number(a.y_value)} {a.parameter_unit}",
            "Corresponding X-axis Value": f"{format_number(a.x_value)} {a.x_parameter_unit}",
            "Detection Method": a.method,
            "Reason for Detection": a.reason,
        }
        for a in all_anomalies
    ]
    df_anom = pd.DataFrame(rows)
    styled_df = df_anom.style.set_properties(
        **{"background-color": "#FEF6E7", "color": "#283548"}
    )
    st.dataframe(styled_df, width="stretch", hide_index=True)


def main() -> None:
    _init_session_state()
    inject_theme()

    _render_top_toolbar()

    left_col, center_col, right_col = st.columns([0.9, 2.7, 1.15], gap="small")

    with left_col:
        _render_left_data_pane()

    dataset_active: ParsedDataset | None = st.session_state.get("parsed_dataset")

    with right_col:
        right_gen_clicked = _render_right_fields_pane(dataset_active)

    if right_gen_clicked and dataset_active is not None:
        with st.spinner("Generating visualizations and report..."):
            _run_generation_pipeline(dataset_active, int(st.session_state["num_graphs"]))
        st.rerun()

    with center_col:
        _render_center_canvas(dataset_active)


if __name__ == "__main__":
    main()
