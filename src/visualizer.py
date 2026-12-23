"""Matplotlib visualization generator matching plain default Matplotlib styling."""

from __future__ import annotations

import io
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from src.data_processor import ParameterMetadata


GRAPH_TYPES = ("Line Graph", "Bar Graph", "Scatter Plot", "Area Graph")

DEFAULT_PALETTE = (
    "#0000FF",  # Standard Matplotlib blue
    "#D62728",  # Red
    "#2CA02C",  # Green
    "#FF7F0E",  # Orange
    "#9467BD",  # Purple
    "#8C564B",  # Brown
    "#E377C2",  # Pink
    "#17BECF",  # Cyan
)


@dataclass(frozen=True)
class ExtraSeriesData:
    """Additional Y-series plotted alongside the primary Y-axis on the same figure."""

    x_values: np.ndarray
    y_values: np.ndarray
    y_meta: ParameterMetadata
    color: str


@dataclass(frozen=True)
class GraphRenderConfig:
    """Configuration needed to render a single or multi-series process parameter graph."""

    graph_index: int
    title: str
    x_meta: ParameterMetadata
    y_meta: ParameterMetadata
    graph_type: str
    color: str


def suggest_graph_title(
    x_meta: ParameterMetadata,
    y_meta: ParameterMetadata,
) -> str:
    """Generate a default title in '<Y> vs <X>' format based on selected X and Y parameters."""
    return f"{y_meta.display_name} vs {x_meta.display_name}"


def suggest_multi_graph_title(
    x_meta: ParameterMetadata,
    y_metas: list[ParameterMetadata],
) -> str:
    """Generate a clean default title for one or more Y parameters vs X."""
    if not y_metas:
        return x_meta.display_name
    if len(y_metas) == 1:
        return suggest_graph_title(x_meta, y_metas[0])
    if len(y_metas) == 2:
        return f"{y_metas[0].display_name} & {y_metas[1].display_name} vs {x_meta.display_name}"
    if len(y_metas) == 3:
        return (
            f"{y_metas[0].display_name}, {y_metas[1].display_name} & "
            f"{y_metas[2].display_name} vs {x_meta.display_name}"
        )
    return (
        f"{y_metas[0].display_name}, {y_metas[1].display_name} "
        f"(+{len(y_metas) - 2} more) vs {x_meta.display_name}"
    )


def is_time_like(meta: ParameterMetadata) -> bool:
    """Return True if a parameter represents elapsed or recorded time."""
    name_l = meta.original_name.lower()
    unit_l = meta.unit.lower()
    return (
        "time" in name_l
        or name_l in {"t", "ts", "sec", "secs"}
        or unit_l in {"s", "sec", "ms", "us", "min", "h", "hr", "hrs"}
    )


def _prepare_line_order(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    x_meta: ParameterMetadata,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep original row order, or sort (x, y) pairs together by time when x-axis is time."""
    if len(x_arr) > 1 and is_time_like(x_meta):
        diffs = np.diff(x_arr)
        if not bool(np.all(diffs >= 0)):
            order = np.argsort(x_arr, kind="mergesort")
            return x_arr[order], y_arr[order]
    return x_arr, y_arr


def _compute_bar_width(x_arr: np.ndarray) -> float:
    """Compute a readable bar width from X-axis spacing."""
    if len(x_arr) <= 1:
        return 0.6
    unique_sorted = np.unique(np.sort(x_arr))
    if len(unique_sorted) <= 1:
        return 0.6
    diffs = np.diff(unique_sorted)
    pos_diffs = diffs[diffs > 0]
    if len(pos_diffs) == 0:
        return 0.6
    median_step = float(np.median(pos_diffs))
    return max(median_step * 0.72, 1e-9)


def _style_axis_common(ax: plt.Axes) -> None:
    """Apply plain Matplotlib white background, thin black borders, and outward black ticks."""
    ax.set_facecolor("white")
    ax.grid(False)
    for spine_name in ("top", "right", "bottom", "left"):
        ax.spines[spine_name].set_visible(True)
        ax.spines[spine_name].set_color("black")
        ax.spines[spine_name].set_linewidth(0.8)
    ax.tick_params(
        axis="both",
        which="both",
        direction="out",
        colors="black",
        labelcolor="black",
        labelsize=10,
    )
    fmt = ticker.ScalarFormatter(useOffset=False)
    fmt.set_scientific(True)
    fmt.set_powerlimits((-4, 6))
    ax.yaxis.set_major_formatter(fmt)
    ax.margins(x=0.05, y=0.05)


def _plot_series_on_axis(
    ax: plt.Axes,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    x_meta: ParameterMetadata,
    y_meta: ParameterMetadata,
    graph_type: str,
    color: str,
    label: str | None = None,
    bar_offset: float = 0.0,
    bar_width_override: float | None = None,
) -> None:
    """Render a single (X, Y) series onto the target Matplotlib Axes."""
    if graph_type == "Line Graph":
        px, py = _prepare_line_order(x_arr, y_arr, x_meta)
        show_markers = len(px) <= 50
        ax.plot(
            px,
            py,
            color=color,
            linestyle="-",
            linewidth=1.5,
            marker="o" if show_markers else None,
            markersize=6 if show_markers else 0,
            markerfacecolor=color,
            markeredgecolor=color,
            label=label,
        )
    elif graph_type == "Area Graph":
        px, py = _prepare_line_order(x_arr, y_arr, x_meta)
        baseline = float(np.min(py))
        ax.plot(px, py, color=color, linestyle="-", linewidth=1.5, label=label)
        ax.fill_between(px, py, baseline, color=color, alpha=0.22)
    elif graph_type == "Bar Graph":
        bw = bar_width_override if bar_width_override is not None else _compute_bar_width(x_arr)
        ax.bar(
            x_arr + bar_offset,
            y_arr,
            width=bw,
            color=color,
            edgecolor="black" if len(x_arr) <= 50 else color,
            linewidth=0.5,
            label=label,
        )
    elif graph_type == "Scatter Plot":
        marker_size = 24 if len(x_arr) <= 150 else (12 if len(x_arr) <= 1000 else 6)
        ax.scatter(
            x_arr,
            y_arr,
            color=color,
            s=marker_size,
            edgecolors="none",
            label=label,
        )
    else:
        raise ValueError(f"Unsupported graph type: {graph_type}")


def render_parameter_graph(
    x_values: np.ndarray,
    y_values: np.ndarray,
    config: GraphRenderConfig,
    dpi: int = 150,
    figsize: tuple[float, float] = (8.0, 6.0),
    extra_series: list[ExtraSeriesData] | None = None,
    dual_axis: bool = False,
) -> bytes:
    """Render a plain Matplotlib PNG graph supporting single or multi-parameter series."""
    if len(x_values) == 0 or len(y_values) == 0:
        raise ValueError("Cannot render a graph with zero data points.")

    x_arr = np.asarray(x_values, dtype=float)
    y_arr = np.asarray(y_values, dtype=float)

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("white")

    extra_list = extra_series or []
    all_series: list[tuple[np.ndarray, np.ndarray, ParameterMetadata, str]] = [
        (x_arr, y_arr, config.y_meta, config.color or "#0000FF")
    ]
    for s in extra_list:
        all_series.append(
            (
                np.asarray(s.x_values, dtype=float),
                np.asarray(s.y_values, dtype=float),
                s.y_meta,
                s.color,
            )
        )

    is_multi = len(all_series) > 1
    distinct_units: list[str] = []
    for _, _, ym, _ in all_series:
        if ym.unit not in distinct_units:
            distinct_units.append(ym.unit)

    use_dual_axis = is_multi and dual_axis and len(distinct_units) == 2
    primary_unit = config.y_meta.unit
    ax2: plt.Axes | None = ax.twinx() if use_dual_axis else None

    num_series = len(all_series)
    base_bw = _compute_bar_width(x_arr) if config.graph_type == "Bar Graph" else None
    sub_bw = (base_bw / num_series) if (base_bw is not None and is_multi) else base_bw

    for s_idx, (sx, sy, ym, s_color) in enumerate(all_series):
        target_ax = ax2 if (ax2 is not None and ym.unit != primary_unit) else ax
        lbl = f"{ym.report_name} ({ym.unit})" if is_multi else None
        offset = (
            ((s_idx - (num_series - 1) / 2.0) * sub_bw)
            if (is_multi and sub_bw is not None and config.graph_type == "Bar Graph")
            else 0.0
        )
        _plot_series_on_axis(
            ax=target_ax,
            x_arr=sx,
            y_arr=sy,
            x_meta=config.x_meta,
            y_meta=ym,
            graph_type=config.graph_type,
            color=s_color,
            label=lbl,
            bar_offset=offset,
            bar_width_override=sub_bw,
        )

    x_label = f"{config.x_meta.report_name} ({config.x_meta.unit})"
    if not is_multi:
        y_label = f"{config.y_meta.report_name} ({config.y_meta.unit})"
    elif use_dual_axis:
        left_names = [ym.report_name for _, _, ym, _ in all_series if ym.unit == primary_unit]
        right_unit = [u for u in distinct_units if u != primary_unit][0]
        right_names = [ym.report_name for _, _, ym, _ in all_series if ym.unit == right_unit]
        y_label = f"{', '.join(left_names)} ({primary_unit})"
        y2_label = f"{', '.join(right_names)} ({right_unit})"
    elif len(distinct_units) == 1:
        y_names = [ym.report_name for _, _, ym, _ in all_series]
        y_label = (
            f"{', '.join(y_names)} ({primary_unit})"
            if len(y_names) <= 3
            else f"Parameter Value ({primary_unit})"
        )
    else:
        y_label = "Parameter Value"

    all_y_metas = [ym for _, _, ym, _ in all_series]
    title_text = config.title.strip() or suggest_multi_graph_title(config.x_meta, all_y_metas)
    ax.set_title(
        title_text,
        fontsize=12,
        fontweight="normal",
        color="black",
        loc="center",
    )
    ax.set_xlabel(x_label, fontsize=11, fontweight="normal", color="black")
    ax.set_ylabel(y_label, fontsize=11, fontweight="normal", color="black")

    _style_axis_common(ax)
    x_formatter = ticker.ScalarFormatter(useOffset=False)
    x_formatter.set_scientific(True)
    x_formatter.set_powerlimits((-4, 6))
    ax.xaxis.set_major_formatter(x_formatter)

    if ax2 is not None:
        _style_axis_common(ax2)
        ax2.set_ylabel(y2_label, fontsize=11, fontweight="normal", color="black")
        ax2.yaxis.set_label_position("right")
        ax2.yaxis.tick_right()

    if is_multi:
        handles1, labels1 = ax.get_legend_handles_labels()
        if ax2 is not None:
            handles2, labels2 = ax2.get_legend_handles_labels()
            handles = handles1 + handles2
            labels = labels1 + labels2
        else:
            handles, labels = handles1, labels1
        if handles:
            ax.legend(
                handles,
                labels,
                loc="best",
                frameon=True,
                facecolor="white",
                edgecolor="black",
                fontsize=9,
            )

    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
