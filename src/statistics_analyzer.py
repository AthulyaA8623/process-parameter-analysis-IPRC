"""Statistical calculations, rate-of-change analysis, and dynamic narrative generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.anomaly_detector import AnomalyResult
from src.data_processor import ParameterMetadata, UNSPECIFIED_UNIT


@dataclass
class ParameterStatistics:
    """Comprehensive statistical results for a selected Y-axis parameter over X."""

    count: int
    x_start: float
    x_end: float
    x_min: float
    x_max: float
    min_val: float
    min_at_x: float
    max_val: float
    max_at_x: float
    mean_val: float
    std_val: float
    value_range: float
    net_change: float
    percent_change: float | None
    trend_direction: str
    slope: float | None
    roc_applicable: bool
    roc_unit: str
    roc_mean: float | None
    roc_net: float | None
    roc_max_abs: float | None
    roc_max_signed: float | None
    roc_max_at_x: float | None
    zero_dx_count: int
    largest_step_delta: float | None
    largest_step_from_x: float | None
    largest_step_to_x: float | None
    y_unit: str
    x_unit: str


def format_number(value: float | None, precision: int = 4) -> str:
    """Format floating point numbers cleanly without noisy trailing zeros."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "N/A"
    abs_val = abs(value)
    if abs_val != 0 and (abs_val >= 1e6 or abs_val < 1e-4):
        return f"{value:.{precision}e}"
    formatted = f"{value:.{precision}f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def format_unit_suffix(unit: str) -> str:
    """Return ' (<unit>)' or ''/' (unspecified unit)' consistently."""
    return f"({unit})"


def build_rate_of_change_unit(y_unit: str, x_unit: str) -> str:
    """Construct the rate-of-change unit string from Y and X units."""
    if y_unit == UNSPECIFIED_UNIT and x_unit == UNSPECIFIED_UNIT:
        return UNSPECIFIED_UNIT
    y_part = "unit" if y_unit == UNSPECIFIED_UNIT else y_unit
    x_part = "unit" if x_unit == UNSPECIFIED_UNIT else x_unit
    return f"{y_part}/{x_part}"


def compute_statistics(
    x_values: np.ndarray,
    y_values: np.ndarray,
    x_meta: ParameterMetadata,
    y_meta: ParameterMetadata,
) -> ParameterStatistics:
    """Compute required statistical metrics and non-uniform rate of change."""
    n = len(y_values)
    if n == 0:
        raise ValueError("Cannot compute statistics on an empty dataset.")

    x_arr = np.asarray(x_values, dtype=float)
    y_arr = np.asarray(y_values, dtype=float)

    min_idx = int(np.argmin(y_arr))
    max_idx = int(np.argmax(y_arr))

    min_val = float(y_arr[min_idx])
    max_val = float(y_arr[max_idx])
    min_at_x = float(x_arr[min_idx])
    max_at_x = float(x_arr[max_idx])

    mean_val = float(np.mean(y_arr))
    std_val = float(np.std(y_arr, ddof=1)) if n > 1 else 0.0
    value_range = float(max_val - min_val)

    x_start = float(x_arr[0])
    x_end = float(x_arr[-1])
    x_min = float(np.min(x_arr))
    x_max = float(np.max(x_arr))

    net_change = float(y_arr[-1] - y_arr[0])
    percent_change: float | None = None
    if n > 1 and abs(y_arr[0]) > 1e-12:
        percent_change = float((net_change / abs(y_arr[0])) * 100.0)

    # Trend classification using linear regression slope + net change relative to range/std
    slope: float | None = None
    if n >= 2 and np.ptp(x_arr) > 1e-12:
        # Center x for numerical stability
        x_centered = x_arr - np.mean(x_arr)
        denom = float(np.dot(x_centered, x_centered))
        if denom > 1e-18:
            slope = float(np.dot(x_centered, y_arr - mean_val) / denom)

    if n < 2 or value_range <= 1e-12:
        trend_direction = "constant / steady"
    else:
        # Compare linear trend magnitude across the X span against overall variation
        x_span = float(x_max - x_min)
        projected_change = (slope * x_span) if slope is not None else net_change
        rel_shift = abs(projected_change) / value_range if value_range > 0 else 0.0
        if rel_shift < 0.08:
            trend_direction = "relatively stable with fluctuations" if std_val > 0 else "steady"
        elif projected_change > 0:
            trend_direction = "overall increasing"
        else:
            trend_direction = "overall decreasing"

    # Rate of change using consecutive differences: (y[i] - y[i-1]) / (x[i] - x[i-1])
    roc_unit = build_rate_of_change_unit(y_meta.unit, x_meta.unit)
    roc_mean: float | None = None
    roc_net: float | None = None
    roc_max_abs: float | None = None
    roc_max_signed: float | None = None
    roc_max_at_x: float | None = None
    zero_dx_count = 0
    roc_applicable = False

    largest_step_delta: float | None = None
    largest_step_from_x: float | None = None
    largest_step_to_x: float | None = None

    if n >= 2:
        dy = np.diff(y_arr)
        dx = np.diff(x_arr)

        abs_dy = np.abs(dy)
        step_idx = int(np.argmax(abs_dy))
        largest_step_delta = float(dy[step_idx])
        largest_step_from_x = float(x_arr[step_idx])
        largest_step_to_x = float(x_arr[step_idx + 1])

        nonzero_mask = np.abs(dx) > 1e-12
        zero_dx_count = int((~nonzero_mask).sum())

        if np.any(nonzero_mask):
            roc_applicable = True
            valid_rates = dy[nonzero_mask] / dx[nonzero_mask]
            valid_indices = np.where(nonzero_mask)[0]

            roc_mean = float(np.mean(valid_rates))
            abs_rates = np.abs(valid_rates)
            max_rate_local_idx = int(np.argmax(abs_rates))
            orig_pair_idx = int(valid_indices[max_rate_local_idx])

            roc_max_abs = float(abs_rates[max_rate_local_idx])
            roc_max_signed = float(valid_rates[max_rate_local_idx])
            roc_max_at_x = float(x_arr[orig_pair_idx + 1])

            total_dx = x_end - x_start
            if abs(total_dx) > 1e-12:
                roc_net = float(net_change / total_dx)

    return ParameterStatistics(
        count=n,
        x_start=x_start,
        x_end=x_end,
        x_min=x_min,
        x_max=x_max,
        min_val=min_val,
        min_at_x=min_at_x,
        max_val=max_val,
        max_at_x=max_at_x,
        mean_val=mean_val,
        std_val=std_val,
        value_range=value_range,
        net_change=net_change,
        percent_change=percent_change,
        trend_direction=trend_direction,
        slope=slope,
        roc_applicable=roc_applicable,
        roc_unit=roc_unit,
        roc_mean=roc_mean,
        roc_net=roc_net,
        roc_max_abs=roc_max_abs,
        roc_max_signed=roc_max_signed,
        roc_max_at_x=roc_max_at_x,
        zero_dx_count=zero_dx_count,
        largest_step_delta=largest_step_delta,
        largest_step_from_x=largest_step_from_x,
        largest_step_to_x=largest_step_to_x,
        y_unit=y_meta.unit,
        x_unit=x_meta.unit,
    )


def generate_analysis_paragraph(
    stats: ParameterStatistics,
    x_meta: ParameterMetadata,
    y_meta: ParameterMetadata,
    anomalies: list[AnomalyResult] | None = None,
) -> str:
    """Generate a data-driven technical analysis paragraph from actual computed metrics."""
    y_name = y_meta.report_name
    y_u = y_meta.unit
    x_name = x_meta.report_name
    x_u = x_meta.unit

    parts: list[str] = []

    # 1. Scope and overall trend
    span_text = (
        f"Across {stats.count} valid measurement readings of {y_name} ({y_u}) "
        f"evaluated against {x_name} ({x_u}) from {format_number(stats.x_min)} {x_u} "
        f"to {format_number(stats.x_max)} {x_u}, the parameter exhibited an {stats.trend_direction} trend"
    )
    if stats.count >= 2:
        net_str = format_number(stats.net_change)
        sign = "+" if stats.net_change > 0 else ""
        pct_str = (
            f" ({sign}{format_number(stats.percent_change, 2)}%)"
            if stats.percent_change is not None
            else ""
        )
        span_text += (
            f", with a net change of {sign}{net_str} {y_u}{pct_str} "
            f"between the initial reading at {format_number(stats.x_start)} {x_u} "
            f"and the final reading at {format_number(stats.x_end)} {x_u}."
        )
    else:
        span_text += "."
    parts.append(span_text)

    # 2. Min, Max, Average, Range, Std Dev
    parts.append(
        f"The recorded values ranged from a minimum of {format_number(stats.min_val)} {y_u} "
        f"(at {x_name} = {format_number(stats.min_at_x)} {x_u}) to a maximum of "
        f"{format_number(stats.max_val)} {y_u} (at {x_name} = {format_number(stats.max_at_x)} {x_u}), "
        f"giving an overall span of {format_number(stats.value_range)} {y_u}. "
        f"The mean value was {format_number(stats.mean_val)} {y_u} with a standard deviation of "
        f"{format_number(stats.std_val)} {y_u}."
    )

    # 3. Significant step changes and rate of change
    if stats.largest_step_delta is not None and stats.largest_step_from_x is not None and stats.largest_step_to_x is not None:
        step_sign = "+" if stats.largest_step_delta > 0 else ""
        step_sentence = (
            f"The largest single consecutive variation was {step_sign}{format_number(stats.largest_step_delta)} {y_u}, "
            f"occurring between {x_name} = {format_number(stats.largest_step_from_x)} {x_u} "
            f"and {format_number(stats.largest_step_to_x)} {x_u}."
        )
        parts.append(step_sentence)

    if stats.roc_applicable and stats.roc_mean is not None and stats.roc_max_signed is not None:
        roc_sentence = (
            f"Based on actual consecutive intervals, the average rate of change was "
            f"{format_number(stats.roc_mean)} {stats.roc_unit}"
        )
        if stats.roc_net is not None:
            roc_sentence += f" (overall net rate: {format_number(stats.roc_net)} {stats.roc_unit})"
        roc_sentence += (
            f", with a peak rate of change of {format_number(stats.roc_max_signed)} {stats.roc_unit} "
            f"observed at {x_name} = {format_number(stats.roc_max_at_x)} {x_u}."
        )
        if stats.zero_dx_count > 0:
            roc_sentence += (
                f" Note that {stats.zero_dx_count} consecutive interval(s) had identical {x_name} values "
                "and were excluded from instantaneous rate-of-change division."
            )
        parts.append(roc_sentence)
    elif stats.count >= 2:
        parts.append(
            f"Rate of change could not be evaluated because consecutive {x_name} readings had zero difference."
        )

    # 4. Potential abnormal variations
    if anomalies:
        methods = sorted({a.method for a in anomalies})
        parts.append(
            f"Abnormal variation screening flagged {len(anomalies)} reading(s) via "
            f"{', '.join(methods)}: Potential abnormal variation detected – Engineering review required."
        )
    else:
        parts.append(
            "No potential abnormal variations were identified under the active detection settings."
        )

    return " ".join(parts)
