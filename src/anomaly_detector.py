"""Potential abnormal variation detection across threshold, sudden-change, and statistical rules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data_processor import ParameterMetadata


STANDARD_ANOMALY_MESSAGE = (
    "Potential abnormal variation detected \u2013 Engineering review required."
)


@dataclass(frozen=True)
class AnomalyConfig:
    """User-configured abnormal variation detection criteria for a graph/parameter."""

    enable_threshold: bool = False
    upper_threshold: float | None = None
    lower_threshold: float | None = None
    enable_sudden_change: bool = False
    sudden_change_threshold: float | None = None
    enable_std_deviation: bool = False
    std_multiplier: float | None = 3.0


@dataclass(frozen=True)
class AnomalyResult:
    """A single flagged potential abnormal variation."""

    graph_index: int
    graph_title: str
    parameter_col_id: str
    parameter_name: str
    parameter_unit: str
    x_parameter_name: str
    x_parameter_unit: str
    x_value: float
    y_value: float
    method: str
    reason: str
    row_position: int


def _fmt(val: float) -> str:
    abs_val = abs(val)
    if abs_val != 0 and (abs_val >= 1e6 or abs_val < 1e-4):
        return f"{val:.4e}"
    text = f"{val:.4f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def detect_abnormal_variations(
    x_values: np.ndarray,
    y_values: np.ndarray,
    x_meta: ParameterMetadata,
    y_meta: ParameterMetadata,
    config: AnomalyConfig,
    graph_index: int = 1,
    graph_title: str = "",
) -> list[AnomalyResult]:
    """Run configured abnormal variation checks on paired filtered readings."""
    results: list[AnomalyResult] = []
    n = len(y_values)
    if n == 0:
        return results

    x_arr = np.asarray(x_values, dtype=float)
    y_arr = np.asarray(y_values, dtype=float)
    y_unit = y_meta.unit

    # A. User-Defined Threshold Detection
    if config.enable_threshold:
        upper = config.upper_threshold
        lower = config.lower_threshold
        for i in range(n):
            val = float(y_arr[i])
            x_val = float(x_arr[i])
            if upper is not None and val > upper:
                results.append(
                    AnomalyResult(
                        graph_index=graph_index,
                        graph_title=graph_title,
                        parameter_col_id=y_meta.col_id,
                        parameter_name=y_meta.report_name,
                        parameter_unit=y_unit,
                        x_parameter_name=x_meta.report_name,
                        x_parameter_unit=x_meta.unit,
                        x_value=x_val,
                        y_value=val,
                        method="User-Defined Threshold",
                        reason=(
                            f"{STANDARD_ANOMALY_MESSAGE} "
                            f"Value {_fmt(val)} {y_unit} exceeds configured upper limit ({_fmt(upper)} {y_unit})."
                        ),
                        row_position=i,
                    )
                )
            elif lower is not None and val < lower:
                results.append(
                    AnomalyResult(
                        graph_index=graph_index,
                        graph_title=graph_title,
                        parameter_col_id=y_meta.col_id,
                        parameter_name=y_meta.report_name,
                        parameter_unit=y_unit,
                        x_parameter_name=x_meta.report_name,
                        x_parameter_unit=x_meta.unit,
                        x_value=x_val,
                        y_value=val,
                        method="User-Defined Threshold",
                        reason=(
                            f"{STANDARD_ANOMALY_MESSAGE} "
                            f"Value {_fmt(val)} {y_unit} is below configured lower limit ({_fmt(lower)} {y_unit})."
                        ),
                        row_position=i,
                    )
                )

    # B. Sudden Change Detection
    if config.enable_sudden_change and config.sudden_change_threshold is not None and n >= 2:
        change_limit = abs(float(config.sudden_change_threshold))
        for i in range(1, n):
            prev_val = float(y_arr[i - 1])
            curr_val = float(y_arr[i])
            delta = curr_val - prev_val
            if abs(delta) > change_limit:
                sign = "+" if delta > 0 else ""
                results.append(
                    AnomalyResult(
                        graph_index=graph_index,
                        graph_title=graph_title,
                        parameter_col_id=y_meta.col_id,
                        parameter_name=y_meta.report_name,
                        parameter_unit=y_unit,
                        x_parameter_name=x_meta.report_name,
                        x_parameter_unit=x_meta.unit,
                        x_value=float(x_arr[i]),
                        y_value=curr_val,
                        method="Sudden Change Detection",
                        reason=(
                            f"{STANDARD_ANOMALY_MESSAGE} "
                            f"Consecutive step change of {sign}{_fmt(delta)} {y_unit} "
                            f"exceeds threshold ({_fmt(change_limit)} {y_unit})."
                        ),
                        row_position=i,
                    )
                )

    # C. Statistical Deviation Detection
    if config.enable_std_deviation and config.std_multiplier is not None and n >= 2:
        k = abs(float(config.std_multiplier))
        mean_val = float(np.mean(y_arr))
        std_val = float(np.std(y_arr, ddof=1))
        if std_val > 1e-12 and k > 0:
            limit_dist = k * std_val
            for i in range(n):
                val = float(y_arr[i])
                deviation = abs(val - mean_val)
                if deviation > limit_dist:
                    sigma_actual = deviation / std_val
                    results.append(
                        AnomalyResult(
                            graph_index=graph_index,
                            graph_title=graph_title,
                            parameter_col_id=y_meta.col_id,
                            parameter_name=y_meta.report_name,
                            parameter_unit=y_unit,
                            x_parameter_name=x_meta.report_name,
                            x_parameter_unit=x_meta.unit,
                            x_value=float(x_arr[i]),
                            y_value=val,
                            method="Statistical Deviation",
                            reason=(
                                f"{STANDARD_ANOMALY_MESSAGE} "
                                f"Deviation of {_fmt(sigma_actual)}σ from mean ({_fmt(mean_val)} {y_unit}) "
                                f"exceeds ±{_fmt(k)}σ criterion."
                            ),
                            row_position=i,
                        )
                    )

    return results
