"""Dataset upload, two-row header parsing, parameter metadata, and range filtering."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, BinaryIO

import numpy as np
import openpyxl
import pandas as pd


UNSPECIFIED_UNIT = "unspecified unit"


class DatasetValidationError(ValueError):
    """Raised when an uploaded dataset cannot be parsed or fails validation."""


@dataclass(frozen=True)
class ParameterMetadata:
    """Metadata describing a single column from the two-row header dataset."""

    col_id: str
    original_index: int  # 0-based column index
    column_position: int  # 1-based column position
    original_name: str
    is_name_missing: bool
    unit: str
    is_unit_missing: bool
    is_duplicate: bool
    channel_number: int | None
    display_name: str
    dropdown_label: str
    report_name: str
    valid_count: int
    missing_or_invalid_count: int
    has_useful_data: bool
    is_numeric: bool


@dataclass
class ParsedDataset:
    """Structured representation of an uploaded two-header-row test dataset."""

    filename: str
    sheet_name: str | None
    available_sheets: list[str]
    dataframe: pd.DataFrame  # Internal col_ids, numeric where applicable, Row 3+
    parameters: list[ParameterMetadata]
    numeric_parameters: list[ParameterMetadata]
    non_numeric_columns: list[ParameterMetadata]
    empty_columns: list[ParameterMetadata]
    total_raw_rows: int
    warnings: list[str]

    def get_param(self, col_id: str) -> ParameterMetadata:
        for p in self.parameters:
            if p.col_id == col_id:
                return p
        raise KeyError(f"Unknown parameter column identifier: {col_id}")


@dataclass
class FilterResult:
    """Result of pairing X/Y parameters and applying optional range filtering."""

    df_filtered: pd.DataFrame
    x_values: np.ndarray
    y_values: np.ndarray
    total_paired_rows: int
    dropped_invalid_rows: int
    filtered_out_rows: int
    range_applied: bool
    range_axis: str
    start_value: float | None
    end_value: float | None
    x_min_available: float
    x_max_available: float
    y_min_available: float
    y_max_available: float


def _clean_cell_str(value: Any) -> str:
    """Convert a raw header/unit cell to a stripped string, returning '' for null/NaN."""
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "nat"}:
        return ""
    return text


def _read_raw_csv(file_bytes: bytes) -> pd.DataFrame:
    """Read CSV bytes with header=None across common encodings."""
    last_err: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text_stream = io.StringIO(file_bytes.decode(encoding))
            return pd.read_csv(
                text_stream,
                header=None,
                dtype=object,
                keep_default_na=True,
            )
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise DatasetValidationError(
                "The uploaded CSV file is empty and contains no headers or measurement data."
            ) from exc
        except Exception as exc:
            raise DatasetValidationError(
                f"Unable to read the CSV file. Please verify that it is properly formatted. ({exc})"
            ) from exc
    raise DatasetValidationError(
        f"Unable to decode the CSV file text encoding. ({last_err})"
    )


def _read_raw_excel(
    file_bytes: bytes,
    extension: str,
    sheet_name: str | None = None,
) -> tuple[pd.DataFrame, str, list[str]]:
    """Read Excel (.xlsx / .xls) bytes with header=None, returning (df, sheet_name, all_sheets)."""
    buffer = io.BytesIO(file_bytes)
    try:
        if extension == ".xlsx":
            wb = openpyxl.load_workbook(buffer, read_only=True, data_only=True)
            sheets = list(wb.sheetnames)
            wb.close()
            if not sheets:
                raise DatasetValidationError("The uploaded Excel workbook contains no sheets.")
            target_sheet = sheet_name if sheet_name in sheets else sheets[0]
            buffer.seek(0)
            df = pd.read_excel(
                buffer,
                sheet_name=target_sheet,
                header=None,
                dtype=object,
                engine="openpyxl",
            )
            return df, target_sheet, sheets

        if extension == ".xls":
            excel_file = pd.ExcelFile(buffer, engine="xlrd")
            sheets = list(excel_file.sheet_names)
            if not sheets:
                raise DatasetValidationError("The uploaded Excel workbook contains no sheets.")
            target_sheet = sheet_name if sheet_name in sheets else sheets[0]
            df = excel_file.parse(sheet_name=target_sheet, header=None, dtype=object)
            return df, target_sheet, sheets

        raise DatasetValidationError(f"Unsupported Excel file extension: {extension}")
    except DatasetValidationError:
        raise
    except ImportError as exc:
        raise DatasetValidationError(
            "Required Excel reader dependency is missing for this file format. "
            f"Details: {exc}"
        ) from exc
    except Exception as exc:
        raise DatasetValidationError(
            f"Unable to read the Excel file. Ensure the workbook is valid and unprotected. ({exc})"
        ) from exc


def parse_uploaded_dataset(
    file_obj: BinaryIO | bytes,
    filename: str,
    sheet_name: str | None = None,
) -> ParsedDataset:
    """Parse a two-row header CSV or Excel dataset into structured metadata and numeric data.

    Row 1 (index 0): Parameter Names
    Row 2 (index 1): Measurement Units
    Row 3+ (index 2+): Measurement Readings
    """
    if not filename:
        raise DatasetValidationError("No filename was provided for the uploaded file.")

    lower_name = filename.lower()
    if lower_name.endswith(".csv"):
        extension = ".csv"
    elif lower_name.endswith(".xlsx"):
        extension = ".xlsx"
    elif lower_name.endswith(".xls"):
        extension = ".xls"
    else:
        raise DatasetValidationError(
            "Unsupported file format. Please upload a CSV (.csv) or Excel (.xlsx, .xls) file."
        )

    if isinstance(file_obj, (bytes, bytearray)):
        file_bytes = bytes(file_obj)
    else:
        file_obj.seek(0)
        file_bytes = file_obj.read()

    if not file_bytes:
        raise DatasetValidationError("The uploaded file is empty (0 bytes).")

    available_sheets: list[str] = []
    selected_sheet: str | None = None
    if extension == ".csv":
        raw_df = _read_raw_csv(file_bytes)
    else:
        raw_df, selected_sheet, available_sheets = _read_raw_excel(
            file_bytes, extension, sheet_name=sheet_name
        )

    if raw_df is None or raw_df.empty:
        raise DatasetValidationError("The uploaded dataset contains no rows or columns.")

    if raw_df.shape[0] < 3:
        raise DatasetValidationError(
            "The dataset must contain at least 3 rows: Row 1 (Parameter Names), "
            "Row 2 (Measurement Units), and Row 3 onwards (Measurement Data)."
        )

    if raw_df.shape[1] < 2:
        raise DatasetValidationError(
            "The dataset must contain at least 2 columns to configure X and Y axes."
        )

    name_row = raw_df.iloc[0].tolist()
    unit_row = raw_df.iloc[1].tolist()
    data_df = raw_df.iloc[2:].reset_index(drop=True)

    # Drop completely empty trailing/all-NaN rows in measurement data
    data_df = data_df.dropna(how="all").reset_index(drop=True)
    if data_df.empty:
        raise DatasetValidationError(
            "No measurement readings were found starting from Row 3."
        )

    # First pass: inspect raw names to detect duplicates accurately
    raw_names_cleaned: list[str] = [_clean_cell_str(v) for v in name_row]
    name_counts: dict[str, int] = {}
    for cleaned in raw_names_cleaned:
        if cleaned:
            name_counts[cleaned] = name_counts.get(cleaned, 0) + 1

    duplicate_tracker: dict[str, int] = {}
    parameters: list[ParameterMetadata] = []
    numeric_columns_data: dict[str, pd.Series] = {}
    warnings: list[str] = []

    for idx in range(raw_df.shape[1]):
        col_id = f"col_{idx}"
        col_pos = idx + 1
        raw_name = raw_names_cleaned[idx]
        is_name_missing = raw_name == ""
        original_name = raw_name if not is_name_missing else f"Unnamed Parameter (Col {col_pos})"

        raw_unit = _clean_cell_str(unit_row[idx])
        is_unit_missing = raw_unit == ""
        unit = raw_unit if not is_unit_missing else UNSPECIFIED_UNIT

        is_duplicate = (not is_name_missing) and (name_counts.get(raw_name, 0) > 1)
        channel_number: int | None = None
        if is_duplicate:
            duplicate_tracker[raw_name] = duplicate_tracker.get(raw_name, 0) + 1
            channel_number = duplicate_tracker[raw_name]

        raw_series = data_df.iloc[:, idx]
        # Vectorized numeric conversion on measurement rows (Row 3+)
        numeric_series = pd.to_numeric(raw_series, errors="coerce")
        numeric_series = numeric_series.replace([np.inf, -np.inf], np.nan)

        valid_count = int(numeric_series.notna().sum())
        missing_or_invalid_count = int(len(numeric_series) - valid_count)
        # Treat column as numeric if it has at least 2 valid numeric readings (or 1 if dataset has 1 row)
        min_required = 1 if len(data_df) == 1 else 2
        is_numeric = valid_count >= min_required

        if valid_count > 0:
            has_useful_data = True
        else:
            non_null_raw = raw_series.dropna()
            has_useful_data = int(non_null_raw.astype(str).str.strip().ne("").sum()) > 0

        if is_duplicate and channel_number is not None:
            display_name = f"{original_name} [Channel {channel_number}, Col {col_pos}]"
            report_name = f"{original_name} (Channel {channel_number}, Col {col_pos})"
        else:
            display_name = original_name
            report_name = original_name

        dropdown_label = f"{display_name} ({unit})"

        meta = ParameterMetadata(
            col_id=col_id,
            original_index=idx,
            column_position=col_pos,
            original_name=original_name,
            is_name_missing=is_name_missing,
            unit=unit,
            is_unit_missing=is_unit_missing,
            is_duplicate=is_duplicate,
            channel_number=channel_number,
            display_name=display_name,
            dropdown_label=dropdown_label,
            report_name=report_name,
            valid_count=valid_count,
            missing_or_invalid_count=missing_or_invalid_count,
            has_useful_data=has_useful_data,
            is_numeric=is_numeric,
        )
        parameters.append(meta)

        if is_numeric:
            numeric_columns_data[col_id] = numeric_series.astype(float)
        else:
            numeric_columns_data[col_id] = raw_series

    numeric_parameters = [p for p in parameters if p.is_numeric]
    non_numeric_columns = [p for p in parameters if not p.is_numeric and p.has_useful_data]
    empty_columns = [p for p in parameters if not p.has_useful_data]

    if len(numeric_parameters) < 2:
        raise DatasetValidationError(
            "Fewer than two numerical measurement columns were identified from Row 3 onwards. "
            "Please verify that measurement rows contain numeric values."
        )

    dup_names = sorted({p.original_name for p in parameters if p.is_duplicate})
    if dup_names:
        warnings.append(
            f"Duplicate parameter name(s) detected and preserved independently by channel/column position: "
            f"{', '.join(dup_names)}."
        )

    missing_name_cols = [p.column_position for p in parameters if p.is_name_missing and p.has_useful_data]
    if missing_name_cols:
        warnings.append(
            f"Missing parameter name(s) in column(s) {', '.join(map(str, missing_name_cols))} "
            "were preserved with generated column identifiers."
        )

    missing_unit_cols = [p.display_name for p in numeric_parameters if p.is_unit_missing]
    if missing_unit_cols:
        preview = ", ".join(missing_unit_cols[:5])
        suffix = f" (+{len(missing_unit_cols) - 5} more)" if len(missing_unit_cols) > 5 else ""
        warnings.append(
            f"Missing measurement unit(s) for {preview}{suffix} marked as '{UNSPECIFIED_UNIT}'."
        )

    if non_numeric_columns:
        names = ", ".join(p.display_name for p in non_numeric_columns[:5])
        suffix = f" (+{len(non_numeric_columns) - 5} more)" if len(non_numeric_columns) > 5 else ""
        warnings.append(
            f"Non-numeric column(s) excluded from numerical plotting: {names}{suffix}."
        )

    if empty_columns:
        cols = ", ".join(f"Col {p.column_position}" for p in empty_columns[:5])
        suffix = f" (+{len(empty_columns) - 5} more)" if len(empty_columns) > 5 else ""
        warnings.append(
            f"Column(s) with no measurement readings ({cols}{suffix}) were preserved in metadata "
            "and excluded from numerical plotting."
        )

    processed_df = pd.DataFrame(numeric_columns_data)

    return ParsedDataset(
        filename=filename,
        sheet_name=selected_sheet,
        available_sheets=available_sheets,
        dataframe=processed_df,
        parameters=parameters,
        numeric_parameters=numeric_parameters,
        non_numeric_columns=non_numeric_columns,
        empty_columns=empty_columns,
        total_raw_rows=len(processed_df),
        warnings=warnings,
    )


def filter_parameter_pair(
    dataset: ParsedDataset,
    x_col_id: str,
    y_col_id: str,
    range_axis: str = "X-axis",
    apply_range: bool = False,
    start_value: float | None = None,
    end_value: float | None = None,
) -> FilterResult:
    """Pair X and Y numerical columns, drop invalid rows, and apply range filtering.

    Preserves the original row order of the dataset.
    """
    x_meta = dataset.get_param(x_col_id)
    y_meta = dataset.get_param(y_col_id)

    if not x_meta.is_numeric or not y_meta.is_numeric:
        raise DatasetValidationError("Both X-axis and Y-axis parameters must be numeric.")

    x_series = pd.to_numeric(dataset.dataframe[x_col_id], errors="coerce")
    y_series = pd.to_numeric(dataset.dataframe[y_col_id], errors="coerce")

    paired = pd.DataFrame({"x": x_series, "y": y_series})
    paired = paired.replace([np.inf, -np.inf], np.nan)
    valid_mask = paired["x"].notna() & paired["y"].notna()
    dropped_invalid_rows = int((~valid_mask).sum())
    paired = paired.loc[valid_mask].copy()

    if paired.empty:
        raise DatasetValidationError(
            f"No valid paired numerical readings exist for {x_meta.dropdown_label} "
            f"and {y_meta.dropdown_label}."
        )

    x_min_avail = float(paired["x"].min())
    x_max_avail = float(paired["x"].max())
    y_min_avail = float(paired["y"].min())
    y_max_avail = float(paired["y"].max())
    total_paired_rows = len(paired)

    if not apply_range or (start_value is None and end_value is None):
        return FilterResult(
            df_filtered=paired,
            x_values=paired["x"].to_numpy(dtype=float),
            y_values=paired["y"].to_numpy(dtype=float),
            total_paired_rows=total_paired_rows,
            dropped_invalid_rows=dropped_invalid_rows,
            filtered_out_rows=0,
            range_applied=False,
            range_axis=range_axis,
            start_value=None,
            end_value=None,
            x_min_available=x_min_avail,
            x_max_available=x_max_avail,
            y_min_available=y_min_avail,
            y_max_available=y_max_avail,
        )

    if start_value is None or end_value is None:
        raise DatasetValidationError(
            "Both Start Range and End Range must be provided when range filtering is enabled."
        )

    if np.isnan(start_value) or np.isnan(end_value):
        raise DatasetValidationError("Start Range and End Range must be valid numbers.")

    if start_value > end_value:
        raise DatasetValidationError(
            f"Invalid range: Start Range ({start_value:g}) cannot be greater than End Range ({end_value:g})."
        )

    target_col = "x" if range_axis == "X-axis" else "y"
    target_meta = x_meta if range_axis == "X-axis" else y_meta
    avail_min = x_min_avail if range_axis == "X-axis" else y_min_avail
    avail_max = x_max_avail if range_axis == "X-axis" else y_max_avail

    mask = (paired[target_col] >= start_value) & (paired[target_col] <= end_value)
    filtered = paired.loc[mask].copy()
    filtered_out_rows = total_paired_rows - len(filtered)

    if filtered.empty:
        raise DatasetValidationError(
            f"No readings fall within [{start_value:g}, {end_value:g}] for "
            f"{target_meta.dropdown_label}. Available range is [{avail_min:g}, {avail_max:g}]."
        )

    return FilterResult(
        df_filtered=filtered,
        x_values=filtered["x"].to_numpy(dtype=float),
        y_values=filtered["y"].to_numpy(dtype=float),
        total_paired_rows=total_paired_rows,
        dropped_invalid_rows=dropped_invalid_rows,
        filtered_out_rows=filtered_out_rows,
        range_applied=True,
        range_axis=range_axis,
        start_value=float(start_value),
        end_value=float(end_value),
        x_min_available=x_min_avail,
        x_max_available=x_max_avail,
        y_min_available=y_min_avail,
        y_max_available=y_max_avail,
    )
