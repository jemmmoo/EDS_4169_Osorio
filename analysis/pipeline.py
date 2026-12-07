
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# Required columns from the BIO-03 dataset
REQUIRED_COLUMNS = [
    "time",
    "participant id",
    "day #",
    "T_es",
    "Infrared",
    "Internal thermister",
    "External thermister",
    "T_pred(2pts)",
    "T_pred(3pts)",
    "T_gastro",
    "T_rec",
    "T_CORE",
]

NUMERIC_COLUMNS = [
    column for column in REQUIRED_COLUMNS
    if column not in ["time", "participant id"]
]

PRELIMINARY_MEASUREMENT_COLUMNS = [
    "T_es",
    "T_pred(2pts)",
    "T_pred(3pts)",
]


# 1. LOAD DATASET
def load_dataset(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    try:
        frame = pd.read_excel(
            file_path,
            sheet_name=0,
            engine="openpyxl"
        )
    except Exception as error:
        raise ValueError(
            f"Unable to load dataset: {error}"
        ) from error

    if frame.empty:
        raise ValueError("Dataset contains no records.")

    return frame


# 2. LOAD METADATA
def load_metadata(file_path: Path) -> dict:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Metadata not found: {file_path}"
        )

    try:
        sheets = pd.read_excel(
            file_path,
            sheet_name=None,
            engine="openpyxl"
        )
    except Exception as error:
        raise ValueError(
            f"Unable to load metadata: {error}"
        ) from error

    required_sheets = {"Participants", "Timing"}

    missing = required_sheets.difference(sheets.keys())

    if missing:
        raise ValueError(
            f"Missing metadata sheets: {missing}"
        )

    return sheets


# 3. VALIDATE COLUMNS
def validate_columns(frame: pd.DataFrame) -> None:
    actual_columns = [
        str(column).strip()
        for column in frame.columns
    ]

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in actual_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


# 4. STANDARDIZE DATA
def standardize_data(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()

    result.columns = [
        str(column).strip()
        for column in result.columns
    ]

    result["participant id"] = (
        result["participant id"]
        .astype("string")
        .str.strip()
    )

    result["time"] = pd.to_datetime(
        result["time"],
        errors="coerce"
    )

    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

    return result


# 5. FILTER DATASET
def filter_dataset(
    frame: pd.DataFrame,
    day_number: Optional[int] = None
) -> pd.DataFrame:

    if day_number is None:
        return frame.copy()

    available_days = set(
        frame["day #"].dropna().astype(int).unique()
    )

    if day_number not in available_days:
        raise ValueError(
            f"Day {day_number} is unavailable. "
            f"Available days: {sorted(available_days)}"
        )

    filtered = frame[
        frame["day #"] == day_number
    ].copy()

    if filtered.empty:
        raise ValueError("The selected filter returned no records.")

    return filtered


# 6. CLEAN DATASET
def clean_dataset(
    frame: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:

    rows_before = len(frame)

    duplicate_count = int(
        frame.duplicated().sum()
    )

    cleaned = frame.drop_duplicates().copy()

    cleaning_summary = {
        "rows_before": rows_before,
        "exact_duplicates_removed": duplicate_count,
        "rows_after": len(cleaned),
        "missing_values_preserved": True,
    }

    return cleaned, cleaning_summary


# 7. CALCULATE DESCRIPTIVE STATISTICS
def calculate_descriptive_statistics(
    frame: pd.DataFrame,
    columns: Optional[list] = None
) -> pd.DataFrame:

    selected_columns = (
        columns or PRELIMINARY_MEASUREMENT_COLUMNS
    )

    results = []

    for column in selected_columns:

        if column not in frame.columns:
            raise ValueError(
                f"Column '{column}' does not exist."
            )

        values = pd.to_numeric(
            frame[column],
            errors="coerce"
        ).dropna().to_numpy(dtype=float)

        if len(values) < 2:
            raise ValueError(
                f"Not enough valid observations for {column}."
            )

        q1 = float(np.percentile(values, 25))
        q3 = float(np.percentile(values, 75))

        results.append({
            "variable": column,
            "valid_count": len(values),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "standard_deviation": float(np.std(values, ddof=1)),
            "variance": float(np.var(values, ddof=1)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "range": float(np.ptp(values)),
            "iqr": q3 - q1,
            "skewness": float(pd.Series(values).skew()),
        })

    return pd.DataFrame(results)


# 8. BUILD MISSING VALUE REPORT
def build_missing_value_report(
    frame: pd.DataFrame
) -> pd.DataFrame:

    counts = frame.isna().sum()

    report = pd.DataFrame({
        "column": counts.index,
        "missing_count": counts.values,
        "missing_percent": (
            counts.values / max(len(frame), 1)
        ) * 100
    })

    return report.sort_values(
        "missing_count",
        ascending=False
    ).reset_index(drop=True)


# 9. EXPORT RESULTS
def export_inspection_outputs(
    frame: pd.DataFrame,
    statistics: pd.DataFrame,
    missing_report: pd.DataFrame,
    cleaning_summary: dict,
    output_dir: Path
) -> None:

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    frame.head(30).to_csv(
        output_dir / "dataset_preview.csv",
        index=False
    )

    statistics.to_csv(
        output_dir / "preliminary_statistics.csv",
        index=False
    )

    missing_report.to_csv(
        output_dir / "missing_values.csv",
        index=False
    )

    pd.DataFrame([cleaning_summary]).to_csv(
        output_dir / "cleaning_summary.csv",
        index=False
    )

    print("All preliminary reports exported successfully.")
