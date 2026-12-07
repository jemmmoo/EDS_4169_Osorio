
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "outputs" / "tables" / "condition_labeled_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "tables"

NUMERIC_VARIABLES = [
    "T_es",
    "T_pred(2pts)",
    "T_pred(3pts)"
]


def load_matched_data():
    """Load only records with valid experimental condition labels."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    required = NUMERIC_VARIABLES + [
        "ambient_temperature_c",
        "phase"
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for column in NUMERIC_VARIABLES + ["ambient_temperature_c"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(
        subset=required
    ).copy()

    if len(df) < 2:
        raise ValueError("Insufficient matched records for statistical analysis.")

    return df


def calculate_descriptive_statistics(df):
    """Calculate descriptive statistics using sample variance and SD."""
    results = []

    for variable in NUMERIC_VARIABLES:
        values = df[variable].dropna().to_numpy(dtype=float)

        if len(values) < 2:
            continue

        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)

        results.append({
            "variable": variable,
            "valid_count": len(values),
            "mean": np.mean(values),
            "median": np.median(values),
            "standard_deviation": np.std(values, ddof=1),
            "variance": np.var(values, ddof=1),
            "minimum": np.min(values),
            "maximum": np.max(values),
            "range": np.max(values) - np.min(values),
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1,
            "skewness": pd.Series(values).skew()
        })

    return pd.DataFrame(results)


def assess_outliers(df):
    """Flag possible outliers using the 1.5 x IQR rule."""
    results = []

    for variable in NUMERIC_VARIABLES:
        values = df[variable].dropna()

        if len(values) < 2:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        flagged = (values < lower_bound) | (values > upper_bound)

        results.append({
            "variable": variable,
            "observations": len(values),
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": int(flagged.sum()),
            "outlier_percentage": flagged.mean() * 100
        })

    return pd.DataFrame(results)


def calculate_correlations(df):
    """Calculate Pearson correlation coefficients."""
    correlation = df[NUMERIC_VARIABLES].corr(method="pearson")

    return correlation


def compare_by_temperature(df):
    """Compare measurements across ambient temperature groups."""
    summary = (
        df.groupby("ambient_temperature_c")
        .agg(
            observations=("T_es", "count"),
            mean_T_es=("T_es", "mean"),
            median_T_es=("T_es", "median"),
            std_T_es=("T_es", "std"),
            mean_T_pred_2pts=("T_pred(2pts)", "mean"),
            mean_T_pred_3pts=("T_pred(3pts)", "mean")
        )
        .reset_index()
    )

    return summary


def compare_by_phase(df):
    """Compare measurements across experimental phases."""
    summary = (
        df.groupby("phase")
        .agg(
            observations=("T_es", "count"),
            mean_T_es=("T_es", "mean"),
            median_T_es=("T_es", "median"),
            std_T_es=("T_es", "std"),
            mean_T_pred_2pts=("T_pred(2pts)", "mean"),
            mean_T_pred_3pts=("T_pred(3pts)", "mean")
        )
        .reset_index()
    )

    return summary


def compare_temperature_and_phase(df):
    """Compare measurements for each temperature and phase combination."""
    summary = (
        df.groupby(["ambient_temperature_c", "phase"])
        .agg(
            observations=("T_es", "count"),
            mean_T_es=("T_es", "mean"),
            std_T_es=("T_es", "std"),
            mean_T_pred_2pts=("T_pred(2pts)", "mean"),
            mean_T_pred_3pts=("T_pred(3pts)", "mean")
        )
        .reset_index()
    )

    return summary


def export_results(results):
    """Save all statistical outputs as CSV files."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename, data in results.items():
        path = OUTPUT_DIR / filename
        data.to_csv(path, index=False)
        print(f"Saved: {path}")


def main():
    print("Loading matched experimental records...")

    df = load_matched_data()

    print(f"Matched observations analyzed: {len(df):,}")
    print(f"Temperature groups: {sorted(df['ambient_temperature_c'].unique())}")
    print(f"Experimental phases: {sorted(df['phase'].unique())}")

    print("\nCalculating descriptive statistics...")
    descriptive = calculate_descriptive_statistics(df)

    print("\nAssessing possible outliers...")
    outliers = assess_outliers(df)

    print("\nCalculating correlations...")
    correlations = calculate_correlations(df)

    print("\nComparing ambient temperature groups...")
    temperature_comparison = compare_by_temperature(df)

    print("\nComparing experimental phases...")
    phase_comparison = compare_by_phase(df)

    print("\nComparing temperature and phase combinations...")
    combined_comparison = compare_temperature_and_phase(df)

    results = {
        "matched_descriptive_statistics.csv": descriptive,
        "outlier_assessment.csv": outliers,
        "correlation_matrix.csv": correlations.reset_index().rename(
            columns={"index": "variable"}
        ),
        "group_comparison_temperature.csv": temperature_comparison,
        "group_comparison_phase.csv": phase_comparison,
        "group_comparison_temperature_phase.csv": combined_comparison
    }

    export_results(results)

    print("\nDESCRIPTIVE STATISTICS")
    print(descriptive.round(5).to_string(index=False))

    print("\nOUTLIER ASSESSMENT")
    print(outliers.round(5).to_string(index=False))

    print("\nCORRELATION MATRIX")
    print(correlations.round(5).to_string())

    print("\nSTATISTICAL ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
