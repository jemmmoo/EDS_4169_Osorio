
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "outputs" / "tables" / "condition_labeled_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "graphs"


def load_data():
    """Load the condition-labeled dataset."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Run filter_dataset.py first."
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = [
        "ambient_temperature_c",
        "phase",
        "T_es",
        "T_pred(2pts)",
        "T_pred(3pts)"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["ambient_temperature_c"] = pd.to_numeric(
        df["ambient_temperature_c"], errors="coerce"
    )

    for col in ["T_es", "T_pred(2pts)", "T_pred(3pts)"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def prepare_data(df):
    """Keep records with valid experimental conditions."""
    return df.dropna(
        subset=[
            "ambient_temperature_c",
            "phase",
            "T_es",
            "T_pred(2pts)",
            "T_pred(3pts)"
        ]
    ).copy()


def save_plot(filename):
    """Save the current graph."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    path = OUTPUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")


def plot_temperature_distribution(df):
    """Graph 1: Number of observations per temperature."""
    counts = df["ambient_temperature_c"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    plt.bar(counts.index.astype(str), counts.values)

    plt.title("Observation Distribution by Ambient Temperature")
    plt.xlabel("Ambient Temperature (°C)")
    plt.ylabel("Number of Records")
    plt.grid(axis="y", alpha=0.3)

    save_plot("01_temperature_distribution.png")


def plot_mean_temperature(df):
    """Graph 2: Mean T_es per ambient temperature."""
    summary = df.groupby("ambient_temperature_c")["T_es"].agg(
        ["mean", "std"]
    )

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        summary.index,
        summary["mean"],
        yerr=summary["std"],
        marker="o",
        capsize=5
    )

    plt.title("Mean Esophageal Temperature by Ambient Temperature")
    plt.xlabel("Ambient Temperature (°C)")
    plt.ylabel("Mean Esophageal Temperature (°C)")
    plt.xticks([10, 20, 30])
    plt.grid(alpha=0.3)

    save_plot("02_mean_esophageal_temperature.png")


def calculate_prediction_metrics(df):
    """Calculate MAE and RMSE for both prediction methods."""
    results = []

    for temperature, group in df.groupby("ambient_temperature_c"):
        for method in ["T_pred(2pts)", "T_pred(3pts)"]:
            errors = group[method] - group["T_es"]

            results.append({
                "temperature": temperature,
                "method": method,
                "MAE": errors.abs().mean(),
                "RMSE": (errors.pow(2).mean()) ** 0.5
            })

    return pd.DataFrame(results)


def plot_mae_comparison(metrics):
    """Graph 3: MAE comparison by temperature."""
    pivot = metrics.pivot(
        index="temperature",
        columns="method",
        values="MAE"
    )

    ax = pivot.plot(kind="bar", figsize=(9, 5))

    ax.set_title("Prediction MAE Comparison by Ambient Temperature")
    ax.set_xlabel("Ambient Temperature (°C)")
    ax.set_ylabel("Mean Absolute Error (°C)")
    ax.legend(title="Prediction Method")
    ax.grid(axis="y", alpha=0.3)

    save_plot("03_mae_comparison.png")


def plot_rmse_comparison(metrics):
    """Graph 4: RMSE comparison by temperature."""
    pivot = metrics.pivot(
        index="temperature",
        columns="method",
        values="RMSE"
    )

    ax = pivot.plot(kind="bar", figsize=(9, 5))

    ax.set_title("Prediction RMSE Comparison by Ambient Temperature")
    ax.set_xlabel("Ambient Temperature (°C)")
    ax.set_ylabel("Root Mean Squared Error (°C)")
    ax.legend(title="Prediction Method")
    ax.grid(axis="y", alpha=0.3)

    save_plot("04_rmse_comparison.png")


def plot_phase_comparison(df):
    """Graph 5: Prediction MAE across experimental phases."""
    results = []

    for phase, group in df.groupby("phase"):
        for method in ["T_pred(2pts)", "T_pred(3pts)"]:
            mae = (group[method] - group["T_es"]).abs().mean()

            results.append({
                "phase": phase,
                "method": method,
                "MAE": mae
            })

    summary = pd.DataFrame(results)

    pivot = summary.pivot(
        index="phase",
        columns="method",
        values="MAE"
    )

    phase_order = ["Rest", "Exercise", "Wind"]
    pivot = pivot.reindex(
        [phase for phase in phase_order if phase in pivot.index]
    )

    ax = pivot.plot(kind="bar", figsize=(9, 5))

    ax.set_title("Prediction Error Across Experimental Phases")
    ax.set_xlabel("Experimental Phase")
    ax.set_ylabel("Mean Absolute Error (°C)")
    ax.legend(title="Prediction Method")
    ax.grid(axis="y", alpha=0.3)

    save_plot("05_phase_mae_comparison.png")


def main():
    print("Loading condition-labeled dataset...")

    raw_data = load_data()
    df = prepare_data(raw_data)

    if df.empty:
        raise ValueError("No valid condition-labeled records found.")

    print(f"Total valid records: {len(df):,}")
    print("Generating visualizations...")

    plot_temperature_distribution(df)
    plot_mean_temperature(df)

    metrics = calculate_prediction_metrics(df)

    plot_mae_comparison(metrics)
    plot_rmse_comparison(metrics)
    plot_phase_comparison(df)

    metrics.to_csv(
        OUTPUT_DIR / "prediction_metrics_by_temperature.csv",
        index=False
    )

    print("\nVISUALIZATION COMPLETE")
    print(f"Graphs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
