
from pathlib import Path
import numpy as np
import pandas as pd

# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs" / "tables"

REFERENCE = "T_es"

PREDICTIONS = [
    "T_pred(2pts)",
    "T_pred(3pts)"
]


def evaluate_predictions(data):
    results = []

    for prediction in PREDICTIONS:

        paired = data[[REFERENCE, prediction]].copy()

        paired[REFERENCE] = pd.to_numeric(
            paired[REFERENCE], errors="coerce"
        )

        paired[prediction] = pd.to_numeric(
            paired[prediction], errors="coerce"
        )

        paired = paired.dropna()

        if len(paired) < 2:
            raise ValueError(
                f"Insufficient paired data for {prediction}"
            )

        reference = paired[REFERENCE].to_numpy()
        predicted = paired[prediction].to_numpy()

        errors = predicted - reference

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))
        bias = np.mean(errors)

        correlation = (
            np.corrcoef(reference, predicted)[0, 1]
            if np.std(reference) > 0 and np.std(predicted) > 0
            else np.nan
        )

        results.append({
            "prediction_method": prediction,
            "valid_pairs": len(paired),
            "bias": bias,
            "MAE": mae,
            "RMSE": rmse,
            "correlation": correlation
        })

    return pd.DataFrame(results)


def main():
    print("Loading dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    data = pd.read_excel(DATA_PATH, engine="openpyxl")

    print("Evaluating prediction methods...")

    results = evaluate_predictions(data)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "prediction_error_metrics.csv"

    results.to_csv(output_file, index=False)

    print("\nPREDICTION EVALUATION RESULTS")
    print("----------------------------------")
    print(results.to_string(index=False))
    print("\nSaved to:", output_file)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as error:
        print("DATA ERROR:", error)
    except Exception as error:
        print("UNEXPECTED ERROR:", error)
