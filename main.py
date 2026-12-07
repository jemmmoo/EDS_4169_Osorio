from pathlib import Path

from analysis.pipeline import (
    build_missing_value_report,
    calculate_descriptive_statistics,
    clean_dataset,
    export_inspection_outputs,
    filter_dataset,
    load_dataset,
    load_metadata,
    standardize_data,
    validate_columns,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "tables"


def main() -> None:
    dataset_path = DATA_DIR / "dataset.xlsx"
    metadata_path = DATA_DIR / "metadata.xlsx"

    try:
        print("Loading the dataset and metadata...")
        raw_data = load_dataset(dataset_path)
        metadata = load_metadata(metadata_path)

        validate_columns(raw_data)
        data = standardize_data(raw_data)

        # No research filter is applied during this first inspection.
        # We will set an approved filter after documenting the research subset.
        data = filter_dataset(data, day_number=None)

        data, cleaning_summary = clean_dataset(data)
        statistics = calculate_descriptive_statistics(data)
        missing_report = build_missing_value_report(data)

        export_inspection_outputs(
            frame=data,
            statistics=statistics,
            missing_report=missing_report,
            cleaning_summary=cleaning_summary,
            output_dir=OUTPUT_DIR,
        )

        print("\nDATASET INSPECTION COMPLETE")
        print("-" * 45)
        print(f"Rows analyzed: {len(data):,}")
        print(f"Columns: {len(data.columns)}")
        print(f"Unique participants: {data['participant id'].nunique()}")
        print(f"Available days: {sorted(data['day #'].dropna().astype(int).unique().tolist())}")
        print(f"Exact duplicates removed: {cleaning_summary['exact_duplicates_removed']:,}")
        print("\nPreliminary descriptive statistics:")
        print(statistics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print("\nMissing values:")
        print(missing_report.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
        print(f"\nReports saved in: {OUTPUT_DIR}")
        print("\nReminder: this is the full-dataset inspection only. The approved unique filter and final analysis come next.")
        print(f"Metadata sheets loaded: {', '.join(metadata.keys())}")

    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"\nPROJECT ERROR: {error}")
        print("Check that both Excel files are inside the project's data folder.")


if __name__ == "__main__":
    main()
