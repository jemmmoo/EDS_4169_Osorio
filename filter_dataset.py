
from pathlib import Path
from datetime import datetime, time
import pandas as pd
import numpy as np
import re


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "tables"

DATASET_FILE = DATA_DIR / "dataset.xlsx"
METADATA_FILE = DATA_DIR / "metadata.xlsx"

YEAR = 2022


# ==========================================
# 2. LOAD FILES
# ==========================================

def load_files():

    print("Loading dataset and metadata...")

    dataset = pd.read_excel(DATASET_FILE)

    metadata = pd.read_excel(
        METADATA_FILE,
        sheet_name=None,
        header=None
    )

    if "Timing" not in metadata:
        raise ValueError("Timing sheet not found.")

    return dataset, metadata["Timing"]


# ==========================================
# 3. CONVERT EXCEL TIME
# ==========================================

def parse_clock(value):

    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.time()

    if isinstance(value, datetime):
        return value.time()

    if isinstance(value, time):
        return value

    if isinstance(value, (int, float)):
        total_seconds = round(float(value) * 86400)

        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60

        return time(
            int(hours % 24),
            int(minutes),
            int(seconds)
        )

    parsed = pd.to_datetime(
        str(value),
        errors="coerce"
    )

    if pd.isna(parsed):
        return None

    return parsed.time()


# ==========================================
# 4. EXTRACT EXPERIMENTAL SCHEDULE
# ==========================================

def extract_schedule(timing):

    print("\nExtracting temperature schedules...")

    schedule = []

    start_columns = [2, 6, 10]

    for index in range(len(timing)):

        session_value = timing.iloc[index, 0]

        if pd.isna(session_value):
            continue

        session_text = str(session_value).strip()

        match = re.fullmatch(
            r"(\d{1,2})/(\d{1,2})\s*(a\.m\.|p\.m\.)",
            session_text,
            flags=re.IGNORECASE
        )

        if not match:
            continue

        month = int(match.group(1))
        day = int(match.group(2))

        session_date = pd.Timestamp(
            year=YEAR,
            month=month,
            day=day
        ).date()

        if index + 1 >= len(timing):
            continue

        time_row = timing.iloc[index + 1]

        # Both participants share this schedule.
        participant_rows = [
            index + 1,
            index + 2
        ]

        participants = []

        for row_number in participant_rows:

            if row_number >= len(timing):
                continue

            participant = timing.iloc[row_number, 1]

            if pd.notna(participant):
                participants.append(
                    str(participant).strip()
                )

        for block_number, start_col in enumerate(
            start_columns
        ):

            condition_value = timing.iloc[
                index,
                start_col
            ]

            if pd.isna(condition_value):
                continue

            condition_match = re.search(
                r"\d+",
                str(condition_value)
            )

            if not condition_match:
                continue

            temperature = int(
                condition_match.group()
            )

            rest_start = parse_clock(
                time_row.iloc[start_col]
            )

            exercise_start = parse_clock(
                time_row.iloc[start_col + 1]
            )

            wind_start = parse_clock(
                time_row.iloc[start_col + 2]
            )

            end_time = parse_clock(
                time_row.iloc[start_col + 3]
            )

            if any(
                value is None
                for value in [
                    rest_start,
                    exercise_start,
                    wind_start,
                    end_time
                ]
            ):
                continue

            start_datetime = datetime.combine(
                session_date,
                rest_start
            )

            exercise_datetime = datetime.combine(
                session_date,
                exercise_start
            )

            wind_datetime = datetime.combine(
                session_date,
                wind_start
            )

            end_datetime = datetime.combine(
                session_date,
                end_time
            )

            for participant in participants:

                schedule.append({

                    "participant id": participant,

                    "session_date": session_date,

                    "session": session_text,

                    "ambient_temperature_c": temperature,

                    "rest_start": start_datetime,

                    "exercise_start": exercise_datetime,

                    "wind_start": wind_datetime,

                    "end_time": end_datetime

                })

    schedule_df = pd.DataFrame(schedule)

    if schedule_df.empty:
        raise ValueError(
            "No valid schedules were extracted. "
            "Check the Timing sheet structure."
        )

    return schedule_df


# ==========================================
# 5. VALIDATE DATASET
# ==========================================

def validate_dataset(dataset):

    required_columns = [
        "time",
        "participant id",
        "day #",
        "T_es",
        "T_pred(2pts)",
        "T_pred(3pts)"
    ]

    missing = [
        column
        for column in required_columns
        if column not in dataset.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    dataset = dataset.copy()

    dataset["time"] = pd.to_datetime(
        dataset["time"],
        errors="coerce"
    )

    dataset["participant id"] = (
        dataset["participant id"]
        .astype("string")
        .str.strip()
    )

    for column in [
        "T_es",
        "T_pred(2pts)",
        "T_pred(3pts)"
    ]:

        dataset[column] = pd.to_numeric(
            dataset[column],
            errors="coerce"
        )

    dataset["day #"] = pd.to_numeric(
        dataset["day #"],
        errors="coerce"
    )

    dataset = dataset.dropna(
        subset=[
            "time",
            "participant id"
        ]
    ).copy()

    print("\nDataset validation successful.")
    print("Valid records:", len(dataset))

    return dataset


# ==========================================
# 6. MATCH TEMPERATURE CONDITIONS
# ==========================================

def assign_conditions(dataset, schedule):

    print("\nMatching timestamps with schedules...")

    result = dataset.copy()

    result["ambient_temperature_c"] = np.nan
    result["phase"] = pd.NA
    result["session"] = pd.NA

    for _, row in schedule.iterrows():

        participant = row["participant id"]
        session_date = row["session_date"]

        mask = (
            (result["participant id"] == participant)
            &
            (result["time"].dt.date == session_date)
        )

        timestamp = result["time"]

        # Match the complete temperature block.
        block_mask = (
            mask
            &
            (timestamp >= row["rest_start"])
            &
            (timestamp <= row["end_time"])
        )

        result.loc[
            block_mask,
            "ambient_temperature_c"
        ] = row["ambient_temperature_c"]

        result.loc[
            block_mask,
            "session"
        ] = row["session"]

        # Rest phase
        rest_mask = (
            block_mask
            &
            (timestamp < row["exercise_start"])
        )

        result.loc[
            rest_mask,
            "phase"
        ] = "Rest"

        # Exercise phase
        exercise_mask = (
            block_mask
            &
            (timestamp >= row["exercise_start"])
            &
            (timestamp < row["wind_start"])
        )

        result.loc[
            exercise_mask,
            "phase"
        ] = "Exercise"

        # Wind phase
        wind_mask = (
            block_mask
            &
            (timestamp >= row["wind_start"])
            &
            (timestamp <= row["end_time"])
        )

        result.loc[
            wind_mask,
            "phase"
        ] = "Wind"

    return result


# ==========================================
# 7. CREATE TEMPERATURE SUMMARY
# ==========================================

def calculate_temperature_summary(dataset):

    matched = dataset.dropna(
        subset=["ambient_temperature_c"]
    ).copy()

    summary = []

    for (temperature, phase), group in matched.groupby(
        ["ambient_temperature_c", "phase"],
        dropna=False
    ):

        row = {
            "ambient_temperature_c": temperature,
            "phase": phase,
            "observations": len(group),
            "mean_T_es": group["T_es"].mean()
        }

        for prediction in [
            "T_pred(2pts)",
            "T_pred(3pts)"
        ]:

            valid = group[
                ["T_es", prediction]
            ].dropna()

            errors = (
                valid[prediction] - valid["T_es"]
            )

            prefix = prediction.replace(
                "T_pred",
                "prediction"
            )

            row[f"{prefix}_bias"] = errors.mean()
            row[f"{prefix}_MAE"] = errors.abs().mean()
            row[f"{prefix}_RMSE"] = np.sqrt(
                (errors ** 2).mean()
            )

            if len(valid) > 1:
                row[f"{prefix}_correlation"] = (
                    valid["T_es"].corr(
                        valid[prediction]
                    )
                )
            else:
                row[f"{prefix}_correlation"] = np.nan

        summary.append(row)

    return pd.DataFrame(summary)


# ==========================================
# 8. EXPORT RESULTS
# ==========================================

def export_results(
    labeled,
    schedule,
    summary
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    matched = labeled.dropna(
        subset=["ambient_temperature_c"]
    ).copy()

    unmatched = labeled[
        labeled["ambient_temperature_c"].isna()
    ].copy()

    labeled.to_csv(
        OUTPUT_DIR / "condition_labeled_dataset.csv",
        index=False
    )

    matched.to_csv(
        OUTPUT_DIR / "matched_temperature_dataset.csv",
        index=False
    )

    unmatched.to_csv(
        OUTPUT_DIR / "unmatched_records.csv",
        index=False
    )

    schedule.to_csv(
        OUTPUT_DIR / "temperature_schedule.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "temperature_condition_summary.csv",
        index=False
    )

    print("\nEXPORTED FILES")
    print("-" * 50)

    print("condition_labeled_dataset.csv")
    print("matched_temperature_dataset.csv")
    print("unmatched_records.csv")
    print("temperature_schedule.csv")
    print("temperature_condition_summary.csv")


# ==========================================
# 9. MAIN PROGRAM
# ==========================================

def main():

    dataset, timing = load_files()

    dataset = validate_dataset(dataset)

    schedule = extract_schedule(timing)

    print("\nSCHEDULE INFORMATION")
    print("-" * 50)

    print("Schedule entries:", len(schedule))
    print(
        schedule[
            [
                "participant id",
                "session",
                "ambient_temperature_c"
            ]
        ].to_string(index=False)
    )

    labeled = assign_conditions(
        dataset,
        schedule
    )

    summary = calculate_temperature_summary(
        labeled
    )

    matched_count = labeled[
        "ambient_temperature_c"
    ].notna().sum()

    unmatched_count = len(labeled) - matched_count

    print("\nMATCHING RESULTS")
    print("-" * 50)

    print("Total records:", len(labeled))
    print("Matched records:", matched_count)
    print("Unmatched records:", unmatched_count)

    print("\nRECORDS PER TEMPERATURE")

    print(
        labeled.groupby(
            "ambient_temperature_c",
            dropna=False
        ).size().to_string()
    )

    print("\nTEMPERATURE AND PHASE SUMMARY")

    print(
        summary.to_string(index=False)
    )

    export_results(
        labeled,
        schedule,
        summary
    )

    print("\nTEMPERATURE CLASSIFICATION COMPLETED.")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nPROGRAM ERROR:")
        print(error)
