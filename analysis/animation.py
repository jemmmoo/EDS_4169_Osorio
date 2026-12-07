
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "outputs" / "tables" / "condition_labeled_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "animations"


def load_data():
    """Load matched records and prepare required columns."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    required = [
        "time",
        "participant id",
        "day #",
        "T_es",
        "T_pred(2pts)",
        "T_pred(3pts)",
        "ambient_temperature_c",
        "phase"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["time"] = pd.to_datetime(df["time"], errors="coerce")

    numeric_columns = [
        "T_es",
        "T_pred(2pts)",
        "T_pred(3pts)",
        "ambient_temperature_c"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required).copy()

    return df


def add_animation_controls(fig, frame_names, duration=150):
    """Add play, pause, and slider controls."""
    fig.update_layout(
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.05,
                "y": -0.18,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": duration, "redraw": True},
                                "transition": {"duration": 0},
                                "fromcurrent": True
                            }
                        ]
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0}
                            }
                        ]
                    }
                ]
            }
        ],
        sliders=[
            {
                "active": 0,
                "currentvalue": {"prefix": "Frame: "},
                "steps": [
                    {
                        "label": str(name),
                        "method": "animate",
                        "args": [
                            [str(i)],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                                "transition": {"duration": 0}
                            }
                        ]
                    }
                    for i, name in enumerate(frame_names)
                ]
            }
        ]
    )

    return fig


def create_temperature_animation(df):
    """Animate wearable and predicted temperatures over time."""

    participant_counts = df["participant id"].value_counts()
    participant = participant_counts.index[0]

    participant_df = df[df["participant id"] == participant].copy()

    selected_day = participant_df["day #"].value_counts().index[0]

    selected = participant_df[
        participant_df["day #"] == selected_day
    ].copy()

    selected = selected.sort_values("time")

    selected["minute"] = selected["time"].dt.floor("min")

    minute_data = (
        selected.groupby("minute")
        .agg(
            T_es=("T_es", "mean"),
            T_pred_2pts=("T_pred(2pts)", "mean"),
            T_pred_3pts=("T_pred(3pts)", "mean")
        )
        .reset_index()
    )

    if len(minute_data) < 2:
        raise ValueError("Not enough time records for the first animation.")

    # Limit frames to keep the animation responsive.
    frame_indices = np.unique(
        np.linspace(
            0,
            len(minute_data) - 1,
            min(120, len(minute_data)),
            dtype=int
        )
    )

    initial = minute_data.iloc[:frame_indices[0] + 1]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=initial["minute"],
                y=initial["T_es"],
                mode="lines",
                name="T_es"
            ),
            go.Scatter(
                x=initial["minute"],
                y=initial["T_pred_2pts"],
                mode="lines",
                name="T_pred (2pts)"
            ),
            go.Scatter(
                x=initial["minute"],
                y=initial["T_pred_3pts"],
                mode="lines",
                name="T_pred (3pts)"
            )
        ]
    )

    frames = []

    for index in frame_indices:
        current = minute_data.iloc[:index + 1]

        frames.append(
            go.Frame(
                name=str(index),
                data=[
                    go.Scatter(
                        x=current["minute"],
                        y=current["T_es"]
                    ),
                    go.Scatter(
                        x=current["minute"],
                        y=current["T_pred_2pts"]
                    ),
                    go.Scatter(
                        x=current["minute"],
                        y=current["T_pred_3pts"]
                    )
                ],
                traces=[0, 1, 2]
            )
        )

    fig.frames = frames

    fig.update_layout(
        title=f"Animated Temperature Readings: {participant}, Day {selected_day}",
        xaxis_title="Time",
        yaxis_title="Temperature (°C)",
        template="plotly_white",
        hovermode="x unified"
    )

    frame_names = [
        minute_data.iloc[index]["minute"].strftime("%H:%M")
        for index in frame_indices
    ]

    add_animation_controls(fig, frame_names, duration=180)

    output = OUTPUT_DIR / "01_animated_temperature_readings.html"
    fig.write_html(output, include_plotlyjs=True, auto_open=False)

    print(f"Saved: {output}")


def create_error_animation(df):
    """Animate prediction MAE across temperatures and phases."""

    df = df.copy()

    df["error_2pts"] = (
        df["T_pred(2pts)"] - df["T_es"]
    ).abs()

    df["error_3pts"] = (
        df["T_pred(3pts)"] - df["T_es"]
    ).abs()

    summary = (
        df.groupby(["phase", "ambient_temperature_c"])
        .agg(
            mae_2pts=("error_2pts", "mean"),
            mae_3pts=("error_3pts", "mean")
        )
        .reset_index()
    )

    phases = ["Rest", "Exercise", "Wind"]
    temperatures = sorted(df["ambient_temperature_c"].unique())

    available_phases = [
        phase for phase in phases
        if phase in summary["phase"].unique()
    ]

    if not available_phases:
        raise ValueError("No valid experimental phases found.")

    def get_phase_data(phase):
        phase_data = (
            summary[summary["phase"] == phase]
            .set_index("ambient_temperature_c")
            .reindex(temperatures)
        )

        return phase_data

    first_phase = available_phases[0]
    first_data = get_phase_data(first_phase)

    fig = go.Figure(
        data=[
            go.Bar(
                x=[f"{temp}°C" for temp in temperatures],
                y=first_data["mae_2pts"],
                name="T_pred (2pts)"
            ),
            go.Bar(
                x=[f"{temp}°C" for temp in temperatures],
                y=first_data["mae_3pts"],
                name="T_pred (3pts)"
            )
        ]
    )

    frames = []

    for phase in available_phases:
        phase_data = get_phase_data(phase)

        frames.append(
            go.Frame(
                name=phase,
                data=[
                    go.Bar(
                        x=[f"{temp}°C" for temp in temperatures],
                        y=phase_data["mae_2pts"]
                    ),
                    go.Bar(
                        x=[f"{temp}°C" for temp in temperatures],
                        y=phase_data["mae_3pts"]
                    )
                ],
                traces=[0, 1]
            )
        )

    fig.frames = frames

    fig.update_layout(
        title=f"Animated Prediction Error Comparison: {first_phase}",
        xaxis_title="Ambient Temperature",
        yaxis_title="Mean Absolute Error (°C)",
        barmode="group",
        template="plotly_white"
    )

    fig.update_layout(
        sliders=[
            {
                "active": 0,
                "currentvalue": {"prefix": "Experimental phase: "},
                "steps": [
                    {
                        "label": phase,
                        "method": "animate",
                        "args": [
                            [phase],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                                "transition": {"duration": 0}
                            }
                        ]
                    }
                    for phase in available_phases
                ]
            }
        ],
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.05,
                "y": -0.18,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 900, "redraw": True},
                                "transition": {"duration": 300},
                                "fromcurrent": True
                            }
                        ]
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate"
                            }
                        ]
                    }
                ]
            }
        ]
    )

    output = OUTPUT_DIR / "02_animated_prediction_errors.html"
    fig.write_html(output, include_plotlyjs=True, auto_open=False)

    print(f"Saved: {output}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading matched dataset...")
    df = load_data()

    print(f"Matched records: {len(df):,}")

    print("\nCreating animation 1...")
    create_temperature_animation(df)

    print("\nCreating animation 2...")
    create_error_animation(df)

    print("\nANIMATION GENERATION COMPLETE")
    print(f"Animations saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
