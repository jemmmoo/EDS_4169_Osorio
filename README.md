# BIO-03: Wearable Thermal Calibration

## Project Overview

This project is a Flask-based engineering data analytics application that analyzes wearable temperature measurements and compares them with synchronized reference temperature readings.

The application integrates data preprocessing, statistical analysis, prediction error evaluation, data visualization, interactive animations, and user authentication.

## Research Objectives

- Analyze wearable and reference temperature measurements.
- Evaluate prediction errors using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).
- Examine temperature conditions and experimental phases.
- Perform descriptive statistics, correlation analysis, outlier assessment, and group comparisons.
- Present research findings through static graphs and interactive data animations.
- Provide a web-based dashboard for exploring research results.

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Matplotlib
- Plotly
- SQLite
- Flask-Login
- Flask-WTF
- Flask-SQLAlchemy
- Flask-Bcrypt
- Pytest
- Pytest-Cov

## Project Structure

```text
EDS_4169_Osorio/
|
|-- analysis/
|-- data/
|-- outputs/
|   |-- graphs/
|   |-- animations/
|   |-- tables/
|
|-- static/
|-- templates/
|-- tests/
|   |-- test_app.py
|
|-- app.py
|-- config.py
|-- forms.py
|-- models.py
|-- main.py
|-- filter_dataset.py
|-- evaluate_predictions.py
|-- requirements.txt
|-- README.md
```

## Installation

1. Create and activate a virtual environment.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Data Analysis

Run the following commands in order:

```bash
python main.py
python filter_dataset.py
python -m analysis.statistics
python -m analysis.visualization
python -m analysis.animation
python evaluate_predictions.py
```

The generated research outputs are saved in the `outputs/` directory.

## Running the Flask Application

Start the application:

```bash
python app.py
```

Open your browser and visit:

http://127.0.0.1:5000

Users can register, log in, access the protected research dashboard, view statistical analyses, and explore visual