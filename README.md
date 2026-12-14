# Spotter Freight Rate Prediction

A reproducible CatBoost regression solution for the Spotter Machine Learning Engineer assessment.

## Requirements
- Python 3.11 recommended
- Assessment-provided CSV input files
- Dependencies listed in requirements.txt

## Input Data
The assessment CSV files are not included in this repository.
Place the following files inside the data folder:
- train_test.csv
- validation.csv
- validation_predictions_template.csv
- december_chart_inputs.csv

## Setup
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

## Run
python train.py
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs_completed.csv

## Validation Design
January-September 2025: Training
October 2025: Chronological holdout
All labeled rows: Final model retraining

October holdout metrics:
- MAE: $114.05
- RMSE: $647.02
- R2: 0.8208

These are local holdout metrics, not Spotter's hidden validation score.

## Features
Pickup, delivery, distance, equipment, weight, and date-derived calendar features.

CatBoost handles categorical features and missing numeric weight values.

The feature set is restricted to columns available in all required datasets.

## Reproducibility
- Model: CatBoost Regressor
- Random seed: 42
- Model configuration: train.py
- Saved model: models/freight_rate_catboost.cbm

The supplied scorer validates output structure and December constraints. Spotter calculates final hidden validation metrics.
