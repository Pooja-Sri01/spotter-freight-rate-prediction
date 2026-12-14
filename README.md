# Spotter Freight Rate Prediction

A reproducible CatBoost regression solution for the Spotter Machine Learning Engineer assessment.

## Project structure

- `data/`: supplied CSV files
- `train.py`: chronological validation, model fitting, and prediction generation
- `score.py`: output validation and December chart generation
- `models/`: saved CatBoost model (generated when training runs)
- `outputs/`: final CSVs and scorer chart (generated when training runs)

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

## Run

From the repository root:

```bash
python train.py
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs_completed.csv
```

The prediction file contains exactly `load_id,predicted_rate`. The scorer creates
`scorer_results/candidate_december.png`.

## Validation design

The labeled development data covers January 1 through October 31, 2025.
The assessment validation file covers November and December 2025. To imitate
future deployment, the model is evaluated chronologically: January–September
is used for fitting and October is held out. The final model is then refit on
all labeled rows.

The October experiment reported MAE about $114.05, RMSE about $647.02, and
R² about 0.8208 for the shared feature set used by both the validation and
December inputs. These are local holdout metrics, not Spotter's hidden
validation score.

## Features and preprocessing

The model uses pickup, delivery, distance, equipment, weight, and date-derived
calendar features. Pickup, delivery, and equipment are treated as categorical
features by CatBoost. Missing numeric weight values are handled natively by
CatBoost. The selected feature set is deliberately restricted to columns
available in the December chart inputs as well as the training/validation data.
This avoids fabricating missing December fields such as coordinates,
market_index, or quote_signal.

## Reproducibility

Random seed: 42. Model hyperparameters and split logic are defined in `train.py`.
