from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CAT_COLS = ["pickup", "delivery", "equipment"]

def make_features(frame):
    required = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    X = frame[required].copy()
    X["date"] = pd.to_datetime(X["date"], errors="coerce")
    if X["date"].isna().any():
        raise ValueError("Invalid dates found.")
    X["month"] = X["date"].dt.month
    X["day_of_month"] = X["date"].dt.day
    X["day_of_year"] = X["date"].dt.dayofyear
    X["day_of_week"] = X["date"].dt.dayofweek
    X["date_ordinal"] = X["date"].map(pd.Timestamp.toordinal)
    X = X.drop(columns=["date"])
    for col in CAT_COLS:
        X[col] = X[col].fillna("Unknown").astype(str)
    for col in ["distance", "weight"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    return X

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()
    data_dir, out_dir, model_dir = Path(args.data_dir), Path(args.output_dir), Path(args.model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data_dir/"train_test.csv")
    validation = pd.read_csv(data_dir/"validation.csv")
    template = pd.read_csv(data_dir/"validation_predictions_template.csv")
    december = pd.read_csv(data_dir/"december_chart_inputs.csv")

    if "posted_rate" not in train:
        raise ValueError("Training data must contain posted_rate.")
    if train["posted_rate"].isna().any() or (train["posted_rate"] <= 0).any():
        raise ValueError("posted_rate must be present and positive.")
    if validation["load_id"].isna().any() or validation["load_id"].duplicated().any():
        raise ValueError("Validation load_id values must be unique and present.")
    if template["load_id"].tolist() != validation["load_id"].tolist():
        raise ValueError("Template load_id order does not match validation.csv.")

    # Time-based holdout: train Jan-Sep; validate on the later month, October.
    train_dates = pd.to_datetime(train["date"])
    fit_mask = train_dates < "2025-10-01"
    holdout_mask = train_dates >= "2025-10-01"
    X = make_features(train)
    y = train["posted_rate"].astype(float)
    cat_idx = [X.columns.get_loc(c) for c in CAT_COLS]

    candidate = CatBoostRegressor(
        iterations=900, depth=8, learning_rate=0.05,
        loss_function="MAE", eval_metric="MAE", l2_leaf_reg=5,
        random_seed=42, verbose=False, allow_writing_files=False
    )
    candidate.fit(
        X.loc[fit_mask], y.loc[fit_mask], cat_features=cat_idx,
        eval_set=(X.loc[holdout_mask], y.loc[holdout_mask]),
        early_stopping_rounds=100, verbose=False
    )
    holdout_pred = candidate.predict(X.loc[holdout_mask])
    mae = mean_absolute_error(y.loc[holdout_mask], holdout_pred)
    rmse = mean_squared_error(y.loc[holdout_mask], holdout_pred) ** 0.5
    r2 = r2_score(y.loc[holdout_mask], holdout_pred)
    print(f"October holdout | MAE=${mae:,.2f} | RMSE=${rmse:,.2f} | R2={r2:.4f}")
    print(f"Best iteration: {candidate.best_iteration_}")

    # Refit on all labeled data using the selected iteration count.
    final_model = CatBoostRegressor(
        iterations=candidate.best_iteration_ + 1, depth=8,
        learning_rate=0.05, loss_function="MAE", l2_leaf_reg=5,
        random_seed=42, verbose=False, allow_writing_files=False
    )
    final_model.fit(X, y, cat_features=cat_idx, verbose=False)
    final_model.save_model(model_dir/"freight_rate_catboost.cbm")

    val_pred = np.maximum(final_model.predict(make_features(validation)), 0.01)
    template["predicted_rate"] = val_pred
    template.to_csv(out_dir/"validation_predictions.csv", index=False)

    dec_pred = np.maximum(final_model.predict(make_features(december)), 0.01)
    december["predicted_rate"] = dec_pred
    december.to_csv(out_dir/"december_chart_inputs_completed.csv", index=False)
    print(f"Saved {len(template):,} validation predictions.")
    print(f"Saved {len(december):,} December predictions.")

if __name__ == "__main__":
    main()
