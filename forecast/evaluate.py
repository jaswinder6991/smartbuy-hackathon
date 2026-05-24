"""
Evaluate baseline vs LightGBM model on the 3 public validation splits.
Run: python forecast/evaluate.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from fit_predict import fit_predict

DATA_DIR = Path(__file__).parent.parent / "data" / "data"

train    = pd.read_csv(DATA_DIR / "ordi_train_public.csv", parse_dates=["ds"])
splits   = pd.read_csv(DATA_DIR / "validation_splits.csv",
                       parse_dates=["train_start","train_end","valid_start","valid_end"])
horizon_df = pd.read_csv(DATA_DIR / "forecast_horizon.csv")
template   = pd.read_csv(Path(__file__).parent.parent / "data" / "submissions" / "submission_template.csv")

train = train.sort_values("ds").reset_index(drop=True)


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred) ** 0.5

def mape(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-8, None))) * 100

def smape(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    denom = np.clip((np.abs(y_true) + np.abs(y_pred)) / 2, 1e-8, None)
    return np.mean(np.abs(y_true - y_pred) / denom) * 100

def evaluate(y_true, y_pred):
    return {
        "MAE":    mean_absolute_error(y_true, y_pred),
        "RMSE":   rmse(y_true, y_pred),
        "MAPE_%": mape(y_true, y_pred),
        "sMAPE_%":smape(y_true, y_pred),
    }

def baseline_fit_predict(train_df, horizon, future_df=None):
    return np.repeat(train_df["y"].iloc[-1], horizon)


print("="*60)
print("Cross-validation on 3 public splits")
print("="*60)

baseline_results = []
lgbm_results = []

for _, split in splits.iterrows():
    fold = int(split["fold"])
    tr = train[(train.ds >= split.train_start) & (train.ds <= split.train_end)].copy().reset_index(drop=True)
    va = train[(train.ds >= split.valid_start)  & (train.ds <= split.valid_end)].copy().reset_index(drop=True)
    future = va[["ds"]].copy()
    future.insert(0, "horizon_step", np.arange(1, len(va)+1))

    # Baseline
    b_pred = baseline_fit_predict(tr, len(va), future)
    b_met  = evaluate(va["y"], b_pred)
    b_met["fold"] = fold
    baseline_results.append(b_met)

    # LightGBM
    print(f"\nFold {fold}: training LightGBM ({len(tr)} rows → predict {len(va)} steps)...")
    l_pred = fit_predict(tr, len(va), future)
    l_met  = evaluate(va["y"], l_pred)
    l_met["fold"] = fold
    lgbm_results.append(l_met)

    print(f"  Baseline MAE: {b_met['MAE']:.2f}  |  LightGBM MAE: {l_met['MAE']:.2f}  "
          f"(improvement: {(b_met['MAE']-l_met['MAE'])/b_met['MAE']*100:.1f}%)")

baseline_df = pd.DataFrame(baseline_results)
lgbm_df     = pd.DataFrame(lgbm_results)

print("\n" + "="*60)
print("SUMMARY — mean across folds")
print("="*60)
for label, df in [("Baseline (repeat last)", baseline_df), ("LightGBM (ours)", lgbm_df)]:
    means = df[["MAE","RMSE","MAPE_%","sMAPE_%"]].mean()
    print(f"\n{label}:")
    print(f"  MAE={means['MAE']:.3f}  RMSE={means['RMSE']:.3f}  "
          f"MAPE={means['MAPE_%']:.2f}%  sMAPE={means['sMAPE_%']:.2f}%")

improvement = (baseline_df["MAE"].mean() - lgbm_df["MAE"].mean()) / baseline_df["MAE"].mean() * 100
print(f"\nMAE improvement over baseline: {improvement:.1f}%")

# ── Generate final submission ─────────────────────────────────────────────────
print("\n" + "="*60)
print("Generating final submission (train on all data)...")
print("="*60)

last_ds   = train["ds"].max()
step_size = pd.Timedelta("7 days")
future_dates = [last_ds + step_size * i for i in range(1, 27)]
final_future = pd.DataFrame({
    "horizon_step": range(1, 27),
    "ds": pd.to_datetime(future_dates),
})

final_preds = fit_predict(train, horizon=26, future_df=final_future)

submission = template.copy()
submission["y_pred"]    = final_preds
submission["team_name"] = "smartbuy_team"

out_path = Path(__file__).parent.parent / "data" / "submissions" / "smartbuy_team_submission.csv"
submission.to_csv(out_path, index=False)

print(f"\nFinal predictions (first 10):")
print(submission.head(10).to_string(index=False))
print(f"\nSubmission saved → {out_path}")
