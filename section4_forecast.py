"""
MGTF 405 · Section 4 · State-level UI claims forecast
======================================================
Target   : log(state initial claims), NSA, week ending Saturday t
           CAICLAIMS / MIICLAIMS / TXICLAIMS  (FRED, via C's pipeline)

Models
------
  AR  (benchmark): y_t = α + φ · y_{t−2} + ε_t
  ARX (augmented): y_t = γ + δ · y_{t−2} + β · x_{t−1} + u_t
  where x_{t−1} = Google Trends for "unemployment benefits" (same state)

Estimation
----------
  Expanding-window OLS.  At each test origin (Thursday of week t),
  the fit uses all observations with week_end ≤ t − 14 days, so
  only outcomes that would be published by that Thursday are included.
  First test origin: 154 observations.  Last: 206.

Data input : processed/model_ready_main.csv       (main GT download)
             processed/model_ready_robustness.csv  (repeat GT download)
Groups     : 3 states × 2 periods = 6, estimated separately
Training   : 155 targets per group  |  Test: 53 targets per group
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

GROUPS = [
    ("CA", "pre_pandemic"),
    ("CA", "post_pandemic"),
    ("MI", "pre_pandemic"),
    ("MI", "post_pandemic"),
    ("TX", "pre_pandemic"),
    ("TX", "post_pandemic"),
]

DATE_COLS = ["week_start", "week_end",
             "forecast_origin_nominal", "GT_lag1_week_end", "claims_lag2_week_end"]


# ─────────────────────────────────────────────────────────────────────────────
# Core: expanding-window forecast for one download file
# ─────────────────────────────────────────────────────────────────────────────

def run_forecast(data_path: Path, download_label: str) -> pd.DataFrame:
    """
    Run expanding-window AR and ARX forecasts for all 6 state-period groups.
    Returns a DataFrame with one row per test observation.
    """
    df = pd.read_csv(data_path, parse_dates=DATE_COLS)

    records: list[dict] = []

    for state, period in GROUPS:
        # All rows for this group (train + test), sorted chronologically
        grp = df[
            (df["state"] == state) &
            (df["period"] == period) &
            (df["sample"].isin(["train", "test"]))
        ].sort_values("week_end").reset_index(drop=True)

        test_rows = grp[grp["sample"] == "test"]

        for _, row in test_rows.iterrows():
            t = row["week_end"]

            # Expanding window: outcomes available at Thursday origin
            # Only weeks whose target has been published by t − 14 days
            cutoff   = t - pd.Timedelta(days=14)
            fit_data = grp[grp["week_end"] <= cutoff]

            y  = fit_data["target_log_claims"]
            X1 = sm.add_constant(fit_data[["log_claims_lag2"]])
            X2 = sm.add_constant(fit_data[["log_claims_lag2", "GT_lag1"]])

            res_ar  = sm.OLS(y, X1).fit()
            res_arx = sm.OLS(y, X2).fit()

            # Forecast regressors for week t (already in the row)
            x_ar  = np.array([1.0, row["log_claims_lag2"]])
            x_arx = np.array([1.0, row["log_claims_lag2"], row["GT_lag1"]])

            fc_ar  = float(x_ar  @ res_ar.params)
            fc_arx = float(x_arx @ res_arx.params)

            actual = row["target_log_claims"]

            records.append({
                "download":          download_label,
                "state":             state,
                "period":            period,
                "week_end":          t,
                "target_log_claims": actual,
                "target_claims":     row["target_claims"],
                "log_claims_lag2":   row["log_claims_lag2"],
                "GT_lag1":           row["GT_lag1"],
                "fc_ar":             fc_ar,
                "fc_arx":            fc_arx,
                "err_ar":            actual - fc_ar,
                "err_arx":           actual - fc_arx,
                "n_fit":             len(fit_data),
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Full-training-window coefficient estimates  (for Section 4 reporting)
# ─────────────────────────────────────────────────────────────────────────────

def training_coefficients(data_path: Path, download_label: str) -> None:
    df = pd.read_csv(data_path, parse_dates=DATE_COLS)
    lines = [f"Training-window OLS estimates  ({download_label} download)\n"]

    for state, period in GROUPS:
        train = df[
            (df["state"] == state) &
            (df["period"] == period) &
            (df["sample"] == "train")
        ].copy()

        y  = train["target_log_claims"]
        X1 = sm.add_constant(train[["log_claims_lag2"]])
        X2 = sm.add_constant(train[["log_claims_lag2", "GT_lag1"]])

        r_ar  = sm.OLS(y, X1).fit()
        r_arx = sm.OLS(y, X2).fit()

        lines.append(f"\n{'='*60}")
        lines.append(f"  {state}  {period}")
        lines.append(f"{'='*60}")
        lines.append("\n-- AR benchmark --")
        lines.append(str(r_ar.summary()))
        lines.append("\n-- ARX (GT-augmented) --")
        lines.append(str(r_arx.summary()))

    out = OUT / f"training_coefficients_{download_label}.txt"
    out.write_text("\n".join(lines))
    print(f"  Coefficient tables saved → {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

print("Running expanding-window forecasts …")
res_main = run_forecast(ROOT / "processed" / "model_ready_main.csv",        "main")
res_rob  = run_forecast(ROOT / "processed" / "model_ready_robustness.csv",  "robustness")

results = pd.concat([res_main, res_rob], ignore_index=True)
results.to_csv(OUT / "forecasts_all.csv", index=False)
print(f"Forecasts saved → output/forecasts_all.csv  ({len(results)} rows)")

print("\nSaving training-window coefficient tables …")
training_coefficients(ROOT / "processed" / "model_ready_main.csv",       "main")
training_coefficients(ROOT / "processed" / "model_ready_robustness.csv", "robustness")

# ─────────────────────────────────────────────────────────────────────────────
# Summary table (matches Table III in the paper)
# ─────────────────────────────────────────────────────────────────────────────

print("\n── Forecast accuracy (log-point RMSE and MAE) ───────────────────")
header = f"{'State':<5} {'Period':<14} {'AR RMSE':>8} {'Main RMSE':>10} {'Rep RMSE':>9}  {'AR MAE':>7} {'Main MAE':>9} {'Rep MAE':>8}"
print(header)
print("─" * len(header))

for state, period in GROUPS:
    ar_g    = res_main[(res_main["state"]==state) & (res_main["period"]==period)]
    main_g  = res_main[(res_main["state"]==state) & (res_main["period"]==period)]
    rob_g   = res_rob[ (res_rob["state"] ==state) & (res_rob["period"] ==period)]

    rmse_ar   = float(np.sqrt((ar_g["err_ar"]  **2).mean()))
    rmse_main = float(np.sqrt((main_g["err_arx"]**2).mean()))
    rmse_rob  = float(np.sqrt((rob_g["err_arx"] **2).mean()))
    mae_ar    = float(ar_g["err_ar"].abs().mean())
    mae_main  = float(main_g["err_arx"].abs().mean())
    mae_rob   = float(rob_g["err_arx"].abs().mean())

    prd = "pre" if "pre" in period else "post"
    print(f"{state:<5} {prd+'-pandemic':<14} "
          f"{rmse_ar:>8.4f} {rmse_main:>10.4f} {rmse_rob:>9.4f}  "
          f"{mae_ar:>7.4f} {mae_main:>9.4f} {mae_rob:>8.4f}")

# Pooled
rmse_ar_p   = float(np.sqrt((res_main["err_ar"]  **2).mean()))
rmse_main_p = float(np.sqrt((res_main["err_arx"] **2).mean()))
rmse_rob_p  = float(np.sqrt((res_rob["err_arx"]  **2).mean()))
mae_ar_p    = float(res_main["err_ar"].abs().mean())
mae_main_p  = float(res_main["err_arx"].abs().mean())
mae_rob_p   = float(res_rob["err_arx"].abs().mean())
print("─" * len(header))
print(f"{'All':<5} {'Pooled':<14} "
      f"{rmse_ar_p:>8.4f} {rmse_main_p:>10.4f} {rmse_rob_p:>9.4f}  "
      f"{mae_ar_p:>7.4f} {mae_main_p:>9.4f} {mae_rob_p:>8.4f}")

pct_rmse_main = (rmse_ar_p - rmse_main_p) / rmse_ar_p * 100
pct_rmse_rob  = (rmse_ar_p - rmse_rob_p)  / rmse_ar_p * 100
print(f"\nARX vs AR pooled RMSE: main {pct_rmse_main:+.2f}%,  robustness {pct_rmse_rob:+.2f}%")
print("  (positive = ARX improves on AR)")
