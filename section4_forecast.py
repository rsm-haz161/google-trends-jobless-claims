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

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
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


# ─────────────────────────────────────────────────────────────────────────────
# Extra 1 · Enhance forecasts_all.csv with pre-computed loss differentials
#            (for E's DM / CW tests — no stats needed from D's side)
# ─────────────────────────────────────────────────────────────────────────────

print("\nAdding loss-differential columns for Section 5 …")

results["sq_err_ar"]  = results["err_ar"]  ** 2
results["sq_err_arx"] = results["err_arx"] ** 2
results["loss_diff"]  = results["sq_err_ar"] - results["sq_err_arx"]  # >0 means ARX wins

# Cumulative loss diff within each (download, state, period) group
results["cum_loss_diff"] = (
    results
    .sort_values("week_end")
    .groupby(["download", "state", "period"])["loss_diff"]
    .cumsum()
)

results.to_csv(OUT / "forecasts_all.csv", index=False)
print("  forecasts_all.csv updated with sq_err_ar, sq_err_arx, loss_diff, cum_loss_diff")


# ─────────────────────────────────────────────────────────────────────────────
# Extra 2 · Coefficient summary table  (for A's Section 4 write-up)
# ─────────────────────────────────────────────────────────────────────────────

print("\nBuilding coefficient summary table …")

def coef_table(data_path: Path, download_label: str) -> pd.DataFrame:
    df = pd.read_csv(data_path, parse_dates=DATE_COLS)
    rows = []
    for state, period in GROUPS:
        train = df[
            (df["state"] == state) & (df["period"] == period) & (df["sample"] == "train")
        ]
        y  = train["target_log_claims"]
        X1 = sm.add_constant(train[["log_claims_lag2"]])
        X2 = sm.add_constant(train[["log_claims_lag2", "GT_lag1"]])
        r1 = sm.OLS(y, X1).fit()
        r2 = sm.OLS(y, X2).fit()
        rows.append({
            "download": download_label, "state": state, "period": period,
            "AR_const": r1.params["const"],        "AR_const_p": r1.pvalues["const"],
            "AR_phi":   r1.params["log_claims_lag2"], "AR_phi_p": r1.pvalues["log_claims_lag2"],
            "AR_R2":    r1.rsquared,
            "ARX_const": r2.params["const"],       "ARX_const_p": r2.pvalues["const"],
            "ARX_delta": r2.params["log_claims_lag2"], "ARX_delta_p": r2.pvalues["log_claims_lag2"],
            "ARX_beta":  r2.params["GT_lag1"],     "ARX_beta_p": r2.pvalues["GT_lag1"],
            "ARX_R2":    r2.rsquared,
            "n_train":   len(train),
        })
    return pd.DataFrame(rows)

coef_main = coef_table(ROOT / "processed" / "model_ready_main.csv",       "main")
coef_rob  = coef_table(ROOT / "processed" / "model_ready_robustness.csv", "robustness")
coef_all  = pd.concat([coef_main, coef_rob], ignore_index=True)
coef_all.to_csv(OUT / "coefficients_summary.csv", index=False, float_format="%.6f")
print("  coefficients_summary.csv saved")


# ─────────────────────────────────────────────────────────────────────────────
# Extra 3 · Forecast plots  (actual vs AR vs ARX, one panel per group)
# ─────────────────────────────────────────────────────────────────────────────

print("\nGenerating forecast plots …")

PERIOD_LABEL = {"pre_pandemic": "2016–2019", "post_pandemic": "2022–2025"}
main_fc = results[results["download"] == "main"].copy()

fig, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
fig.suptitle("Section 4 · One-week-ahead forecasts vs actual log claims\n"
             "(test period, main GT download)", fontsize=12, fontweight="bold")

for ax, (state, period) in zip(axes.flatten(), GROUPS):
    g = main_fc[(main_fc["state"] == state) & (main_fc["period"] == period)].sort_values("week_end")
    ax.plot(g["week_end"], g["target_log_claims"], color="black", lw=1.5,
            label="Actual", zorder=3)
    ax.plot(g["week_end"], g["fc_ar"],  color="#2166ac", lw=1, ls="--",
            label="AR benchmark", zorder=2)
    ax.plot(g["week_end"], g["fc_arx"], color="#d6604d", lw=1, ls="-.",
            label="ARX (+ GT)", zorder=2)
    ax.set_title(f"{state} · {PERIOD_LABEL[period]}", fontsize=10, fontweight="bold")
    ax.set_ylabel("log claims", fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(alpha=0.3)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3,
           fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.02))

plot_path = OUT / "forecast_plots.png"
fig.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  forecast_plots.png saved")

print("\nAll Section 4 outputs written to output/")
print("  forecasts_all.csv          — predictions + loss differentials (for E)")
print("  coefficients_summary.csv   — OLS coefficients for all 6 groups (for A)")
print("  forecast_plots.png         — actual vs AR vs ARX (for the paper)")
print("  training_coefficients_*.txt — full OLS tables")
