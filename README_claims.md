# Initial Claims Data & Exploratory Analysis

**Status:** Data preparation, EDA and forecast alignment are complete. All 2,520 Trends rows across both downloads matched the supplied FRED data. The data contributor adopted the working forecast specification on December 2, 2026 (Pacific time); other team members have not separately confirmed it. Use the two `model_ready` CSVs for modeling.

## Reproduce

From this folder, run `python3 -m pip install -r requirements.txt` and `python3 claims_pipeline.py` (or open `claims_data_and_eda.ipynb` in Jupyter). The three original FRED CSVs are included in `raw_claims/`, so the complete pipeline can be reproduced offline. Existing raw files are never overwritten. The script downloads these series only if they are not already in `raw_claims/`. If automatic download fails, download the following CSVs in a browser and save under the indicated names, then rerun:

- [CAICLAIMS](https://fred.stlouisfed.org/graph/fredgraph.csv?id=CAICLAIMS&cosd=2016-01-02&coed=2026-01-03) → `raw_claims/CAICLAIMS.csv`
- [TXICLAIMS](https://fred.stlouisfed.org/graph/fredgraph.csv?id=TXICLAIMS&cosd=2016-01-02&coed=2026-01-03) → `raw_claims/TXICLAIMS.csv`
- [MIICLAIMS](https://fred.stlouisfed.org/graph/fredgraph.csv?id=MIICLAIMS&cosd=2016-01-02&coed=2026-01-03) → `raw_claims/MIICLAIMS.csv`

Each source is U.S. Employment and Training Administration, via FRED, weekly ending Saturday, number, not seasonally adjusted. Cite the individual series pages (https://fred.stlouisfed.org/series/CAICLAIMS, https://fred.stlouisfed.org/series/TXICLAIMS, https://fred.stlouisfed.org/series/MIICLAIMS) with actual retrieval date if known (the exact original download time was not independently verified). `python3 claims_pipeline.py --trends-only` regenerates just the Trends outputs offline.

## Methods and decisions

The teammate's configuration specifies CA, TX, MI, 2016–2019 and 2022–2025. This implementation follows the state-level design in the teammate's repository, rather than national seasonally adjusted ICSA on the proposal slide; the whole team has not separately confirmed it. Original Trends files and settings are unchanged. We assume the Sunday dates describe full Sunday–Saturday reference weeks, consistent with the supplied suggested query ranges; the original export does not separately prove the exact requested dates. The initial cross-year week is kept as `boundary` and excluded from EDA; the remaining 156 training and 53 testing weeks per group follow the teammate's proposed split, even when the last week ends in January. Reference-week dates are unchanged; forecast predictors are constructed separately.

Claims are checked for duplicates, Saturday dates, missing observations, nonpositive values and integer validity. Left join preserves all Trends weeks. Missing matches and nonpositive claims trigger a failure rather than being imputed. The natural log is only defined for positive claims. Within each formal state-period sample, a 1.5 IQR rule flags unusual claims, never deletes them; these retrospective flags are not model features. Raw claims are retained. EDA uses contiguous formal observations separately within each state and period; the 2020–2021 gap is never treated as a one-week lag. Standard deviation is sample SD; lag-1 autocorrelation is Pearson correlation of adjacent weeks; ADF uses a constant and AIC-selected lag, with 5% rejection threshold. ADF non-rejection is not proof of nonstationarity. Full-sample EDA is descriptive, not for tuning models on the test set. ACF is plotted through 52 weeks, including potential annual seasonality. The state series are NSA: seasonality should be addressed by modelers if appropriate.

Google Trends zeros are preserved, not treated as missing. Independently normalized state/period/query indexes cannot be compared in absolute level. Repeat downloads are alternative measurements of the same weeks, not additional independent observations. Full-window normalization and retrospective downloads can incorporate future information; FRED series may be revised. The chosen lags are conservative assumptions; exact historical state release dates, holidays, delays, Trends availability and data vintages have not been verified. Without vintage data and as-of scaling, describe modeling as retrospective/pseudo-out-of-sample rather than real-time. Do not use `sample`, `claims_outlier_flag`, contemporaneous GT, or same-week claims as predictors. Do not select keywords, specifications or transformations using the test results.

## Forecast specification and modeling handoff

The target is log claims for Saturday-ending reference week t. The nominal forecast origin is Thursday of week t, after the normally scheduled 08:30 Eastern Time claims report, two days before the target week ends. Use the preceding complete week's search index (`GT_lag1`) and claims from two reference weeks earlier (`log_claims_lag2`). This is a one-reference-week-ahead design relative to GT, not a forecast exactly seven days before the target week ends. The claims lag is conservative because detailed state data can lag the advance report. See [DOL state-report timing](https://www.dol.gov/node/164498) and [DOL release-time guidance](https://www.dol.gov/taxonomy/term/18353?page=0). `forecast_origin_nominal` is a calendar convention, not an observed release timestamp. Original GT settings remain unchanged; see `config/forecast_settings.json` for the adopted specification.

| Model | Target | Predictors |
|---|---|---|
| Lag-2 autoregressive benchmark | `target_log_claims` | `log_claims_lag2` |
| GT-augmented model (ARX) | `target_log_claims` | `log_claims_lag2`, `GT_lag1` |

Use identical target weeks and train/test splits for both models and both downloads. Estimate separate state-period models unless a pooled design is explicitly justified. This handoff does not fit or evaluate models. Additional historical lags and calendar features must be available at the assumed forecast origin. Rolling-origin evaluation may use prior test-period observations when available; it is not fixed-origin multi-step forecasting. Fit transformations and select models on training data only. Historical releases (including exceptions), search data availability, revised claims and full-window Trends normalization prevent a strict real-time interpretation. Use retrospective pseudo-out-of-sample terminology.

Lags are computed separately within each state-period; exact 7- and 14-day differences are checked. The first boundary week is context only, and the first training target per group is omitted for insufficient within-group lag-2 history. This balanced convention deliberately does not import extra pre-window claims observations even when available. Each group retains **155 training and 53 test targets**. Each master contains 1,260 rows and each model-ready table contains **1,248 rows (930 train, 318 test)** with no missing predictors. All test dates remain intact; both downloads share identical target observations. EDA still uses all 209 formal reference weeks per group.

## Outputs

The two complete master files, now containing forecast alignment columns, are `processed/master_dataset_main.csv` and `processed/master_dataset_robustness.csv`. Each contains 1,260 rows: 936 train, 318 test, 6 boundary; all 1,254 formal observations have positive matched claims and a valid natural log. Each state-period has 209 formal weeks (156 train, 53 test). The 523 raw weekly observations per state span January 2, 2016 to January 3, 2026, with no missing weeks, missing values, duplicate dates or nonpositive values. The 2020–2021 gap is excluded from the analysis by design.

Use `processed/model_ready_main.csv` and `processed/model_ready_robustness.csv` as modeling inputs. Audit and analysis files are under `results/`: `forecast_alignment_audit.csv`, `claims_sources.csv`, `claims_raw_audit.csv`, `merge_audit.csv`, `claims_outlier_flags.csv`, `combined_descriptive_statistics.csv`, `combined_adf_results.csv`, `combined_correlations.csv`, and `combined_figures/`. Trends-only outputs include `trends_audit.csv`, `trends_download_comparison.csv`, `trends_descriptive_statistics.csv`, `trends_adf_results.csv`, and `trends_figures/`. See `EDA_findings.md` for a concise interpretation of the actual results and `results/combined_figures/main_overview.png` for a compact visualization. 


## Data dictionary

| Column | Definition |
|---|---|
| state | CA, TX or MI |
| period | pre_pandemic or post_pandemic |
| week_start | Sunday date from original Trends export |
| week_end | Saturday reference date, week_start + six days |
| GT | Google Trends search interest for unemployment benefits, 0–100 |
| sample | train, test or boundary; proposed teammate split |
| cross_year_week | Sunday and Saturday belong to different calendar years |
| gt_download | main or robustness |
| claims | Actual state initial claims (NSA), after FRED retrieval |
| log_claims | Natural log of positive claims |
| claims_match | Whether the state/date key is present in FRED |
| claims_outlier_flag | Retrospective within-group IQR diagnostic, not a model feature |

| forecast_origin_nominal | Nominal Thursday of target week, not verified historical release date |
| GT_lag1 | Search index from the preceding reference week |
| GT_lag1_week_end | Saturday of the GT source week (7 days before target week end) |
| log_claims_lag2 | Log claims from two reference weeks earlier |
| claims_lag2_week_end | Saturday of the claims source week (14 days before target week end) |
| forecast_eligible | Formal target with both lagged predictors present |
| forecast_exclusion_reason | Why a row is kept only as context; blank if eligible |
| target_log_claims | Model-ready table: dependent variable, log target claims |
| target_claims | Model-ready table: raw target claims for evaluation, NOT a predictor |

Original teammate README is preserved as `README_google_trends_original.md`. The project is a read-only copy plus new outputs; no GitHub changes were made.
