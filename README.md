# Google Trends and Unemployment Claims

This project examines whether Google Trends search interest improves out-of-sample forecasts of weekly initial unemployment insurance claims compared with an autoregressive (AR) benchmark. It studies California (CA), Michigan (MI), and Texas (TX) separately, before and after the initial COVID-19 shock.

## Research question and findings

Does adding Google Trends search interest improve the accuracy of weekly initial claims forecasts? We compare AR and Google Trends-augmented AR (ARX) forecasts using RMSE, MAE, the Diebold–Mariano (DM) test, and the Clark–West (CW) test for nested models.

For the main Google Trends download, ARX has lower test-set RMSE in three of six state-period groups. The largest reduction is 3.46% for California's pre-pandemic test period. Under the reported one-sided, four-lag HAC specification, none of the six main-download DM tests rejects equal accuracy at the 5% level. The unadjusted CW p-value for California pre-pandemic is 0.0433, but its Holm-adjusted p-value is 0.2597. These results do not support a consistent improvement across states and periods.

The repeated Google Trends download preserves the direction of the RMSE change in all six comparisons. This is a sensitivity check using one alternative download, not an independent replication or proof of stability across other samples.

## Data

- **Google Trends:** Weekly search interest for the search term `unemployment benefits`, using Google Web Search and all categories. The first download is in `raw/`; the second is in `raw_robustness_test/`. Settings and recorded download dates are in `config/google_trends_settings.json`.
- **Initial claims:** Weekly state-level initial unemployment insurance claims, not seasonally adjusted, from the U.S. Employment and Training Administration via FRED: [CAICLAIMS](https://fred.stlouisfed.org/series/CAICLAIMS), [MIICLAIMS](https://fred.stlouisfed.org/series/MIICLAIMS), and [TXICLAIMS](https://fred.stlouisfed.org/series/TXICLAIMS). Supplied source files are in `raw_claims/`.

Each Trends file contains 210 weekly observations, including an initial cross-year boundary week. Google Trends scales each query separately; index levels from different states, periods, or downloads should not be directly compared. Zero values are retained as reported. Michigan's pre-pandemic series contains 12 zeros in the main download and 17 in the repeated download; zero does not necessarily imply no searches.

All 1,260 Trends observations in each download matched claims observations. The pipeline checks dates, duplicates, missing data, and claims values, and flags unusual claims without deleting them. The assumed Sunday–Saturday Trends reference weeks and exact query boundaries should be checked against the original download settings.

## Sample and forecast design

The two historical blocks are analyzed separately; no lag crosses the excluded 2020–2021 interval. The first boundary week provides lag context and is not a target. Each state-period group has 155 model-ready training targets and 53 test targets.

| Historical block | Training target weeks | Test target weeks |
| --- | --- | --- |
| 2016–2019 | 2016-01-16 to 2018-12-29 | 2019-01-05 to 2020-01-04 |
| 2022–2025 | 2022-01-15 to 2024-12-28 | 2025-01-04 to 2026-01-03 |

The target is the natural logarithm of claims for Saturday-ending week `t`. Models are estimated separately for each state and period:

```text
AR:  log(claims_t) = alpha + phi * log(claims_(t-2)) + error
ARX: log(claims_t) = gamma + delta * log(claims_(t-2)) + beta * GT_(t-1) + error
```

The nominal forecast origin is Thursday of the target week, after the normally scheduled claims release. The model uses the previous complete week's Trends index and claims from two reference weeks earlier. It is not a forecast made exactly seven days before the target week ends. Forecasts use expanding-window OLS, allowing earlier test outcomes into later fits when they satisfy the assumed availability cutoff. The first fit uses 154 observations and the final fit uses 206.

This is a retrospective pseudo-out-of-sample exercise. Exact historical release calendars, data vintages, and Google Trends availability were not verified; claims revisions and full-window Trends normalization also prevent a strict real-time interpretation. The working forecast specification is recorded in `config/forecast_settings.json` and should be confirmed by the team.

## Main forecast results

RMSE is calculated from errors in log claims. Positive improvement means ARX has lower RMSE than AR; it is not an exact percentage error in claim counts.

| State | Test period | AR RMSE | ARX RMSE | RMSE improvement |
| --- | --- | ---: | ---: | ---: |
| CA | 2019 | 0.1239 | 0.1196 | +3.46% |
| CA | 2025 | 0.1043 | 0.1055 | −1.12% |
| MI | 2019 | 0.3131 | 0.3114 | +0.53% |
| MI | 2025 | 0.3673 | 0.3636 | +1.01% |
| TX | 2019 | 0.1678 | 0.1684 | −0.37% |
| TX | 2025 | 0.2094 | 0.2155 | −2.89% |

The Section 5 evaluation uses squared-error loss differences, Bartlett-kernel HAC standard errors with four lags, and one-sided normal-approximation p-values. It also considers HAC bandwidths of zero and eight and Holm-adjusts CW p-values across the six comparisons within each download. Results are approximate with 53 test weeks per group. Forecast diagnostics include bias, Ljung–Box Q(4), and Mincer–Zarnowitz calibration checks.

## Repository guide

```text
├── config/                      Data and forecast settings
├── raw/                         First Google Trends download
├── raw_robustness_test/         Repeated Google Trends download
├── raw_claims/                  Supplied FRED initial claims CSVs
├── processed/                   Aligned, merged, and model-ready data
├── results/                     Data audits, EDA tables, and figures
├── output/                      Forecasts, coefficients, and forecast plot
├── E_Section5/input/            Forecast input for the root evaluation notebook
├── E_Section5_Complete.zip      Section 5 report, code, outputs, and figures
├── claims_pipeline.py           Data preparation and EDA
├── claims_data_and_eda.ipynb    Data preparation and EDA notebook
├── section4_forecast.py         Expanding-window AR and ARX forecasts
├── Section5_Evaluation.ipynb    Forecast evaluation notebook
├── EDA_findings.md              Detailed EDA findings
└── README_claims.md             Claims data and preparation details
```

Key files include `processed/model_ready_main.csv`, `processed/model_ready_robustness.csv`, `output/forecasts_all.csv`, and `output/forecast_plots.png`. The Section 5 archive includes `results/accuracy.csv`, `results/comparison_tests.csv`, diagnostic tables, figures, and a report. The root `E_Section5/` directory currently contains the input CSV, not the complete extracted package.

Some files in `output/`, including `forecasts_2025.csv` and the national BIC/summary outputs, are from an earlier national-model specification. The current state-level evaluation uses `output/forecasts_all.csv`.

## Reproducing the analysis

The supplied raw files allow the data and forecasting pipeline to run without downloading claims data again. Set up the Python environment from `pyproject.toml`/`uv.lock` or `requirements.txt`, and ensure the notebook dependencies are available. From the repository root:

```bash
python3 claims_pipeline.py
python3 section4_forecast.py
```

The pipeline writes to `processed/` and `results/`; the forecast script writes to `output/`. Preserve existing outputs before rerunning if they are needed for comparison. To regenerate only Trends-related preparation outputs, use `python3 claims_pipeline.py --trends-only`.

Run the root `Section5_Evaluation.ipynb` from the repository root using `E_Section5/input/forecasts_all.csv`. It reads the input copy, so after regenerating `output/forecasts_all.csv`, verify that the evaluation input matches the newly generated forecasts before interpreting results. The Section 5 archive also contains a standalone evaluation package; if using it, extract it to a separate location and follow its README. Running the evaluation can overwrite generated results and figures.

## Limitations

- Google Trends is sampled and normalized; repeated downloads can differ, especially for low-volume searches.
- The 2020–2021 gap is deliberately omitted; findings do not describe that period.
- State claims are not seasonally adjusted, and the models do not explicitly account for all possible seasonality.
- Retrospective data, full-window scaling, and unverified publication timings limit real-time interpretation.
- Failure to reject equal accuracy does not prove that models are identical or that search data have no predictive value.

## References

- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics, 13*(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599
- Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics, 138*(1), 291–311. https://doi.org/10.1016/j.jeconom.2006.05.023
- Mincer, J., & Zarnowitz, V. (1969). The evaluation of economic forecasts. In *Economic Forecasts and Expectations*. National Bureau of Economic Research.
- [Google Trends](https://trends.google.com/) and [FRED](https://fred.stlouisfed.org/).
