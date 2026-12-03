# Initial Claims & Google Trends — EDA Findings

## Sample and quality

The supplied FRED files contain 523 consecutive Saturday-ending weeks for each of CA, TX and MI. There are no duplicate dates, missing observations, nonpositive values or noninteger claims. All 1,260 state-period-week observations in each Trends download match the claims series. The formal sample excludes the initial boundary week in each group, leaving 1,254 rows. The proposed training/test split is 936/318. Claims are not seasonally adjusted. The 2020–2021 interval is excluded by design.

## Main-download results (209 formal weeks per row)

| State | Period | Mean claims | SD claims | AC(1) log claims | ADF p log claims | ADF p GT | Corr(log claims, GT) |
|---|---|---:|---:|---:|---:|---:|---:|
| CA | pre | 42,421 | 6,271 | 0.515 | 0.005984 | 5.606e-08 | 0.447 |
| CA | post | 43,616 | 5,168 | 0.512 | 0.0002649 | 0.1147 | 0.345 |
| TX | pre | 14,894 | 5,009 | 0.503 | 1.686e-08 | 7.786e-06 | 0.600 |
| TX | post | 15,912 | 3,279 | 0.404 | 0.00849 | 0.009761 | 0.427 |
| MI | pre | 8,206 | 3,824 | 0.757 | 0.003287 | 2.561e-08 | 0.195 |
| MI | post | 7,978 | 3,498 | 0.644 | 0.0005291 | 0.02071 | 0.283 |

The ADF test (constant, AIC-selected lag) rejects the unit-root null at 5% for both raw claims and log claims in all six groups. The search index does not reject the null for CA post-pandemic in either download. MI post-pandemic GT rejects at 5% in the main download (p = 0.0207) but not in the robustness download (p = 0.0685). This is sensitivity evidence, not a definitive stationarity conclusion.

All contemporaneous log-claims/GT correlations are positive. TX pre-pandemic has the strongest main-download correlation (approximately 0.600), MI pre-pandemic the weakest (approximately 0.195). These associations do not demonstrate out-of-sample predictive value. The second Trends download should be used as an alternative measurement, not appended as extra observations.

The within-group 1.5-IQR diagnostic flags 50 formal claims observations in the main dataset. No flagged observations have been removed. The same claims values occur in both downloads. Potential seasonality and actual economic events merit examination; no event causes are inferred from the flags alone.

## Modeling handoff

The adopted nominal forecast origin is Thursday of target week t after the scheduled claims release. Use `processed/model_ready_main.csv` and `processed/model_ready_robustness.csv` with `target_log_claims` as the target, `log_claims_lag2` as benchmark predictor, plus `GT_lag1` as the augmented predictor. Each contains 1,248 observations (930 train, 318 test). The initial boundary week is context only; the first training target in each group is omitted for insufficient within-group lag-2 history. All test dates remain intact. EDA retains all 209 formal reference weeks per group. Exact historical releases, Trends availability, revisions and full-window scaling remain limitations. See `README_claims.md` and `config/forecast_settings.json`. Use pseudo-out-of-sample terminology and tune on training data only. No models are fitted here.
