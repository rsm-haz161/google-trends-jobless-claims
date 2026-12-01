
# Google Trends and Unemployment Claims

This project examines whether Google Trends search interest improves forecasts of weekly initial unemployment insurance claims compared with an autoregressive benchmark.

## Google Trends Data

The dataset contains weekly search interest for **California, Texas, and Michigan**. The search term is `unemployment benefits`, and the data cover two periods:

- **Pre-pandemic:** 2016–2019
- **Post-pandemic:** 2022–2025

## Data Files

- `raw/` contains the first download, intended for the main analysis.
- `raw_robustness_test/` contains the second download, which can be used for robustness checks.
- `config/google_trends_settings.json` records the data settings and proposed sample periods.

Each CSV contains 210 weekly observations, including a week at the beginning of the period that spans two calendar years.

## Data Notes

- Google Trends indices are scaled separately for each query. Index levels from different states or periods should not be compared directly.
- The Michigan pre-pandemic series contains 12 zeros in the first download and 17 in the second. The values are retained as reported by Google Trends.
- The two Michigan downloads differ substantially, particularly in the pre-pandemic period. Comparing model results across downloads is recommended.
- Forecast timing, the treatment of weeks spanning two years, and data availability should be confirmed before modeling.
