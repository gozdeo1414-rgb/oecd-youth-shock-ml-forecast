# Forecasting Youth Labor Vulnerability: A 38-Country OECD Machine Learning Risk Model

## Executive Summary & Key Findings

Using **25 years of macroeconomic and labor-market panel data (2000–2025)** across all **38 OECD member economies** from the World Bank / ILOSTAT API, this predictive data journalism project trains an L2-regularized **Ridge Regression** model to forecast youth unemployment trajectories (`ages 15–24`) and isolate macroeconomic shock vulnerability:

- **Strong Out-of-Sample Predictive Accuracy:** Trained strictly on 2000–2021 observations and evaluated on unseen **2022–2024 test years**, the model achieves an out-of-sample **R² = 0.8589** with a Mean Absolute Error (**MAE**) of **1.67 percentage points** (**RMSE = 2.41 pp**).
- **Southern Europe & Sweden Lead Absolute Risk Levels:** **Spain (25.28%)**, **Sweden (23.65%)**, **Luxembourg (21.98%)**, **Greece (21.22%)**, and **Portugal (21.10%)** top the 2026 projected youth unemployment rankings, though all four Southern European economies exhibit gradual downward stabilization from post-pandemic highs.
- **Turkiye's Inflation-Driven Deterioration Outlier (+4.61 pp):** While low-inflation European peers show modest improvement, **Turkiye** records the steepest projected upward deterioration across the entire 38-country OECD bloc—jumping **+4.61 percentage points** (from **16.29%** baseline to **20.90%** projected)—driven by extreme consumer inflation pass-through (**58.51% CPI**).

## Visual Evidence

### 1. Top 10 OECD Economies by Projected Youth Unemployment Risk (2026)

![OECD 2026 ML Risk Ranking](visuals/01_oecd_2026_ml_risk_ranking.svg)

### 2. Macroeconomic Shock Trajectories: Deteriorating vs. Improving OECD Economies

![Inflation Shock Trajectory](visuals/02_inflation_shock_trajectory.svg)

## Methodology & Machine Learning Architecture

1. **Multi-Indicator Panel Ingestion:** Automated ingestion of 988 country-year records covering youth unemployment (`SL.UEM.1524.ZS`), CPI inflation (`FP.CPI.TOTL.ZG`), real GDP growth (`NY.GDP.MKTP.KD.ZG`), and gross tertiary enrollment (`SE.TER.ENRR`).
2. **Temporal Validation Split:** Strict chronological train/test partitioning prevents data leakage across macroeconomic cycles.
3. **Zero-Dependency Linear Algebra Engine:** Ridge regression (\(\hat{\beta} = (X^T X + \lambda I)^{-1} X^T y\), with unpenalized intercept) is implemented natively via Gauss-Jordan matrix inversion for complete transparency and portability.

## Repository Structure

```text
├── data/
│   ├── raw/          # World Bank 38-country OECD panel (2000–2025)
│   └── processed/    # 2026 ML risk forecasts & out-of-sample test metrics
├── scripts/
│   ├── 01_fetch_oecd_macro_data.py   # World Bank API multi-indicator pipeline
│   ├── 02_train_ml_risk_model.py     # Native Ridge Regression & temporal validation
│   └── 03_generate_ml_charts.py      # Publication-ready SVG forecast charts
└── visuals/          # Publication-ready vector graphics (SVG)
```

## Methodological Limitations & Caveats

* **Narrow Unemployment vs. Broader NEET Inactivity:** The target metric (`SL.UEM.1524.ZS`) captures active jobseekers rather than discouraged youth outside both education and employment (NEET), which substantially understates structural youth exclusion in economies like Turkiye.
* **Linear Pass-Through Assumption:** Ridge regression assumes linear marginal effects across inflation regimes; extreme hyperinflationary episodes may exhibit non-linear labor-market adjustments.
* **Reporting Lags:** World Bank annual labor series reflect official national statistical releases through 2024, making 2026 projections conditional on baseline macroeconomic persistence.
 