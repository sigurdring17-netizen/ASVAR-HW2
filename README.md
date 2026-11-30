# ASVAR Homework 2: Impulse responses and FEVD

Sigurd D. Ring (xvt766). Advanced Macroeconomics: Structural VAR Analysis, University of Copenhagen, Fall 2026.

Replicates and extends the structural VAR for Sweden in Bjørnland (2009),
*Monetary policy and exchange rate overshooting: Dornbusch was right after all*.

## Files

| File | Content |
|---|---|
| `Code2.ipynb` | Full analysis, Questions 1–8. Run top to bottom. |
| `hw2_functions.py` | **New functions written for HW2**: companion matrix, Cholesky identifications (S45 = 0, S54 = 0), solver for combined short/long-run restrictions, `vectovar_own` (VEC → companion matrix), cumulated responses for the exchange-rate level, residual-based recursive-design bootstrap, delta-method and Efron bands. |

Course functions (`IRF`, `FEVD`, `FEVD_irf`, `VARlsExog`, `jcitestexog`, `LSKnownBeta`, `vectovar`) are imported from the course master file `s_master.py`. Following the assignment rules, they are not included here.

## How to run

1. `result.csv` is included: Bjørnland's Swedish data (`VARSWE.xls`) transformed as in HW1: `rtwi`, log GDP, 100×Δ₄ log CPI, 100×Δ log real exchange rate, `r`; 1983Q1–2004Q4.
2. Set `COURSE_DIR` in the first cell to the folder with `s_master.py`, `JCV.npy`, `PSSCV.npy` and `siglevels.xlsx`.
3. `pip install numpy scipy pandas matplotlib statsmodels tabulate openpyxl`
4. Run `Code2.ipynb`. Figures go to `figures/`, tables to `results/` (both included from our run).

## Specification

VAR(3) with constant, linear trend and dummies for 1992Q3, 1993Q1 and 1995Q4 (HW1).
Variables in Bjørnland's ordering: foreign rate, log GDP (×100), inflation, domestic interest rate,
100 × Δ log real exchange rate. The bootstrap uses 500 valid replications (seed 2026), and all bands are 68 %.
