# Treasury futures model workflow

The CDF, EWMA, and KAMA workflow is organized into three packages:

- `model_code`: CDF and trend indicator and signal calculations.
- `run_backtest`: strategy backtests, positions, trading costs, and reporting.
- `training_model`: parameter grids, ranking, and winner selection.
- `analyse_code`: analysis code imported by those training and backtest packages.
- `not_used`: other analysis scripts not imported by those packages, including
  standalone reports and analyses still used by other scripts and tests.

The current packages use `analyse_code.analyze_best_four_futures_strategies`
for shared dates, parameters, statistics, and report helpers. The `not_used`
classification only describes this dependency graph; it does not mean the
scripts are obsolete or safe to delete. Existing analysis imports and commands
continue to work through compatibility entry points. To run a relocated
standalone analysis directly, use its package name, for example
`python -m not_used.analyze_2y_all_rank_sum_six_models`.

Run package entry points from the repository root, for example:

```powershell
python -m training_model.search_ewma_kama_rank_sum
python -m training_model.search_2y_cdf_rank_sum
python -m training_model.search_5y_10y_cdf_rank_sum
python -m run_backtest.backtest_normal_cdf_signal --instrument "2Y future"
```

To run the four selected CDF models and saved EWMA/KAMA winners for one future:

```powershell
python run_six_models.py 2Y
python run_six_models.py 5Y
python run_six_models.py 10Y
```

The script validates the saved CDF winners against the current 2016-2025 search,
and validates the EWMA/KAMA winners and their training metrics against the
current data. It writes results to `results/six_model_backtests/<product>` by
default; `--output-dir` selects another directory. It does not retrain the
EWMA/KAMA parameter grids.

The configured out-of-sample interval is 2026-01-01 through 2026-12-31. The
actual last backtest date is the last available price within that interval;
prices after 2026-12-31 are excluded.

The original root-level commands and imports remain supported. Input files and
output directories remain at their original repository locations. The rank-sum
search selects parameters on the 2016-2025 training window; the separate
six-model reports consume the saved winners for the 2026 backtest.

The backtests also use `backtest_2y_10y_spread_strategy` and
`backtest_5y_trend_strategy`.
