# Treasury futures model workflow

The CDF, EWMA, and KAMA workflow is organized into these packages:

- `model_code`: CDF and trend indicator and signal calculations.
- `run_backtest`: strategy backtests, positions, trading costs, and reporting.
- `training_model`: parameter grids, ranking, and winner selection.
- `research`: older parameter-search grids and the analysis reports (rounding,
  scaled-CDF, win-ratio, market-factor and DBMF studies). None are used by training
  or backtesting; run them with `python -m research.<name>`.
- `analyse_code`: analysis code imported by those training and backtest packages.

The training and backtest workflows use `analyse_code.analyze_best_four_futures_strategies`
for shared dates, parameters, statistics and report helpers. The scripts in `research`
are not part of either workflow.

Run package entry points from the repository root, for example:

```powershell
python -m training_model.search_ewma_kama_rank_sum
python -m training_model.search_2y_cdf_rank_sum
python -m training_model.search_5y_10y_cdf_rank_sum
python -m run_backtest.backtest_normal_cdf_signal --instrument "2Y future"
```

To search the best parameters (written to `training_model/best_parameters/<product>/` as Excel):

```powershell
python -m training_model.search_best_parameters --products 2Y 5Y 10Y --models CDF EWMA KAMA
```

To backtest the four CDF winners and the EWMA/KAMA winners from those files for one future:

```powershell
python run_six_models.py 2Y
python run_six_models.py 5Y
python run_six_models.py 10Y

Add `--trend-source custom` to use the fixed EWMA and KAMA components in `averaged_trend_signals.py` instead of the searched winners (default `searched`). Custom runs write to `results/six_model_backtests/<product>_custom` by default.
```

The script reads `cdf_`, `ewma_` and `kama_best_parameters.xlsx` from
`training_model/best_parameters/<product>/` (`--parameters-dir` selects another root), checks
that the training statistics still match, and writes results to
`results/six_model_backtests/<product>` by default; `--output-dir` selects another
directory. It does not retrain any parameter grid.

The configured out-of-sample interval is 2026-01-01 through 2026-12-31. The
actual last backtest date is the last available price within that interval;
prices after 2026-12-31 are excluded.

Training and backtest modules are run and imported by package name
(`training_model.<name>`, `run_backtest.<name>`); their old root-level stubs were removed. Input files and
output directories remain at their original repository locations. The rank-sum
search selects parameters on the 2016-2025 training window; the separate
six-model reports consume the saved winners for the 2026 backtest.

The backtests also use `run_backtest.backtest_2y_10y_spread_strategy` and
`run_backtest.backtest_5y_trend_strategy`. `run_six_models.py` builds its report with `run_backtest.six_model_report`.
