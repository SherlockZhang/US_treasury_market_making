# Treasury futures model workflow

## Overview

This repository provides CDF, EWMA, and KAMA model training and Treasury futures
backtesting. Run all commands from the repository root.

The package layout is:

- `model_code`: CDF, EWMA, and KAMA indicator and signal calculations.
- `training_model`: parameter grids, ranking, winner selection, and saved workbooks.
- `run_backtest`: strategy backtests, positions, trading costs, and reports.
- `analyse_code`: shared dates, parameters, statistics, and report helpers.
- `research`: older parameter searches and analysis reports. These scripts are not
  used by the main training or backtesting workflow.

## Train the models

### Search and save the winners

1. Start in the repository root.
2. Search CDF, EWMA, and KAMA parameters for all products:

```powershell
python -m training_model.search_best_parameters --products all --models all
```

3. Optionally limit the search:

```powershell
python -m training_model.search_best_parameters --products 2Y --models CDF
python -m training_model.search_best_parameters --products 5Y 10Y --models CDF KAMA
```

Use `--selection sharpe` to select by training Sharpe ratio instead of rank sum.
The default rank-sum selection combines Sharpe, maximum-drawdown, and Calmar ranks.

The winners are written to:

```text
training_model/best_parameters/<product>/cdf_best_parameters.xlsx
training_model/best_parameters/<product>/ewma_best_parameters.xlsx
training_model/best_parameters/<product>/kama_best_parameters.xlsx
```

Use `--output-dir <path>` to write the workbooks elsewhere.

### Run individual searches

The existing package-level searches can also be run separately:

```powershell
python -m training_model.search_ewma_kama_rank_sum
python -m training_model.search_2y_cdf_rank_sum
python -m training_model.search_5y_10y_cdf_rank_sum
python -m training_model.search_cdf_custom_vol_daily_weekly
```

Training uses the 2016-2025 window. The shared training period is defined in
`analyse_code/analyze_best_four_futures_strategies.py`.

## Run backtests

### Six-model backtests

1. Train the winners, or verify that the workbooks already exist under
   `training_model/best_parameters/<product>/`.
2. Run one product:

```powershell
python run_six_models.py 2Y
python run_six_models.py 5Y
python run_six_models.py 10Y
```

3. Optional: use fixed EWMA and KAMA components instead of searched winners:

```powershell
python run_six_models.py 2Y --trend-source custom
```

The launcher reads CDF, EWMA, and KAMA winners and writes summaries and daily
results to `results/six_model_backtests/<product>/`. Custom EWMA/KAMA runs write
to `<product>_custom/` by default.

Use these options when needed:

```powershell
python run_six_models.py 2Y --parameters-dir <path>
python run_six_models.py 2Y --output-dir <path>
python run_six_models.py 2Y --trend-source custom --custom-position-size 2
```

The configured out-of-sample interval is 2026-01-01 through 2026-12-31. The
actual final date is the latest available price within that interval; later
prices are excluded.

### Individual backtests

The strategy entry points can also be run directly:

```powershell
python -m run_backtest.backtest_normal_cdf_signal --instrument "2Y future"
python -m run_backtest.backtest_2y_10y_spread_strategy
python -m run_backtest.backtest_5y_trend_strategy
python -m run_backtest.backtest_ewma_extreme_strategy
python -m run_backtest.backtest_kama_extreme_strategy
```

`run_six_models.py` uses `run_backtest.six_model_report` to build the combined
six-model report.

## Research scripts

Run research scripts explicitly with package names:

```powershell
python -m research.analyze_2y_all_rank_sum_six_models
python -m research.analyze_5y_10y_all_rank_sum_six_models
python -m research.cta_replication_backtest --synthetic
```

Research scripts use the repository's original input and output locations and
are separate from the main training and backtesting workflow.

## Module conventions

Training and backtesting modules are run and imported by package name, for example
`training_model.search_best_parameters` and `run_backtest.six_model_report`.
Input files and output directories remain at their original repository locations.
