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

## Update futures prices

With the Bloomberg Terminal running and its Python SDK installed (see
`signal_generator/README.md`), fetch 2Y, 5Y, and 10Y daily prices:

```powershell
python update_future_prices.py --start-date 2020-01-01 --end-date 2026-12-23
```

The inclusive date range **replaces all existing price observations** in
`future_price.csv`; data outside the range is not retained. The CSV column
layout is preserved, and it is replaced only after all three downloads succeed.
Use `--file <path>` to update a different existing CSV with the same layout.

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

## Generate t-stat position signals

The portable `signal_generator` folder embeds the saved **scaled, weekly** CDF
winner settings for each product. These are fixed snapshots and do not update
automatically after training.

```powershell
python -m signal_generator.run_t_stat_model --product 5Y --data-start-date 2020-01-01 --data-end-date 2026-12-31 --start-date 2026-01-01
python -m signal_generator.run_t_stat_model --product 2Y --source csv --input future_price.csv --output results/2y_positions.csv
python -m signal_generator.run_t_stat_model --help
```

Bloomberg is the default source and requires an authorized Terminal and the
Bloomberg Python SDK. Supply inclusive history dates for warm-up. Alternatively,
select CSV explicitly; `--input` alone also selects CSV. There is no automatic
fallback on Bloomberg errors. See `signal_generator/README.md` for setup.

CSV input can be the repository's multi-product CSV, with each `<product> future`
column immediately preceded by its date column, or a CSV with `date` and `price`
columns. The output contains `date,position` and defaults to
`results/t_stat_signals/<product>.csv`. Overrides include lookback, volatility
target, scaling, rebalance frequency, rounding, and position cap.

Provide sufficient prices before the requested start date for the lookback and
volatility calculations. The model calculates over the full input history before
filtering output dates; positions remain zero until a valid signal and rebalance.
Weekly rebalancing is on Mondays, and the position shown for a date comes from
the preceding trading session's target.

The Python API accepts a `date`/`price` DataFrame and returns a position Series:

```python
from signal_generator.t_stat_model import generate_position_signals

positions = generate_position_signals(prices, "2Y", start_date="2026-01-01")
```

Use `load_default_config` and `dataclasses.replace` to customize `TStatConfig`
when calling the API. See `signal_generator/README.md` for standalone setup.

## Generate EWMA position signals

The portable generator also embeds the saved rank-sum EWMA winners: span N and
extreme lookback M are (126, 5) for 2Y, (252, 5) for 5Y, and (20, 20) for 10Y.
Position size is 1. These are fixed snapshots, not automatically updated by training.

```powershell
python -m signal_generator.run_EWMA_model --product 5Y --data-start-date 2020-01-01 --data-end-date 2026-12-31 --start-date 2026-01-01
python -m signal_generator.run_EWMA_model --product 2Y --input future_price.csv --ewma-span 126 --extreme-lookback-days 5
python -m signal_generator.run_EWMA_model --help
```

The Bloomberg/CSV source options and input formats match the t-stat runner.
Output defaults to `results/ewma_signals/<product>.csv`. All supplied history
is used before output-date filtering. Signals take effect on the next input
date; opposite signals exit an existing position before a later entry.
See `signal_generator/README.md` for configuration and Python API examples.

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
