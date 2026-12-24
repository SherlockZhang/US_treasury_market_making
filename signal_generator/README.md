# T-stat and EWMA position signal generators

This folder can run independently. It requires Python 3.10 or later. Prices can
come from Bloomberg Desktop API or an input CSV; price data is not included.

## Setup and run

From this folder, install the common dependencies:

```powershell
python -m pip install -r requirements.txt
```

### Bloomberg

Install Bloomberg's Python SDK using the
[Bloomberg API Library](https://professional.bloomberg.com/support/api-library/)
instructions. The Bloomberg Terminal must be running and logged in, with
Desktop API access and the necessary market-data entitlements.

```powershell
python -m pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi
python run_t_stat_model.py --product 5Y --data-start-date 2020-01-01 --data-end-date 2026-12-31 --start-date 2026-01-01 --output positions.csv
```

Without `--input`, Bloomberg is the default source. The historical data request
uses daily `PX_LAST` (Bloomberg Excel `PX LAST`) for:

| Product | Bloomberg ticker |
| --- | --- |
| 2Y | `TU1 COMB Comdty` |
| 5Y | `FV1 COMB Comdty` |
| 10Y | `TY1 COMB Comdty` |

`--data-start-date` and `--data-end-date` are required inclusive download
dates. `--start-date` and `--end-date` independently filter the output. Include
enough earlier history in the download for model warm-up and position state.

### CSV backup

Select CSV explicitly with `--source csv --input` (or use `--input` alone).
The runner prints the selected source before loading prices. It does not
silently fall back if Bloomberg fails.

```powershell
python run_t_stat_model.py --product 2Y --source csv --input prices.csv --output positions.csv
python run_t_stat_model.py --help
```

Choose `2Y`, `5Y`, or `10Y`. A CSV can have `date,price` columns, or a
`2Y future`, `5Y future`, or `10Y future` price column immediately preceded by
its date column. The output contains `date,position`. Without `--output`, it is
written under `results/t_stat_signals/` relative to the working directory.

The embedded defaults are the saved scaled-weekly CDF winners: 64-day signal
and volatility lookbacks, 0.5 position rounding, and annual volatility targets
of 1.5% for 2Y, 3% for 5Y, and 5% for 10Y. The 2Y position cap is 3; 5Y and
10Y have no cap. Defaults are fixed snapshots, not automatically updated by
training. Use the command-line options to override them.

### Choose the rebalancing frequency

From this folder, use `--rebalance-frequency` to choose daily or weekly:

```powershell
python run_t_stat_model.py --product 2Y --source csv --input prices.csv --rebalance-frequency daily
python run_t_stat_model.py --product 2Y --source csv --input prices.csv --rebalance-frequency weekly
```

Weekly is the default and rebalances only on Mondays; if Monday is missing,
there is no catch-up rebalance that week. Daily rebalances on every input
trading date. In either case, the new target takes effect on the next input
trading date. Changing the frequency alone retains the other scaled-weekly
winner settings; it does not load a separately trained daily winner.

Provide enough historical prices before `--start-date` to warm up the model.
Positions are calculated over all input history before filtering the output
dates. Weekly rebalancing happens on Mondays, and each date's position uses
the preceding trading session's target.

## EWMA model

The embedded rank-sum winners are fixed snapshots and do not update after training:

| Product | EWMA span N | Rolling extreme lookback M | Position size |
| --- | ---: | ---: | ---: |
| 2Y | 126 | 5 | 1 |
| 5Y | 252 | 5 | 1 |
| 10Y | 20 | 20 | 1 |

Use the same Bloomberg and CSV options described above:

```powershell
python run_EWMA_model.py --product 5Y --data-start-date 2020-01-01 --data-end-date 2026-12-31 --start-date 2026-01-01
python run_EWMA_model.py --product 2Y --source csv --input prices.csv --ewma-span 126 --extreme-lookback-days 5 --position-size 1
python run_EWMA_model.py --help
```

By default output is written to `results/ewma_signals/<product>.csv`. N is the
EWMA span (alpha = 2/(N+1)); M counts input observations in the rolling extreme.
The model uses all supplied history before filtering the requested output dates.
Provide sufficient prior history for both the EWMA and the held position. An
extreme signal takes effect on the next input date. An opposite signal closes an
existing position before a later signal can open a position in the other direction.

## Daily trend workbook

The daily runner uses the default 2Y T-stat, 5Y EWMA, and 10Y EWMA models.
From this folder, run with Bloomberg (include enough history for model warm-up
and position state):

```powershell
python run_daily_trend_signals.py
```

Bloomberg history starts on 2020-01-01 by default; override it with
`--data-start-date YYYY-MM-DD`.

Alternatively, supply one CSV containing all three product price columns:

```powershell
python run_daily_trend_signals.py --input prices.csv
```

Each model first writes its position CSV under `results/t_stat_signals/` or
`results/ewma_signals/`. The runner then fills the Signal and Current Value
columns of `results/trend_signal_daily.xlsx` and overwrites that workbook by
default. The path is relative to the script's folder, regardless of the current
working directory.
Use `--output filled.xlsx` to save a separate copy instead. Signal is Long,
Short, or Neutral according to the position's sign. For each product it uses
the latest available position on or before yesterday and prints the observation date, which can be older
over weekends, holidays, or if price data is stale. No workbook is saved if a
model fails or has no eligible position. Use `--run-date YYYY-MM-DD` to
reproduce an earlier run, and `--template`, `--output`, or `--results-dir` to
change the paths.

## Python API

```python
from t_stat_model import generate_position_signals

positions = generate_position_signals(prices, "2Y", start_date="2026-01-01")
```

`prices` must be a pandas DataFrame with `date` and `price` columns. To change
settings, use `load_default_config` and `dataclasses.replace`, then pass the
result as `config`:

```python
from dataclasses import replace
from t_stat_model import generate_position_signals, load_default_config

config = replace(load_default_config("2Y"), rebalance_frequency="daily")
positions = generate_position_signals(prices, "2Y", config=config)
```

The EWMA API uses the same DataFrame and position Series format:

```python
from dataclasses import replace
from EWMA_model import generate_position_signals, load_default_config

config = replace(load_default_config("5Y"), ewma_span=100)
positions = generate_position_signals(prices, "5Y", config=config, start_date="2026-01-01")
```
