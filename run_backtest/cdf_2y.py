"""CDF backtest configuration used by the rank-sum reports."""

import pandas as pd

from analyse_code import analyze_best_four_futures_strategies as reference

INSTRUMENT = "2Y future"
ROUNDING = 0.5
POSITION_CAP = 3.0
TARGET = 0.015
FREQUENCIES: tuple[reference.cdf.RebalanceFrequency, ...] = ("daily", "weekly")


def backtest_cdf(
    prices: pd.Series,
    lookback: int,
    frequency: reference.cdf.RebalanceFrequency,
    scaled: bool,
    start: pd.Timestamp,
    end: pd.Timestamp,
    instrument: str = INSTRUMENT,
    target: float = TARGET,
    position_cap: float | None = POSITION_CAP,
) -> pd.DataFrame:
    return reference.cdf.run_backtest(
        prices.loc[reference.START:end],
        lookback_days=lookback,
        rebalance_frequency=frequency,
        position_change_threshold_fraction=0.0,
        signal_cutoff=0.0,
        signal_mode="rounded",
        volatility_lookback_days=reference.CDF_VOLATILITY_LOOKBACK,
        output_start_date=start,
        position_rounding_increment=ROUNDING,
        use_volatility_scaling=scaled,
        target_annualized_volatility=target,
        trading_cost_ratio=reference.cdf.TRADING_COST_RATIOS[instrument],
        position_cap=position_cap,
    )
