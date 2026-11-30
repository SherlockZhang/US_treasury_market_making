"""Trend indicators and rolling-extreme entry signals."""

import numpy as np
import pandas as pd


def calculate_ewma(prices: pd.Series, span: int) -> pd.Series:
    alpha = 2 / (1 + span)
    return prices.ewm(alpha=alpha, adjust=False).mean().rename("ewma")


def calculate_extreme_signals(
    indicator: pd.Series, lookback_days: int
) -> pd.DataFrame:
    minimum = indicator.rolling(
        window=lookback_days, min_periods=lookback_days
    ).min().rename(f"{indicator.name}_rolling_minimum")
    maximum = indicator.rolling(
        window=lookback_days, min_periods=lookback_days
    ).max().rename(f"{indicator.name}_rolling_maximum")
    at_minimum = indicator.eq(minimum)
    at_maximum = indicator.eq(maximum)
    short_signal = (at_minimum & ~at_maximum).rename("short_entry_signal")
    long_signal = (at_maximum & ~at_minimum).rename("long_entry_signal")
    entry_signal = pd.Series(0, index=indicator.index, dtype=np.int8, name="entry_signal")
    entry_signal.loc[long_signal] = 1
    entry_signal.loc[short_signal] = -1
    return pd.concat([minimum, maximum, long_signal, short_signal, entry_signal], axis=1)
