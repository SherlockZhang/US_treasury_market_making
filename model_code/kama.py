"""Kaufman adaptive moving average."""

import numpy as np
import pandas as pd

DEFAULT_FAST_N = 2
DEFAULT_SLOW_N = 30
DEFAULT_ER_LOOKBACK_DAYS = 30


def calculate_kama(
    prices: pd.Series,
    fast_n: int = DEFAULT_FAST_N,
    slow_n: int = DEFAULT_SLOW_N,
    er_lookback_days: int = DEFAULT_ER_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Calculate Kaufman adaptive moving average and its efficiency ratio."""
    if fast_n <= 0 or slow_n <= 0:
        raise ValueError("KAMA fast and slow periods must be positive integers.")
    if fast_n > slow_n:
        raise ValueError("KAMA fast period must not exceed its slow period.")
    if er_lookback_days <= 0:
        raise ValueError("ER lookback must be a positive integer.")
    if prices.empty:
        raise ValueError("No prices are available for the KAMA calculation.")
    if (
        prices.isna().any()
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):
        raise ValueError("KAMA prices must be finite, non-missing, and positive.")
    if prices.index.has_duplicates:
        raise ValueError("KAMA price data contains duplicate dates.")

    prices = prices.sort_index().rename("price")
    change = prices.diff(er_lookback_days).abs()
    volatility = prices.diff().abs().rolling(
        window=er_lookback_days,
        min_periods=er_lookback_days,
    ).sum()
    efficiency_ratio = (
        change.div(volatility.where(volatility.ne(0)))
        .fillna(0.0)
        .clip(lower=0.0, upper=1.0)
        .rename("efficiency_ratio")
    )
    fast_smoothing_constant = 2 / (fast_n + 1)
    slow_smoothing_constant = 2 / (slow_n + 1)
    smoothing_constant = (
        efficiency_ratio * (fast_smoothing_constant - slow_smoothing_constant)
        + slow_smoothing_constant
    ).pow(2).rename("kama_smoothing_constant")

    kama_values = np.empty(len(prices), dtype=float)
    kama_values[0] = prices.iloc[0]
    for index in range(1, len(prices)):
        kama_values[index] = kama_values[index - 1] + smoothing_constant.iloc[
            index
        ] * (prices.iloc[index] - kama_values[index - 1])
    kama = pd.Series(kama_values, index=prices.index, name="kama")
    return pd.concat([kama, efficiency_ratio, smoothing_constant], axis=1)
