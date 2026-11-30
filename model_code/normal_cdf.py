"""Normal-CDF momentum signal."""

import numpy as np
import pandas as pd
from scipy.stats import norm

NORMAL_CDF_SIGNAL_CUTOFF = 0.1


def calculate_normal_cdf_signal(
    daily_returns: pd.Series,
    lookback_days: int,
    signal_cutoff: float = NORMAL_CDF_SIGNAL_CUTOFF,
    *,
    instrument: object = None,
) -> pd.DataFrame:
    """Calculate rolling t-statistics and instrument-specific CDF signals."""
    if lookback_days <= 0:
        raise ValueError("Lookback days must be a positive integer.")
    if not np.isfinite(signal_cutoff) or signal_cutoff < 0:
        raise ValueError("Signal cutoff must be finite and non-negative.")

    rolling_returns = daily_returns.rolling(
        window=lookback_days, min_periods=lookback_days
    )
    average_return = rolling_returns.mean()
    return_volatility = rolling_returns.std(ddof=1)
    t_stat = pd.Series(
        np.sqrt(lookback_days) * average_return / return_volatility,
        index=daily_returns.index,
    )
    cdf_values = norm.cdf(t_stat)
    if instrument == "2Y future":
        unfiltered_values = (8 / 3) * cdf_values - 4 / 3
    elif instrument == "GC":
        unfiltered_values = 4 * cdf_values - 2
    else:
        unfiltered_values = 4 * cdf_values - 2
    unfiltered_signal = pd.Series(unfiltered_values, index=daily_returns.index)
    unfiltered_signal = unfiltered_signal.where(return_volatility.gt(0))
    signal = unfiltered_signal.where(
        unfiltered_signal.isna()
        | (unfiltered_signal.abs() > signal_cutoff),
        0.0,
    )

    return pd.DataFrame(
        {
            "average_return": average_return,
            "lookback_volatility": return_volatility,
            "t_stat": t_stat,
            "unfiltered_signal": unfiltered_signal,
            "signal": signal,
        },
        index=daily_returns.index,
    )
