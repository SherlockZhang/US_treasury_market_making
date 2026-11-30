"""Search capped 2Y CDF configurations."""

import numpy as np
import pandas as pd

from analyse_code import analyze_best_four_futures_strategies as reference
from run_backtest.cdf_2y import (
    FREQUENCIES,
    INSTRUMENT,
    POSITION_CAP,
    ROUNDING,
    TARGET,
    backtest_cdf,
)


def search(prices: pd.Series) -> pd.DataFrame:
    rows = []
    for scaled in (True, False):
        for frequency in FREQUENCIES:
            for lookback in reference.CDF_LOOKBACKS:
                frame = backtest_cdf(
                    prices, lookback, frequency, scaled, reference.START, reference.TRAIN_END
                )
                stats = reference.statistics(frame)
                if not np.isfinite(stats["sharpe_ratio"]):
                    raise ValueError(
                        f"Undefined Sharpe for scaled={scaled}, {frequency}, T={lookback}."
                    )
                rows.append({
                    "instrument": INSTRUMENT,
                    "volatility_scaling": scaled,
                    "rebalance_frequency": frequency,
                    "signal_lookback_days": lookback,
                    "volatility_lookback_days": reference.CDF_VOLATILITY_LOOKBACK,
                    "target_annualized_volatility_pct": TARGET * 100 if scaled else np.nan,
                    "position_rounding_increment": ROUNDING,
                    "position_cap": POSITION_CAP,
                    "signal_cutoff": 0.0,
                    "rebalance_threshold_fraction": 0.0,
                    "trading_cost_ratio": reference.cdf.TRADING_COST_RATIOS[INSTRUMENT],
                    "days_position_capped": int(frame["uncapped_position"].abs().gt(POSITION_CAP).sum()),
                    "position_turnover": float(frame["position_change"].sum()),
                    "trading_cost_accumulated": float(frame["trading_cost"].sum()),
                    **stats,
                })
    grid = pd.DataFrame(rows).sort_values(
        ["volatility_scaling", "rebalance_frequency", "sharpe_ratio"],
        ascending=[False, True, False], kind="stable",
    ).reset_index(drop=True)
    grid.insert(0, "sharpe_rank", grid.groupby(
        ["volatility_scaling", "rebalance_frequency"], sort=False
    ).cumcount() + 1)
    return grid
