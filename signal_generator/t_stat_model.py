"""Generate positions from the trained normal-CDF t-statistic strategy."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

if __package__:
    from .price_utils import filter_positions, prepare_prices
else:
    from price_utils import filter_positions, prepare_prices


PRODUCTS = ("2Y", "5Y", "10Y")


@dataclass(frozen=True)
class TStatConfig:
    # Number of daily returns used to calculate the t-statistic.
    lookback_days: int
    # Number of daily returns used to estimate annualized volatility.
    volatility_lookback_days: int
    # Annual volatility target as a decimal: 0.015 means 1.5%.
    target_annualized_volatility: float
    # Round desired positions to this many units, e.g. 0.5.
    position_rounding_increment: float
    # Scale the signal by the volatility target divided by realized volatility.
    volatility_scaling: bool = True
    # "daily": every trading date; "weekly": Mondays only, without holiday catch-up.
    rebalance_frequency: Literal["daily", "weekly"] = "weekly"
    # Maximum absolute position in units; None means no cap.
    position_cap: float | None = None
    # Signals whose absolute value is at or below this cutoff become zero.
    signal_cutoff: float = 0.0
    # Minimum target change: fraction of volatility scaling, or of rounded
    # desired position when scaling is disabled. Zero accepts any change.
    rebalance_threshold_fraction: float = 0.0

    def __post_init__(self) -> None:
        for name in ("lookback_days", "volatility_lookback_days"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 2:
                raise ValueError(f"{name} must be an integer of at least 2.")
        for name in ("target_annualized_volatility", "position_rounding_increment"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("signal_cutoff", "rebalance_threshold_fraction"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if self.position_cap is not None and (
            not np.isfinite(self.position_cap) or self.position_cap <= 0
        ):
            raise ValueError("position_cap must be finite and positive.")
        if not isinstance(self.volatility_scaling, bool):
            raise ValueError("volatility_scaling must be a boolean.")
        if self.rebalance_frequency not in ("daily", "weekly"):
            raise ValueError("rebalance_frequency must be daily or weekly.")


DEFAULT_CONFIGS = {
    "2Y": TStatConfig(
        lookback_days=64, volatility_lookback_days=64,
        target_annualized_volatility=0.015, position_rounding_increment=0.5,
        rebalance_frequency="weekly", position_cap=3.0,
    ),
    "5Y": TStatConfig(
        lookback_days=64, volatility_lookback_days=64,
        target_annualized_volatility=0.03, position_rounding_increment=0.5,
        rebalance_frequency="weekly",
    ),
    "10Y": TStatConfig(
        lookback_days=64, volatility_lookback_days=64,
        target_annualized_volatility=0.05, position_rounding_increment=0.5,
        rebalance_frequency="weekly",
    ),
}


def load_default_config(product: str) -> TStatConfig:
    """Return the saved scaled-weekly winner embedded for a product."""
    if product not in PRODUCTS:
        raise ValueError(f"product must be one of {PRODUCTS}.")
    return DEFAULT_CONFIGS[product]


def generate_position_signals(
    data: pd.DataFrame,
    product: str,
    config: TStatConfig | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.Series:
    """Return positions held on each date, using all supplied price history."""
    if product not in PRODUCTS:
        raise ValueError(f"product must be one of {PRODUCTS}.")
    prices = prepare_prices(data)
    config = config if config is not None else load_default_config(product)
    returns = prices.pct_change(fill_method=None)
    rolling_returns = returns.rolling(config.lookback_days, min_periods=config.lookback_days)
    return_volatility = rolling_returns.std(ddof=1)
    t_stat = np.sqrt(config.lookback_days) * rolling_returns.mean() / return_volatility
    cdf_values = norm.cdf(t_stat)
    signal = pd.Series(
        (8 / 3) * cdf_values - 4 / 3 if product == "2Y" else 4 * cdf_values - 2,
        index=returns.index,
    ).where(return_volatility.gt(0))
    signal = signal.where(signal.isna() | signal.abs().gt(config.signal_cutoff), 0.0)
    volatility = (
        returns.rolling(config.volatility_lookback_days, min_periods=config.volatility_lookback_days)
        .std(ddof=1) * np.sqrt(252)
    )
    if config.volatility_scaling:
        desired = (signal * config.target_annualized_volatility / volatility).where(volatility.gt(0))
        threshold = config.rebalance_threshold_fraction * config.target_annualized_volatility / volatility
    else:
        desired = signal
    desired = (desired / config.position_rounding_increment).round().mul(
        config.position_rounding_increment
    ).round(10)
    if not config.volatility_scaling:
        threshold = config.rebalance_threshold_fraction * desired.abs()

    rebalance = np.ones(len(prices), dtype=bool)
    if config.rebalance_frequency == "weekly":
        rebalance = prices.index.day_of_week == 0
    positions = np.zeros(len(prices), dtype=float)
    target = 0.0
    for i, (candidate, minimum_change, should_rebalance) in enumerate(
        zip(desired, threshold, rebalance)
    ):
        positions[i] = target
        if should_rebalance and np.isfinite(candidate) and np.isfinite(minimum_change):
            if abs(candidate - target) >= minimum_change:
                target = candidate
    position = pd.Series(positions, index=prices.index, name="position")
    if config.position_cap is not None:
        position = position.clip(-config.position_cap, config.position_cap)

    return filter_positions(position, start_date, end_date)
