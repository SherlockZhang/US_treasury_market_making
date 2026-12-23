"""Generate positions from the trained EWMA rolling-extreme strategy."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

if __package__:
    from .price_utils import filter_positions, prepare_prices
else:
    from price_utils import filter_positions, prepare_prices


PRODUCTS = ("2Y", "5Y", "10Y")


@dataclass(frozen=True)
class EWMAConfig:
    # EWMA span N; smoothing factor is 2 / (N + 1).
    ewma_span: int
    # Number of observations M used to find rolling EWMA extremes.
    extreme_lookback_days: int
    # Absolute position size; the trained winners use one unit.
    position_size: int = 1

    def __post_init__(self) -> None:
        for name in ("ewma_span", "extreme_lookback_days", "position_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")


# Saved rank-sum winners; these snapshots do not change when models are retrained.
DEFAULT_CONFIGS = {
    "2Y": EWMAConfig(ewma_span=126, extreme_lookback_days=5),
    "5Y": EWMAConfig(ewma_span=252, extreme_lookback_days=5),
    "10Y": EWMAConfig(ewma_span=20, extreme_lookback_days=20),
}


def load_default_config(product: str) -> EWMAConfig:
    if product not in PRODUCTS:
        raise ValueError(f"product must be one of {PRODUCTS}.")
    return DEFAULT_CONFIGS[product]


def generate_position_signals(
    data: pd.DataFrame,
    product: str,
    config: EWMAConfig | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.Series:
    """Return positions held on each date, using all supplied price history."""
    if product not in PRODUCTS:
        raise ValueError(f"product must be one of {PRODUCTS}.")
    prices = prepare_prices(data)
    config = config if config is not None else load_default_config(product)
    ewma = prices.ewm(alpha=2 / (config.ewma_span + 1), adjust=False).mean()
    rolling = ewma.rolling(config.extreme_lookback_days, min_periods=config.extreme_lookback_days)
    at_minimum = ewma.eq(rolling.min())
    at_maximum = ewma.eq(rolling.max())
    signals = at_maximum.astype(int) - at_minimum.astype(int)

    positions = np.zeros(len(prices), dtype=np.int64)
    current = 0
    for index in range(1, len(prices)):
        previous_signal = int(signals.iloc[index - 1])
        if current == 0:
            current = previous_signal
        elif current * previous_signal < 0:
            current = 0
        positions[index] = current * config.position_size
    position = pd.Series(positions, index=prices.index, name="position")
    return filter_positions(position, start_date, end_date)
