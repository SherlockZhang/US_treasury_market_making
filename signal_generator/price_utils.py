"""Shared price validation and output-date filtering for signal models."""

import numpy as np
import pandas as pd


def prepare_prices(data: pd.DataFrame) -> pd.Series:
    if not {"date", "price"}.issubset(data.columns):
        raise ValueError("data must contain date and price columns.")
    observations = data.loc[:, ["date", "price"]].copy()
    observations["date"] = pd.to_datetime(observations["date"], errors="raise")
    observations["price"] = pd.to_numeric(observations["price"], errors="raise")
    if observations.empty or observations.isna().any().any():
        raise ValueError("data must contain non-missing dates and prices.")
    if observations["date"].duplicated().any():
        raise ValueError("data contains duplicate dates.")
    if not np.isfinite(observations["price"]).all() or (observations["price"] <= 0).any():
        raise ValueError("prices must be finite and positive.")
    observations = observations.sort_values("date").set_index("date")
    if observations.index.tz is not None:
        raise ValueError("dates must be timezone-naive.")
    return observations["price"]


def filter_positions(
    position: pd.Series,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
) -> pd.Series:
    start = pd.Timestamp(start_date) if start_date is not None else None
    end = pd.Timestamp(end_date) if end_date is not None else None
    if start is not None and end is not None and start > end:
        raise ValueError("start_date must not be later than end_date.")
    position = position.loc[start:end]
    if position.empty:
        raise ValueError("No price dates are available in the requested range.")
    return position
