"""Backtest and report four CDF winners plus EWMA and KAMA for one Treasury future.

Used by ``run_six_models.py``. The chart helpers and report logic live here so the
backtest does not import anything from the ``research`` folder.
"""

from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyse_code import analyze_best_four_futures_strategies as reference
from run_backtest.cdf_2y import FREQUENCIES, backtest_cdf


MODEL_SLUGS = {
    "EWMA": "ewma",
    "KAMA": "kama",
}
MODEL_COLORS = {
    "Normal CDF scaled daily": "#69a9e3",
    "Normal CDF scaled weekly": "#124a87",
    "Normal CDF unscaled daily": "#f08080",
    "Normal CDF unscaled weekly": "#a51c30",
    "EWMA": "#79c879",
    "KAMA": "#176b37",
}
CHECKED_METRICS = ("sharpe_ratio", "max_drawdown_pct", "calmar_ratio")
# Allow metric noise from small changes in the precision of source prices.
TRAINING_METRIC_ATOL = 1e-6


# Chart helpers ---------------------------------------------------------------

def model_name(row: pd.Series) -> str:
    scaling = "scaled" if row["volatility_scaling"] else "unscaled"
    return (
        f"Normal CDF {scaling} {row['rebalance_frequency']} "
        f"T={int(row['signal_lookback_days'])}"
    )


def model_color(name: str) -> str:
    if name in MODEL_COLORS:
        return MODEL_COLORS[name]
    for mode, color in MODEL_COLORS.items():
        if name.startswith(f"{mode} T="):
            return color
    raise ValueError(f"No chart color configured for {name}.")


def plot_price_and_position(ax, frame: pd.DataFrame) -> None:
    position = frame["position"]
    if position.empty or not np.isfinite(position).all():
        raise ValueError("Position chart requires non-empty, finite position values.")
    dates = pd.DatetimeIndex(frame.index)
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("Position chart requires strictly increasing dates.")
    widths = (dates[1:] - dates[:-1]).total_seconds() / 86400
    widths = np.append(widths, 1.0)
    maximum = float(position.abs().max())
    position_limit = maximum if maximum > 0 else 1.0
    colors = np.where(position.gt(0), "green", "red")
    ax.bar(dates, position, width=widths, align="edge", color=colors, alpha=0.25, linewidth=0)
    ax.set_ylim(-position_limit, position_limit)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_ylabel("Position (units)")
    ax.grid(axis="y", alpha=0.2)
    price_axis = ax.twinx()
    price_axis.plot(dates, frame["price"], color="#263445", linewidth=1)
    price_axis.set_ylabel("Futures price")


def save_plots(
    frames: dict[str, pd.DataFrame],
    labels: dict[str, str],
    period: str,
    directory: Path,
    instrument: str,
) -> None:
    for column, filename, ylabel in (
        ("cumulative_pnl_pct", "cumulative_pnl", "Cumulative return (%)"),
        ("drawdown", "drawdown", "Drawdown from running peak (%)"),
    ):
        fig, ax = plt.subplots(figsize=(16, 8))
        for name, frame in frames.items():
            values = frame[column] * (100 if column == "drawdown" else 1)
            ax.plot(
                frame.index, values, color=model_color(name),
                label=f"{name}: {labels[name]}",
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set(
            title=f"{instrument} six best models: {period}",
            xlabel="Date",
            ylabel=ylabel,
        )
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / f"{period}_{filename}.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(len(frames), 1, figsize=(18, 19), sharex=True)
    for ax, (name, frame) in zip(axes, frames.items()):
        plot_price_and_position(ax, frame)
        ax.set_title(f"{name}: {labels[name]}", loc="left", fontsize=10, weight="bold")
    axes[-1].set_xlabel("Date")
    fig.suptitle(f"{instrument} price and positions: {period}", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(directory / f"{period}_price_positions.png", dpi=150)
    plt.close(fig)


# Backtests -------------------------------------------------------------------

def _check_training(name: str, frame: pd.DataFrame, row: pd.Series) -> None:
    actual = reference.statistics(frame)
    for metric in CHECKED_METRICS:
        if not np.isclose(actual[metric], row[metric], rtol=0, atol=TRAINING_METRIC_ATOL):
            raise ValueError(
                f"{name} training {metric} does not match its parameter grid "
                f"(actual: {actual[metric]}, saved: {row[metric]}). "
                "Check the training prices and regenerate the best parameters if they changed."
            )


def cdf_frames(
    prices: pd.Series, winners: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
    instrument: str, target: float, position_cap: float | None,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    frames, labels = {}, {}
    for _, row in winners.iterrows():
        name = model_name(row)
        scaled = bool(row["volatility_scaling"])
        frame = backtest_cdf(
            prices, int(row["signal_lookback_days"]), row["rebalance_frequency"],
            scaled, start, end, instrument, target, position_cap,
        )
        if start == reference.START:
            _check_training(name, frame, row)
        frames[name] = frame
        labels[name] = (
            f"{row['rebalance_frequency']}; {'scaled' if scaled else 'unscaled'}; "
            f"T={int(row['signal_lookback_days'])}; rounding=0.5"
            + (f"; cap=+/-{position_cap:g}" if position_cap is not None else "")
            + (f"; target={target * 100:g}%" if scaled else "")
        )
    return frames, labels


def _ewma(prices: pd.Series, e: pd.Series, start: pd.Timestamp, size: int) -> pd.DataFrame:
    return reference.ewma.run_backtest(
        prices, int(e["n"]), int(e["m"]), start_date=start, position_size=size,
    ).loc[start:].copy()


def _kama(prices: pd.Series, k: pd.Series, start: pd.Timestamp, size: int) -> pd.DataFrame:
    return reference.kama.run_backtest(
        prices, int(k["alpha_fast_n"]), int(k["alpha_slow_n"]),
        int(k["er_lookback_days"]), int(k["kama_extreme_window_m"]),
        start_date=start, position_size=size,
    ).loc[start:].copy()


def trend_frames(
    prices: pd.Series, start: pd.Timestamp, end: pd.Timestamp,
    ewma_winner: pd.Series, kama_winner: pd.Series, position_size: int = 1,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    active = prices.loc[reference.START:end]
    runners = {"EWMA": (_ewma, ewma_winner), "KAMA": (_kama, kama_winner)}
    frames = {name: run(active, row, start, position_size) for name, (run, row) in runners.items()}
    if start == reference.START:
        for name, (run, row) in runners.items():
            frame = frames[name] if position_size == 1 else run(active, row, start, 1)
            _check_training(name, frame, row)
    e, k = ewma_winner, kama_winner
    labels = {
        "EWMA": f"N={int(e['n'])}, M={int(e['m'])}, position=+/-{position_size}",
        "KAMA": (
            f"fast={int(k['alpha_fast_n'])}, slow={int(k['alpha_slow_n'])}, "
            f"ER={int(k['er_lookback_days'])}, M={int(k['kama_extreme_window_m'])}, "
            f"position=+/-{position_size}"
        ),
    }
    return frames, labels


TrendSource = Callable[[pd.Timestamp, pd.Timestamp], tuple[dict[str, pd.DataFrame], dict[str, str]]]


def build_frames(
    prices: pd.Series, winners: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
    instrument: str, target: float, position_cap: float | None,
    ewma_winner: pd.Series | None, kama_winner: pd.Series | None, trend_position_size: int = 1,
    custom_trends: TrendSource | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    frames, labels = cdf_frames(prices, winners, start, end, instrument, target, position_cap)
    if custom_trends is not None:
        trends, trend_labels = custom_trends(start, end)
    else:
        trends, trend_labels = trend_frames(
            prices, start, end, ewma_winner, kama_winner, trend_position_size
        )
    frames.update(trends)
    labels.update(trend_labels)
    for frame in frames.values():
        frame["drawdown"] = frame["wealth"] / frame["wealth"].cummax() - 1
        position_change = frame["position"].diff()
        position_change.iloc[0] = frame["position"].iloc[0]
        frame["position_changed"] = position_change.ne(0)
    return frames, labels


# Report ----------------------------------------------------------------------

def _slug(name: str) -> str:
    return MODEL_SLUGS.get(name, name.lower().replace(" ", "_").replace("=", ""))


def _save_annual(annual: list[dict], strategies: list[str], output: Path) -> None:
    table = pd.DataFrame(annual)
    table.to_csv(output / "2016_2025_annual_stats.csv", index=False, float_format="%.8f")
    metrics = (*reference.METRICS, "trading_volume", "position_turnover", "trading_cost_accumulated")
    pivot = table.pivot(index="year", columns="strategy", values=list(metrics))
    pivot = pivot.reindex(columns=pd.MultiIndex.from_product([metrics, strategies]))
    pivot.columns.names = ["metric", "strategy"]
    pivot.to_csv(output / "2016_2025_annual_stats_by_year_and_metric.csv", float_format="%.8f")
    pivot = pivot.swaplevel(axis=1).reindex(
        columns=pd.MultiIndex.from_product([strategies, metrics])
    )
    pivot.columns.names = ["strategy", "metric"]
    pivot.to_csv(output / "2016_2025_annual_stats_by_year_and_strategy.csv", float_format="%.8f")


def save_report(
    prices: pd.Series, winners: pd.DataFrame, output: Path, *,
    instrument: str, target: float, position_cap: float | None,
    ewma_winner: pd.Series | None, kama_winner: pd.Series | None, trend_position_size: int = 1,
    custom_trends: TrendSource | None = None,
) -> None:
    modes = set(zip(winners["volatility_scaling"], winners["rebalance_frequency"]))
    expected_modes = {(scaled, frequency) for scaled in (True, False) for frequency in FREQUENCIES}
    if len(winners) != 4 or modes != expected_modes:
        raise ValueError("Expected one winner for each of the four CDF modes.")
    output.mkdir(parents=True, exist_ok=True)
    winners.to_csv(output / "cdf_best_parameters.csv", index=False, float_format="%.10f")
    summary = []
    for period, start, end in (
        ("2016_2025", reference.START, reference.TRAIN_END),
        ("2026", reference.TEST_START, reference.TEST_END),
    ):
        frames, labels = build_frames(
            prices, winners, start, end, instrument, target, position_cap,
            ewma_winner, kama_winner, trend_position_size, custom_trends,
        )
        annual = []
        for name, frame in frames.items():
            frame.to_csv(
                output / f"{period}_{_slug(name)}_daily.csv",
                index_label="date", float_format="%.10f",
            )
            extra = {}
            if position_cap is not None and "uncapped_position" in frame:
                extra = {
                    "position_cap": position_cap,
                    "days_position_capped": int(frame["uncapped_position"].abs().gt(position_cap).sum()),
                }
            summary.append({
                "period": period, "instrument": instrument, "strategy": name,
                "parameters": labels[name], **extra,
                **reference.statistics(frame), **reference.trading_statistics(frame),
            })
            if period == "2016_2025":
                for year, yearly in frame.groupby(frame.index.year):
                    annual.append({
                        "instrument": instrument, "strategy": name, "parameters": labels[name],
                        "year": year, **reference.statistics(yearly),
                        **reference.trading_statistics(yearly),
                    })
        if annual:
            _save_annual(annual, list(frames), output)
        save_plots(frames, labels, period, output, instrument)
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False, float_format="%.8f")
    print(f"{instrument}: {output}")
