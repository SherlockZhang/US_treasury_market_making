"""Backtest the six saved rank-sum winners for one Treasury future."""

import argparse
from pathlib import Path

import pandas as pd

from analyse_code import analyze_best_four_futures_strategies as reference
from not_used import analyze_2y_all_rank_sum_six_models as trends
from not_used import analyze_2y_four_cdf_modes_cap3 as report
from training_model import cdf_2y_grid
from training_model import search_2y_cdf_rank_sum as ranking
from training_model import search_5y_10y_cdf_rank_sum as longer
from training_model import search_cdf_custom_vol_daily_weekly as common


SAVED_REPORTS = {
    "2Y": "2y_backtest",
    "5Y": "5y_backtest",
    "10Y": "10y_backtest",
}


def run(product: str, output: Path) -> None:
    instrument = f"{product} future"
    prices = reference.cdf.load_single_future_prices(include_dbmf=False)[instrument]
    test_prices = prices.loc[reference.TEST_START:reference.TEST_END]
    if test_prices.empty:
        raise ValueError(f"No {instrument} prices in the configured out-of-sample period.")

    if product == "2Y":
        grid = ranking.rank_grid(cdf_2y_grid.search(prices))
        saved_cdf = ranking.OUTPUT / "cdf_best_parameters.csv"
        target, position_cap = report.TARGET, report.POSITION_CAP
    else:
        grid = ranking.rank_grid(common.search({instrument: prices}, (longer.ROUNDING,)))
        saved_cdf = longer.OUTPUTS[instrument] / "cdf_best_parameters.csv"
        target, position_cap = common.CONFIGURATIONS[instrument][0], None

    winners = grid.loc[grid["selected_best"]].copy()
    keys = [*ranking.GROUPS, "signal_lookback_days", "rank_sum"]
    expected = pd.read_csv(saved_cdf)[keys].sort_values(keys).reset_index(drop=True)
    actual = winners[keys].sort_values(keys).reset_index(drop=True)
    if not expected.equals(actual):
        raise ValueError(f"{instrument}: saved CDF winners differ from the current training grid.")

    saved_report = reference.RESULTS / SAVED_REPORTS[product]
    ewma = trends.selected_trend_winner(
        "EWMA", instrument, path=saved_report / "ewma_best_parameters.csv"
    )
    kama = trends.selected_trend_winner(
        "KAMA", instrument, path=saved_report / "kama_best_parameters.csv"
    )
    report.save_report(
        prices, winners, output, instrument=instrument, target=target,
        position_cap=position_cap, ewma_winner=ewma, kama_winner=kama,
        trend_position_size=1,
    )
    grid.to_csv(output / "cdf_parameter_grid.csv", index=False, float_format="%.10f")
    for model, row in (("ewma", ewma), ("kama", kama)):
        pd.DataFrame([row]).to_csv(
            output / f"{model}_best_parameters.csv", index=False, float_format="%.10f"
        )
    print(f"Out-of-sample data: {test_prices.index[0]:%Y-%m-%d} to {test_prices.index[-1]:%Y-%m-%d}")
    print(f"Results: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=tuple(SAVED_REPORTS), help="Treasury future to backtest")
    parser.add_argument(
        "--output-dir", type=Path,
        help="Output directory (default: results/six_model_backtests/<product>)",
    )
    args = parser.parse_args()
    output = args.output_dir or reference.RESULTS / "six_model_backtests" / args.product.lower()
    run(args.product, output)


if __name__ == "__main__":
    main()
