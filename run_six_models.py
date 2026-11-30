"""Backtest the six saved best-parameter models for one Treasury future.

Parameters come from training_model/best_parameters/<product>/, written by
`python -m training_model.search_best_parameters`.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyse_code import analyze_best_four_futures_strategies as reference
from run_backtest import six_model_report as report
from run_backtest.cdf_2y import POSITION_CAP, TARGET
from training_model import search_best_parameters as best_parameters
from training_model import search_cdf_custom_vol_daily_weekly as common


PRODUCTS = best_parameters.PRODUCTS
PARAMETERS_DIR = best_parameters.OUTPUT_DIR


def load_best(model: str, product: str, parameters_dir: Path = PARAMETERS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (winners, full grid) for one model from its best-parameters workbook."""
    instrument = f"{product} future"
    path = parameters_dir / product.lower() / f"{model.lower()}_best_parameters.xlsx"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Create it with: python -m training_model.search_best_parameters "
            f"--products {product} --models {model}"
        )
    sheets = pd.read_excel(path, sheet_name=["best_parameters", "parameter_grid"])
    winners = sheets["best_parameters"]
    winners = winners.loc[winners["instrument"].eq(instrument) & winners["selected_best"].astype(bool)]
    if winners.empty:
        raise ValueError(f"No selected {model} winner for {instrument} in {path}.")
    if not np.isclose(
        winners["trading_cost_ratio"], reference.cdf.TRADING_COST_RATIOS[instrument], rtol=0, atol=1e-12
    ).all():
        raise ValueError(f"{model} winners in {path} use a different trading cost for {instrument}.")
    return winners.reset_index(drop=True), sheets["parameter_grid"]


def trend_winner(model: str, product: str, parameters_dir: Path = PARAMETERS_DIR) -> pd.Series:
    winners, _ = load_best(model, product, parameters_dir)
    if len(winners) > 1:
        raise ValueError(f"Expected one {model} winner for {product}; re-run search_best_parameters.")
    return winners.iloc[0]


def run(product: str, output: Path, parameters_dir: Path = PARAMETERS_DIR) -> None:
    instrument = f"{product} future"
    prices = reference.cdf.load_single_future_prices(include_dbmf=False)[instrument]
    test_prices = prices.loc[reference.TEST_START:reference.TEST_END]
    if test_prices.empty:
        raise ValueError(f"No {instrument} prices in the configured out-of-sample period.")

    if product == "2Y":
        target, position_cap = TARGET, POSITION_CAP
    else:
        target, position_cap = common.CONFIGURATIONS[instrument][0], None

    winners, grid = load_best("CDF", product, parameters_dir)
    ewma = trend_winner("EWMA", product, parameters_dir)
    kama = trend_winner("KAMA", product, parameters_dir)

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
    print(f"Parameters: {parameters_dir / product.lower()}")
    print(f"Out-of-sample data: {test_prices.index[0]:%Y-%m-%d} to {test_prices.index[-1]:%Y-%m-%d}")
    print(f"Results: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("product", choices=PRODUCTS, help="Treasury future to backtest")
    parser.add_argument(
        "--output-dir", type=Path,
        help="Output directory (default: results/six_model_backtests/<product>)",
    )
    parser.add_argument(
        "--parameters-dir", type=Path, default=PARAMETERS_DIR,
        help="Best-parameters root (default: training_model/best_parameters)",
    )
    args = parser.parse_args()
    output = args.output_dir or reference.RESULTS / "six_model_backtests" / args.product.lower()
    run(args.product, output, args.parameters_dir)


if __name__ == "__main__":
    main()
