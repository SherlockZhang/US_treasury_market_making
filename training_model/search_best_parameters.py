"""Search CDF, EWMA, and KAMA parameters for chosen Treasury futures and save winners to Excel.

Examples (run from the repository root):
    python -m training_model.search_best_parameters --products 2Y --models EWMA
    python -m training_model.search_best_parameters --products 5Y 10Y --models CDF KAMA
    python -m training_model.search_best_parameters --products all --models all --selection sharpe
"""

import argparse
from pathlib import Path

import pandas as pd

from analyse_code import analyze_best_four_futures_strategies as reference
from training_model import cdf_2y_grid
from training_model import search_2y_cdf_rank_sum as cdf_ranking
from training_model import search_5y_10y_cdf_rank_sum as longer
from training_model import search_cdf_custom_vol_daily_weekly as common
from training_model import search_ewma_kama_trading_cost_grid as trends
from training_model.rank_search_metrics import METRICS, rank_metrics


PRODUCTS = ("2Y", "5Y", "10Y")
MODELS = ("CDF", "EWMA", "KAMA")
# Winner rule for every model: sum of Sharpe, max-drawdown and Calmar ranks.
DEFAULT_SELECTION = "rank_sum"
OUTPUT_DIR = Path(__file__).resolve().parent / "best_parameters"


def select(
    grid: pd.DataFrame, groups: list[str], selection: str, parameters: list[str]
) -> pd.DataFrame:
    """Mark one winner per group by rank-sum or by training Sharpe.

    Rows tied on the selection rule are flagged in ``tied_best``; the winner among
    them is the highest Sharpe, then the smallest parameter values.
    """
    if selection == "rank_sum":
        ranked = rank_metrics(grid, groups)
    else:
        ranked = grid.drop(
            columns=[*METRICS.values(), "rank_sum", "selected_best"], errors="ignore"
        ).copy()
        ranked["sharpe_rank"] = (
            ranked.groupby(groups, sort=False)["sharpe_ratio"]
            .rank(ascending=False, method="min").astype("Int64")
        )
        ranked["selected_best"] = ranked["sharpe_rank"].eq(1).fillna(False).astype(bool)
    ranked["tied_best"] = ranked["selected_best"] & (
        ranked.groupby(groups, sort=False)["selected_best"].transform("sum") > 1
    )
    tied = ranked.loc[ranked["selected_best"]].sort_values(
        [*groups, "sharpe_ratio", *parameters],
        ascending=[True] * len(groups) + [False] + [True] * len(parameters),
        kind="stable",
    )
    keep = tied.groupby(groups, sort=False).head(1).index
    ranked["selected_best"] = ranked.index.isin(keep)
    return ranked


def search_cdf(product: str, prices: pd.Series, selection: str) -> pd.DataFrame:
    instrument = f"{product} future"
    if product == "2Y":
        grid = cdf_2y_grid.search(prices)
    else:
        grid = common.search({instrument: prices}, (longer.ROUNDING,))
    grid = select(grid, cdf_ranking.GROUPS, selection, ["signal_lookback_days"])
    order = "rank_sum" if selection == "rank_sum" else "sharpe_rank"
    return grid.sort_values(
        [*cdf_ranking.GROUPS, order, "signal_lookback_days"],
        ascending=[False, True, True, True], kind="stable",
    ).reset_index(drop=True)


def search_trend(model: str, product: str, prices: pd.Series, selection: str) -> pd.DataFrame:
    instrument = f"{product} future"
    grid = trends.search({instrument: prices}, models=(model,))[model]
    grid = select(grid, ["instrument"], selection, list(trends.PARAMETERS[model]))
    order = "rank_sum" if selection == "rank_sum" else "sharpe_rank"
    return grid.sort_values(
        [order, *trends.PARAMETERS[model]], kind="stable"
    ).reset_index(drop=True)


def save_excel(grid: pd.DataFrame, path: Path, model: str, product: str, selection: str) -> pd.DataFrame:
    best = grid.loc[grid["selected_best"]].copy()
    best.insert(1, "parameter_combinations", len(grid) if model != "CDF" else
                best[cdf_ranking.GROUPS].apply(tuple, axis=1).map(
                    grid.groupby(cdf_ranking.GROUPS).size()).values)
    settings = pd.DataFrame({
        "setting": ["product", "model", "selection", "training_start", "training_end"],
        "value": [product, model, selection, f"{reference.START:%Y-%m-%d}", f"{reference.TRAIN_END:%Y-%m-%d}"],
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        best.to_excel(writer, sheet_name="best_parameters", index=False)
        grid.to_excel(writer, sheet_name="parameter_grid", index=False)
        settings.to_excel(writer, sheet_name="settings", index=False)
    return best


def expand(values: list[str], allowed: tuple[str, ...]) -> tuple[str, ...]:
    values = [value.upper() for value in values]
    if "ALL" in values:
        return allowed
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise SystemExit(f"Unknown choice(s) {unknown}; choose from {allowed} or 'all'.")
    return tuple(value for value in allowed if value in values)


def run(products: tuple[str, ...], models: tuple[str, ...], selection: str | None, output: Path) -> list[Path]:
    prices = reference.cdf.load_single_future_prices(include_dbmf=False)
    written = []
    for product in products:
        instrument_prices = prices[f"{product} future"]
        for model in models:
            rule = selection or DEFAULT_SELECTION
            print(f"Searching {model} for {product} ({rule}) ...", flush=True)
            if model == "CDF":
                grid = search_cdf(product, instrument_prices, rule)
            else:
                grid = search_trend(model, product, instrument_prices, rule)
            path = output / product.lower() / f"{model.lower()}_best_parameters.xlsx"
            best = save_excel(grid, path, model, product, rule)
            print(best.to_string(index=False, max_cols=12), f"\nSaved: {path}\n", sep="\n")
            written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--products", nargs="+", default=["all"],
                        help="2Y, 5Y, 10Y or all (default: all)")
    parser.add_argument("--models", nargs="+", default=["all"],
                        help="CDF, EWMA, KAMA or all (default: all)")
    parser.add_argument("--selection", choices=("rank_sum", "sharpe"),
                        help="Winner rule for every model (default: rank_sum; ties -> higher Sharpe)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Output root (default: training_model/best_parameters/<product>/)")
    args = parser.parse_args()
    run(expand(args.products, PRODUCTS), expand(args.models, MODELS), args.selection, args.output_dir)


if __name__ == "__main__":
    main()
