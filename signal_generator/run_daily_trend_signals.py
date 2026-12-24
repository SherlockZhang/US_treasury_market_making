"""Generate model CSVs and fill the daily trend signal workbook."""

# Run from the signal_generator folder:
#
# Bloomberg (requires the Bloomberg Terminal and blpapi; starts 2020-01-01):
#   python run_daily_trend_signals.py
# Override the Bloomberg history start:
#   python run_daily_trend_signals.py --data-start-date 2022-01-01
# Multi-product price CSV:
#   python run_daily_trend_signals.py --input prices.csv
# Reproduce a past run using positions available before the run date:
#   python run_daily_trend_signals.py --input prices.csv --run-date 2025-01-13
# Choose the template, filled workbook, and model CSV output directory:
#   python run_daily_trend_signals.py --input prices.csv --template results\trend_signal_daily.xlsx --output filled.xlsx --results-dir results
# See all options:
#   python run_daily_trend_signals.py --help
#
# By default, results\trend_signal_daily.xlsx is updated in place. Use --output to
# save a separate copy. Each product uses its latest available position on or
# before the day before the run date; the selected dates are printed.

import argparse
import csv
import math
import re
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
MODELS = {
    "2Y": ("run_t_stat_model.py", "t_stat_signals"),
    "5Y": ("run_EWMA_model.py", "ewma_signals"),
    "10Y": ("run_EWMA_model.py", "ewma_signals"),
}


def template_rows(sheet):
    headers = {
        str(cell.value).strip().lower(): cell.column
        for cell in sheet[1] if cell.value is not None
    }
    required = ("underlying", "signal", "current value")
    if any(name not in headers for name in required):
        raise ValueError(f"Template must contain these headers: {', '.join(required)}.")

    rows = {}
    for row in range(2, sheet.max_row + 1):
        underlying = sheet.cell(row, headers["underlying"]).value
        matches = re.findall(r"\b(?:2Y|5Y|10Y)\b", str(underlying), flags=re.IGNORECASE)
        if len(matches) > 1:
            raise ValueError(f"Ambiguous product in template row {row}: {underlying}")
        if matches:
            product = matches[0].upper()
            if product in rows:
                raise ValueError(f"Duplicate {product} row in template.")
            rows[product] = row
    if set(rows) != set(MODELS):
        raise ValueError("Template must contain one underlying row each for 2Y, 5Y, and 10Y.")
    return rows, headers


def latest_position(path, cutoff):
    latest = None
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"date", "position"}.issubset(reader.fieldnames):
            raise ValueError(f"{path} must have date and position columns.")
        for row in reader:
            observation_date = date.fromisoformat(row["date"])
            position = float(row["position"])
            if not math.isfinite(position):
                raise ValueError(f"Non-finite position in {path} on {observation_date}.")
            if observation_date <= cutoff and (latest is None or observation_date > latest[0]):
                latest = (observation_date, position)
    if latest is None:
        raise ValueError(f"No position on or before {cutoff} in {path}.")
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Multi-product prices CSV")
    source.add_argument(
        "--data-start-date", type=date.fromisoformat,
        help="Bloomberg history start (YYYY-MM-DD; default: 2020-01-01)",
    )
    parser.add_argument("--template", type=Path, default=HERE / "results" / "trend_signal_daily.xlsx",
                        help="Workbook template (default: results/trend_signal_daily.xlsx next to this script)")
    parser.add_argument("--output", type=Path, help="Filled workbook (default: update the template in place)")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results", help="Directory for generated model CSVs")
    parser.add_argument("--run-date", type=date.fromisoformat, default=date.today(), help="Run date (default: today); positions are from before this date")
    args = parser.parse_args()
    cutoff = args.run_date - timedelta(days=1)
    workbook_output = args.output if args.output is not None else args.template
    if args.input is None and args.data_start_date is None:
        args.data_start_date = date(2020, 1, 1)

    if args.data_start_date is not None and args.data_start_date > cutoff:
        parser.error("--data-start-date must be on or before yesterday")
    if args.input is not None:
        with args.input.open(newline="", encoding="utf-8-sig") as file:
            fields = next(csv.reader(file), [])
        if not all(f"{product} future" in fields for product in MODELS):
            parser.error("--input must contain 2Y future, 5Y future, and 10Y future columns")

    workbook = load_workbook(args.template)
    sheet = workbook.active
    rows, headers = template_rows(sheet)
    results = {}
    for product, (script, folder) in MODELS.items():
        output = args.results_dir / folder / f"{product.lower()}.csv"
        if args.input is not None and output.resolve() == args.input.resolve():
            parser.error("A model output CSV would overwrite --input")
        command = [
            sys.executable, str(HERE / script), "--product", product,
            "--end-date", cutoff.isoformat(), "--output", str(output),
        ]
        if args.input is not None:
            command.extend(("--input", str(args.input.resolve())))
        else:
            command.extend(("--data-start-date", args.data_start_date.isoformat(),
                            "--data-end-date", cutoff.isoformat()))
        subprocess.run(command, check=True)
        results[product] = latest_position(output, cutoff)

    for product, (observation_date, position) in results.items():
        row = rows[product]
        sheet.cell(row, headers["signal"], "Long" if position > 0 else "Short" if position < 0 else "Neutral")
        sheet.cell(row, headers["current value"], position)
        print(f"{product}: {observation_date}, position {position:g}", flush=True)
    workbook_output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(workbook_output)
    print(f"Saved workbook to {workbook_output}")


if __name__ == "__main__":
    main()
