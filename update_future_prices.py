"""Replace futures price observations with Bloomberg data for a date range."""

# From the repository root, with Bloomberg Terminal running and blpapi installed:
#   python update_future_prices.py --start-date 2020-01-01 --end-date 2026-12-23
# This replaces the existing observations in future_price.csv.

import argparse
import csv
import io
import os
import tempfile
from datetime import date
from pathlib import Path

from signal_generator.price_utils import prepare_prices
from signal_generator.run_t_stat_model import BLOOMBERG_TICKERS, load_bloomberg_prices


ROOT = Path(__file__).resolve().parent


def update_prices(path: Path, start_date: date, end_date: date) -> None:
    if start_date > end_date:
        raise ValueError("Start date must not be later than end date.")

    original = path.read_bytes()
    encoding = "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"
    text = original.decode(encoding)
    newline = "\r\n" if "\r\n" in text else "\n"
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows:
        raise ValueError(f"{path} is empty.")
    header = rows[0]
    if any(len(row) != len(header) for row in rows[1:]):
        raise ValueError("All CSV rows must have the same number of columns as the header.")

    columns = {}
    for product in BLOOMBERG_TICKERS:
        matches = [i for i, name in enumerate(header) if name == f"{product} future"]
        if len(matches) != 1 or matches[0] == 0 or header[matches[0] - 1].strip().lower() != "date":
            raise ValueError(f"CSV must have one {product} future column preceded by a Date column.")
        columns[product] = (matches[0] - 1, matches[0])

    prices = {}
    for product in BLOOMBERG_TICKERS:
        print(f"Fetching {product} prices from {start_date} to {end_date}...", flush=True)
        observations = prepare_prices(load_bloomberg_prices(product, start_date, end_date))
        if observations.index.min().date() < start_date or observations.index.max().date() > end_date:
            raise ValueError(f"Bloomberg returned {product} prices outside the requested date range.")
        prices[product] = observations

    data_rows = rows[1:]
    needed_rows = max(len(series) for series in prices.values())
    data_rows.extend([[""] * len(header) for _ in range(max(0, needed_rows - len(data_rows)))])
    for product, (date_column, price_column) in columns.items():
        for row in data_rows:
            row[date_column] = ""
            row[price_column] = ""
        for row, (timestamp, price) in zip(data_rows, prices[product].items()):
            row[date_column] = f"{timestamp.month}/{timestamp.day}/{timestamp.year}"
            row[price_column] = str(price)

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding=encoding, newline="", dir=path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            writer = csv.writer(file, lineterminator=newline)
            writer.writerow(header)
            writer.writerows(data_rows)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    print(f"Updated {path} with " + ", ".join(f"{p}: {len(v)} rows" for p, v in prices.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, required=True, help="First date, inclusive (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=date.fromisoformat, required=True, help="Last date, inclusive (YYYY-MM-DD)")
    parser.add_argument("--file", type=Path, default=ROOT / "future_price.csv", help="Existing CSV to update")
    args = parser.parse_args()
    if args.start_date > args.end_date:
        parser.error("--start-date must not be later than --end-date")
    update_prices(args.file, args.start_date, args.end_date)


if __name__ == "__main__":
    main()
