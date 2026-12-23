"""Generate t-stat positions from Bloomberg or a CSV price file."""

import argparse
from dataclasses import replace
from datetime import date
from pathlib import Path
from time import monotonic

import pandas as pd

if __package__:
    from .t_stat_model import PRODUCTS, generate_position_signals, load_default_config
else:
    from t_stat_model import PRODUCTS, generate_position_signals, load_default_config


BLOOMBERG_TICKERS = {
    "2Y": "TU1 COMB Comdty",
    "5Y": "FV1 COMB Comdty",
    "10Y": "TY1 COMB Comdty",
}


def load_bloomberg_prices(product: str, start_date: date, end_date: date) -> pd.DataFrame:
    """Fetch daily PX_LAST observations through the Bloomberg Desktop API."""
    if product not in BLOOMBERG_TICKERS:
        raise ValueError(f"product must be one of {PRODUCTS}.")
    if start_date > end_date:
        raise ValueError("Bloomberg data start date must not be later than end date.")
    try:
        import blpapi
    except ModuleNotFoundError as error:
        if error.name != "blpapi":
            raise
        raise ModuleNotFoundError(
            "Bloomberg requires blpapi. Install the Bloomberg Python SDK; "
            "see signal_generator/README.md. To use CSV, pass --source csv --input <file>."
        ) from error

    ticker = BLOOMBERG_TICKERS[product]
    options = blpapi.SessionOptions()
    options.setServerHost("localhost")
    options.setServerPort(8194)
    session = blpapi.Session(options)
    try:
        if not session.start():
            raise RuntimeError("Could not start Bloomberg session; check the Terminal and Desktop API.")
        if not session.openService("//blp/refdata"):
            raise RuntimeError("Could not open Bloomberg //blp/refdata service.")
        service = session.getService("//blp/refdata")
        request = service.createRequest("HistoricalDataRequest")
        request.getElement("securities").appendValue(ticker)
        request.getElement("fields").appendValue("PX_LAST")
        request.set("startDate", start_date.strftime("%Y%m%d"))
        request.set("endDate", end_date.strftime("%Y%m%d"))
        request.set("periodicitySelection", "DAILY")
        session.sendRequest(request)

        rows = []
        deadline = monotonic() + 30
        while True:
            remaining_ms = int((deadline - monotonic()) * 1000)
            if remaining_ms <= 0:
                raise TimeoutError(f"Bloomberg historical data request timed out for {ticker}.")
            event = session.nextEvent(remaining_ms)
            event_type = event.eventType()
            for message in event:
                if event_type == blpapi.Event.REQUEST_STATUS:
                    raise RuntimeError(f"Bloomberg request failed: {message}")
                if event_type == blpapi.Event.SESSION_STATUS and str(message.messageType()) in (
                    "SessionTerminated", "SessionStartupFailure",
                ):
                    raise RuntimeError(f"Bloomberg session ended: {message}")
                if event_type not in (blpapi.Event.PARTIAL_RESPONSE, blpapi.Event.RESPONSE):
                    continue
                if message.hasElement("responseError"):
                    raise RuntimeError(f"Bloomberg response error: {message.getElement('responseError')}")
                if not message.hasElement("securityData"):
                    raise RuntimeError(f"Bloomberg response has no securityData: {message}")
                security = message.getElement("securityData")
                if security.hasElement("securityError"):
                    raise RuntimeError(f"Bloomberg security error for {ticker}: {security.getElement('securityError')}")
                if security.hasElement("fieldExceptions") and security.getElement("fieldExceptions").numValues():
                    raise RuntimeError(f"Bloomberg field error for {ticker}: {security.getElement('fieldExceptions')}")
                if not security.hasElement("fieldData"):
                    raise RuntimeError(f"Bloomberg response has no fieldData for {ticker}.")
                data = security.getElement("fieldData")
                for index in range(data.numValues()):
                    observation = data.getValueAsElement(index)
                    if not observation.hasElement("date", True) or not observation.hasElement("PX_LAST", True):
                        raise ValueError(f"Bloomberg returned an incomplete date or PX_LAST for {ticker}: {observation}")
                    rows.append({
                        "date": observation.getElementAsDatetime("date"),
                        "price": observation.getElementAsFloat("PX_LAST"),
                    })
            if event_type == blpapi.Event.RESPONSE:
                break
        if not rows:
            raise ValueError(f"Bloomberg returned no PX_LAST observations for {ticker}.")
        return pd.DataFrame(rows, columns=["date", "price"])
    finally:
        session.stop()


def parse_csv_dates(values: pd.Series) -> pd.Series:
    """Parse CSV dates stored as strings or Excel serial numbers."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    numeric_mask = values.notna() & numeric_values.notna()
    parsed = pd.Series(pd.NaT, index=values.index, name=values.name, dtype="datetime64[ns]")
    if numeric_mask.any():
        parsed.loc[numeric_mask] = pd.to_datetime(
            numeric_values.loc[numeric_mask], unit="D", origin="1899-12-30", errors="raise"
        )
    text_mask = values.notna() & ~numeric_mask
    if text_mask.any():
        parsed.loc[text_mask] = pd.to_datetime(values.loc[text_mask], errors="raise")
    return parsed


def load_prices(path: Path, product: str) -> pd.DataFrame:
    """Read either the repository's multi-product CSV or a date,price CSV."""
    frame = pd.read_csv(path)
    product_column = f"{product} future"
    if product_column in frame.columns:
        column_index = frame.columns.get_loc(product_column)
        if column_index == 0 or not frame.columns[column_index - 1].strip().lower().startswith("date"):
            raise ValueError(f"{product_column} must be immediately preceded by its date column.")
        date_column, price_column = frame.columns[column_index - 1], product_column
    elif {"date", "price"}.issubset(frame.columns):
        date_column, price_column = "date", "price"
    else:
        raise ValueError(f"CSV must contain {product_column} with a preceding date column, or date and price.")
    observations = frame.loc[:, [date_column, price_column]].copy()
    observations.columns = ["date", "price"]
    observations = observations.dropna(how="all")
    observations["date"] = parse_csv_dates(observations["date"])
    return observations


def add_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--product", choices=PRODUCTS, required=True)
    parser.add_argument(
        "--source", choices=("bloomberg", "csv"),
        help="Price source (default: Bloomberg, or CSV when --input is supplied)",
    )
    parser.add_argument("--input", type=Path, help="CSV price file; selects CSV when --source is omitted")
    parser.add_argument("--data-start-date", type=date.fromisoformat, help="Bloomberg history start (YYYY-MM-DD)")
    parser.add_argument("--data-end-date", type=date.fromisoformat, help="Bloomberg history end (YYYY-MM-DD)")


def validate_source(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    source = args.source or ("csv" if args.input is not None else "bloomberg")
    if source == "csv" and args.input is None:
        parser.error("--source csv requires --input")
    if source == "bloomberg":
        if args.input is not None:
            parser.error("--input is only valid for CSV; use --source csv")
        if args.data_start_date is None or args.data_end_date is None:
            parser.error("Bloomberg requires --data-start-date and --data-end-date")
        if args.data_start_date > args.data_end_date:
            parser.error("--data-start-date must not be later than --data-end-date")
    elif args.data_start_date is not None or args.data_end_date is not None:
        parser.error("--data-start-date and --data-end-date are only valid for Bloomberg")
    return source


def load_source_prices(args: argparse.Namespace, source: str) -> pd.DataFrame:
    if source == "bloomberg":
        print(
            f"Loading prices from Bloomberg: {BLOOMBERG_TICKERS[args.product]} "
            f"(PX_LAST, {args.data_start_date} to {args.data_end_date})",
            flush=True,
        )
        return load_bloomberg_prices(args.product, args.data_start_date, args.data_end_date)
    if source == "csv":
        print(f"Loading prices from CSV: {args.input}", flush=True)
        return load_prices(args.input, args.product)
    raise ValueError(f"Unknown price source: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--output", type=Path, help="Output CSV (default: results/t_stat_signals/<product>.csv)")
    parser.add_argument("--start-date", help="First output date (inclusive); earlier prices provide history")
    parser.add_argument("--end-date", help="Last output date (inclusive)")
    parser.add_argument("--lookback-days", type=int)
    parser.add_argument("--volatility-lookback-days", type=int)
    parser.add_argument("--target-annualized-volatility", type=float, help="Annual volatility as a decimal, e.g. 0.015")
    parser.add_argument("--position-rounding-increment", type=float)
    parser.add_argument(
        "--rebalance-frequency", choices=("daily", "weekly"),
        help="Rebalance daily or on Mondays only (default: weekly)",
    )
    parser.add_argument("--volatility-scaling", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--position-cap", type=float, help="Maximum absolute position")
    parser.add_argument("--no-position-cap", action="store_true", help="Disable the default position cap")
    parser.add_argument("--signal-cutoff", type=float)
    parser.add_argument("--rebalance-threshold-fraction", type=float)
    args = parser.parse_args()
    if args.no_position_cap and args.position_cap is not None:
        parser.error("--position-cap and --no-position-cap cannot be used together")
    source = validate_source(args, parser)
    config = load_default_config(args.product)
    overrides = {
        name: getattr(args, name)
        for name in (
            "lookback_days", "volatility_lookback_days", "target_annualized_volatility",
            "position_rounding_increment", "rebalance_frequency", "volatility_scaling",
            "position_cap", "signal_cutoff", "rebalance_threshold_fraction",
        )
        if getattr(args, name) is not None
    }
    if args.no_position_cap:
        overrides["position_cap"] = None
    config = replace(config, **overrides)
    prices = load_source_prices(args, source)
    position = generate_position_signals(prices, args.product, config, args.start_date, args.end_date)
    output = args.output or Path("results") / "t_stat_signals" / f"{args.product.lower()}.csv"
    if args.input is not None and output.resolve() == args.input.resolve():
        raise ValueError("Output CSV must differ from the input file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    position.to_csv(output, index_label="date")
    print(f"Saved {len(position)} positions to {output}")


if __name__ == "__main__":
    main()
