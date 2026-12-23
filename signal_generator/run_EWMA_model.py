"""Generate EWMA positions from Bloomberg or a CSV price file."""

import argparse
from dataclasses import replace
from pathlib import Path

if __package__:
    from . import run_t_stat_model as price_source
    from .EWMA_model import generate_position_signals, load_default_config
else:
    import run_t_stat_model as price_source
    from EWMA_model import generate_position_signals, load_default_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    price_source.add_source_arguments(parser)
    parser.add_argument("--output", type=Path, help="Output CSV (default: results/ewma_signals/<product>.csv)")
    parser.add_argument("--start-date", help="First output date (inclusive); earlier prices provide history")
    parser.add_argument("--end-date", help="Last output date (inclusive)")
    parser.add_argument("--ewma-span", type=int, help="EWMA span N")
    parser.add_argument("--extreme-lookback-days", type=int, help="Rolling extreme lookback M")
    parser.add_argument("--position-size", type=int, help="Absolute position size")
    args = parser.parse_args()
    source = price_source.validate_source(args, parser)
    config = load_default_config(args.product)
    overrides = {
        name: getattr(args, name)
        for name in ("ewma_span", "extreme_lookback_days", "position_size")
        if getattr(args, name) is not None
    }
    config = replace(config, **overrides)
    prices = price_source.load_source_prices(args, source)
    position = generate_position_signals(prices, args.product, config, args.start_date, args.end_date)
    output = args.output or Path("results") / "ewma_signals" / f"{args.product.lower()}.csv"
    if args.input is not None and output.resolve() == args.input.resolve():
        raise ValueError("Output CSV must differ from the input file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    position.to_csv(output, index_label="date")
    print(f"Saved {len(position)} positions to {output}")


if __name__ == "__main__":
    main()
