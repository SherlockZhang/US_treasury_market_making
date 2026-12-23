import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import date
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from run_backtest.backtest_ewma_extreme_strategy import run_backtest
from signal_generator import run_EWMA_model as runner
from signal_generator.EWMA_model import (
    generate_position_signals,
    load_default_config,
)


ROOT = Path(__file__).resolve().parent.parent


class EWMAModelTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2022-01-03", periods=400)
        returns = 0.0001 + 0.002 * np.sin(np.arange(len(dates)) / 9)
        self.data = pd.DataFrame({"date": dates, "price": 100 * np.cumprod(1 + returns)})

    def test_positions_match_full_history_backtest(self):
        for product in ("2Y", "5Y", "10Y"):
            default = load_default_config(product)
            for config in (default, replace(default, ewma_span=7, extreme_lookback_days=3, position_size=2)):
                with self.subTest(product=product, config=config):
                    actual = generate_position_signals(self.data, product, config)
                    prices = self.data.set_index("date")["price"].rename(f"{product} future")
                    expected = run_backtest(
                        prices,
                        ewma_span=config.ewma_span,
                        extreme_lookback_days=config.extreme_lookback_days,
                        position_size=config.position_size,
                        trading_cost_ratio=0,
                    )["position"]
                    pd.testing.assert_series_equal(actual, expected)

    def test_position_transitions_and_filtered_history(self):
        data = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=8),
            "price": [100, 101, 102, 101, 100, 99, 100, 101],
        })
        config = replace(load_default_config("2Y"), ewma_span=1, extreme_lookback_days=2)
        full = generate_position_signals(data, "2Y", config)
        self.assertEqual(full.tolist(), [0, 0, 1, 1, 0, -1, -1, 0])
        filtered = generate_position_signals(data, "2Y", config, data["date"].iloc[2], data["date"].iloc[6])
        pd.testing.assert_series_equal(filtered, full.iloc[2:7])
        flat = generate_position_signals(data.assign(price=100), "2Y", config)
        self.assertTrue(flat.eq(0).all())
        self.assertTrue(generate_position_signals(
            data, "2Y", replace(config, extreme_lookback_days=1)
        ).eq(0).all())

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "product"):
            load_default_config("30Y")
        for name in ("ewma_span", "extreme_lookback_days", "position_size"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                replace(load_default_config("2Y"), **{name: 0})
        with self.assertRaisesRegex(ValueError, "duplicate dates"):
            generate_position_signals(pd.concat([self.data, self.data.iloc[:1]]), "2Y")
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            generate_position_signals(self.data.assign(price=0), "2Y")
        with self.assertRaisesRegex(ValueError, "start_date"):
            generate_position_signals(self.data, "2Y", start_date="2024-01-01", end_date="2023-01-01")
        with self.assertRaisesRegex(ValueError, "No price dates"):
            generate_position_signals(self.data, "2Y", start_date="2030-01-01")

    def test_csv_cli_and_copied_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(
                ROOT / "signal_generator", root / "signal_generator",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            prices = root / "prices.csv"
            self.data.to_csv(prices, index=False)
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            for command in (
                [str(root / "signal_generator" / "run_EWMA_model.py")],
                ["-m", "signal_generator.run_EWMA_model"],
            ):
                output = root / "positions.csv"
                result = subprocess.run(
                    [sys.executable, *command, "--product", "5Y", "--input", str(prices),
                     "--output", str(output), "--ewma-span", "7", "--extreme-lookback-days", "3",
                     "--position-size", "2", "--start-date", "2023-01-02"],
                    cwd=root, env=env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"Loading prices from CSV: {prices}", result.stdout)
                actual = pd.read_csv(output, parse_dates=["date"]).set_index("date")["position"]
                config = replace(load_default_config("5Y"), ewma_span=7, extreme_lookback_days=3, position_size=2)
                expected = generate_position_signals(self.data, "5Y", config, start_date="2023-01-02")
                pd.testing.assert_series_equal(actual, expected, check_freq=False)

    def test_runner_defaults_to_bloomberg(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "positions.csv"
            args = [
                "run_EWMA_model.py", "--product", "10Y",
                "--data-start-date", "2022-01-03", "--data-end-date", "2023-07-14",
                "--start-date", "2023-01-02", "--output", str(output),
            ]
            stdout = StringIO()
            with patch.object(sys, "argv", args), patch.object(
                runner.price_source, "load_bloomberg_prices", return_value=self.data
            ) as load, redirect_stdout(stdout):
                runner.main()
            load.assert_called_once_with("10Y", date(2022, 1, 3), date(2023, 7, 14))
            self.assertIn("Loading prices from Bloomberg: TY1 COMB Comdty", stdout.getvalue())
            actual = pd.read_csv(output, parse_dates=["date"]).set_index("date")["position"]
            expected = generate_position_signals(self.data, "10Y", start_date="2023-01-02")
            pd.testing.assert_series_equal(actual, expected, check_freq=False)


if __name__ == "__main__":
    unittest.main()
