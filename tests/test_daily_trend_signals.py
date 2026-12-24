import csv
import os
import subprocess
import sys
import tempfile
import unittest
from copy import copy
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook

from signal_generator import run_daily_trend_signals as daily
from signal_generator.EWMA_model import generate_position_signals as ewma_positions
from signal_generator.t_stat_model import generate_position_signals as t_stat_positions


ROOT = Path(__file__).resolve().parent.parent


class DailyTrendSignalTests(unittest.TestCase):
    def test_default_template_in_results_is_updated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            results.mkdir()
            template = results / "trend_signal_daily.xlsx"
            workbook = Workbook()
            sheet = workbook.active
            sheet.append(["Underlying", "Signal", "Current Value"])
            for product in ("2Y", "5Y", "10Y"):
                sheet.append([f"CBT {product} US"])
            workbook.save(template)
            with patch.object(daily, "HERE", root), \
                    patch.object(sys, "argv", ["run_daily_trend_signals.py", "--run-date", "2025-01-13"]), \
                    patch.object(daily.subprocess, "run"), \
                    patch.object(daily, "latest_position", return_value=(date(2025, 1, 10), -1)):
                daily.main()
            filled = load_workbook(template).active
            for row in range(2, 5):
                self.assertEqual(filled.cell(row, 2).value, "Short")
                self.assertEqual(filled.cell(row, 3).value, -1)

    def test_bloomberg_default_and_explicit_start_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workbook = Workbook()
            sheet = workbook.active
            sheet.append(["Underlying", "Signal", "Current Value"])
            for product in ("2Y", "5Y", "10Y"):
                sheet.append([f"CBT {product} US"])
            template = root / "template.xlsx"
            workbook.save(template)
            for extra, start in (([], "2020-01-01"), (["--data-start-date", "2022-01-01"], "2022-01-01")):
                args = ["run_daily_trend_signals.py", "--template", str(template),
                        "--results-dir", str(root / "results"), "--run-date", "2025-01-13", *extra]
                with self.subTest(start=start), patch.object(sys, "argv", args), \
                        patch.object(daily.subprocess, "run") as run, \
                        patch.object(daily, "latest_position", return_value=(date(2025, 1, 10), 1)):
                    daily.main()
                self.assertEqual(run.call_count, 3)
                for call in run.call_args_list:
                    command = call.args[0]
                    self.assertEqual(command[command.index("--data-start-date") + 1], start)
                    self.assertEqual(command[command.index("--data-end-date") + 1], "2025-01-12")

    def test_csv_cli_fills_workbook_from_each_model_through_friday(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dates = pd.bdate_range(end="2025-01-10", periods=400)
            changes = 0.0004 + 0.001 * np.sin(np.arange(len(dates)) / 9)
            two = 100 * np.cumprod(1 + changes)
            five = 100 * np.cumprod(1 - changes)
            ten = np.full(len(dates), 100.0)
            prices = root / "prices.csv"
            pd.DataFrame({
                "Date": dates.strftime("%Y-%m-%d"), "2Y future": two,
                "Date.1": dates.strftime("%Y-%m-%d"), "5Y future": five,
                "Date.2": dates.strftime("%Y-%m-%d"), "10Y future": ten,
            }).to_csv(prices, index=False)
            workbook = Workbook()
            sheet = workbook.active
            sheet.append(["Type", "Strategy/Indicator", "Signal", "Current Value", "Underlying", "Explanation"])
            for product in ("10Y", "2Y", "5Y"):
                sheet.append(["Trend", "Example", None, None, f"CBT {product} US", "Keep this"])
            font = copy(sheet["F2"].font)
            font.bold = True
            sheet["F2"].font = font
            template = root / "template.xlsx"
            workbook.save(template)
            output = root / "filled.xlsx"
            results = root / "results"
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            run = subprocess.run([
                sys.executable, str(ROOT / "signal_generator" / "run_daily_trend_signals.py"),
                "--input", str(prices), "--template", str(template), "--output", str(output),
                "--results-dir", str(results), "--run-date", "2025-01-13",
            ], cwd=root, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            expected = {
                "2Y": t_stat_positions(pd.DataFrame({"date": dates, "price": two}), "2Y").iloc[-1],
                "5Y": ewma_positions(pd.DataFrame({"date": dates, "price": five}), "5Y").iloc[-1],
                "10Y": ewma_positions(pd.DataFrame({"date": dates, "price": ten}), "10Y").iloc[-1],
            }
            self.assertGreater(expected["2Y"], 0)
            self.assertLess(expected["5Y"], 0)
            self.assertEqual(expected["10Y"], 0)
            filled = load_workbook(output).active
            for row, product in enumerate(("10Y", "2Y", "5Y"), start=2):
                position = expected[product]
                self.assertEqual(filled.cell(row, 4).value, position)
                self.assertEqual(filled.cell(row, 3).value, "Long" if position > 0 else "Short" if position < 0 else "Neutral")
                self.assertEqual(filled.cell(row, 6).value, "Keep this")
                self.assertIn(f"{product}: 2025-01-10", run.stdout)
            self.assertTrue(filled["F2"].font.bold)
            self.assertIsNone(load_workbook(template).active["C2"].value)
            for product, (_, folder) in daily.MODELS.items():
                self.assertTrue((results / folder / f"{product.lower()}.csv").is_file())

            run = subprocess.run([
                sys.executable, str(ROOT / "signal_generator" / "run_daily_trend_signals.py"),
                "--input", str(prices), "--template", str(template),
                "--results-dir", str(results), "--run-date", "2025-01-13",
            ], cwd=root, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            updated = load_workbook(template).active
            for row, product in enumerate(("10Y", "2Y", "5Y"), start=2):
                self.assertEqual(updated.cell(row, 4).value, expected[product])
                self.assertEqual(updated.cell(row, 3).value, filled.cell(row, 3).value)
            self.assertTrue(updated["F2"].font.bold)

    def test_latest_position_rejects_missing_or_invalid_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "positions.csv"
            with path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerows([["date", "position"], ["2025-01-10", "-1"], ["2025-01-13", "1"]])
            self.assertEqual(daily.latest_position(path, date(2025, 1, 12)), (date(2025, 1, 10), -1))
            with self.assertRaisesRegex(ValueError, "No position"):
                daily.latest_position(path, date(2025, 1, 9))
            path.write_text("date,position\n2025-01-10,nan\n")
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                daily.latest_position(path, date(2025, 1, 12))

    def test_template_requires_one_row_per_product(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["Underlying", "Signal", "Current Value"])
        for underlying in ("CBT 2Y US", "CBT 2Y US", "CBT 5Y US", "CBT 10Y US"):
            sheet.append([underlying])
        with self.assertRaisesRegex(ValueError, "Duplicate 2Y"):
            daily.template_rows(sheet)


if __name__ == "__main__":
    unittest.main()
