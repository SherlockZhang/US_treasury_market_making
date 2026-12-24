from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from analyse_code import analyze_best_four_futures_strategies as reference
from run_backtest import six_model_report as report
import run_six_models


ROOT = Path(__file__).resolve().parent.parent


class SixModelLauncherTests(unittest.TestCase):
    def test_training_check_allows_rounding_noise_but_rejects_mismatches(self):
        saved = pd.Series({"sharpe_ratio": 1.0, "max_drawdown_pct": -2.0, "calmar_ratio": 0.5})
        actual = saved.to_dict()
        actual["max_drawdown_pct"] -= 1.3e-7
        with patch.object(reference, "statistics", return_value=actual):
            report._check_training("model", pd.DataFrame(), saved)
        actual["max_drawdown_pct"] -= 2e-6
        with patch.object(reference, "statistics", return_value=actual):
            with self.assertRaisesRegex(ValueError, "training max_drawdown_pct.*regenerate"):
                report._check_training("model", pd.DataFrame(), saved)

    def test_cli_runs_six_models_for_each_product(self):
        prices = reference.cdf.load_single_future_prices(include_dbmf=False)
        with tempfile.TemporaryDirectory() as directory:
            for product in ("2Y", "5Y", "10Y"):
                with self.subTest(product=product):
                    output = Path(directory) / product
                    result = subprocess.run(
                        [sys.executable, "run_six_models.py", product, "--output-dir", str(output)],
                        cwd=ROOT, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    summary = pd.read_csv(output / "summary.csv")
                    self.assertEqual(len(summary), 12)
                    self.assertEqual(set(summary["instrument"]), {f"{product} future"})
                    out_of_sample = summary.loc[summary["period"].eq("2026")]
                    self.assertEqual(len(out_of_sample), 6)
                    expected_end = prices[f"{product} future"].loc[
                        reference.TEST_START:reference.TEST_END
                    ].index.max().date().isoformat()
                    self.assertEqual(set(out_of_sample["end_date"]), {expected_end})
                    self.assertIn(expected_end, result.stdout)
                    self.assertEqual(len(list(output.glob("2026_*_daily.csv"))), 6)
                    for model in ("cdf", "ewma", "kama"):
                        self.assertTrue((output / f"{model}_best_parameters.csv").is_file())

    def test_out_of_sample_excludes_prices_after_configured_end(self):
        prices = reference.cdf.load_single_future_prices(include_dbmf=False)
        instrument = "2Y future"
        after_end = reference.TEST_END + pd.Timedelta(days=1)
        prices[instrument] = pd.concat([
            prices[instrument],
            pd.Series([prices[instrument].iloc[-1]], index=[after_end], name=instrument),
        ])
        expected_end = prices[instrument].loc[
            reference.TEST_START:reference.TEST_END
        ].index.max().date().isoformat()
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(reference.cdf, "load_single_future_prices", return_value=prices),
                patch.object(report, "save_plots"),
                redirect_stdout(StringIO()) as output,
            ):
                run_six_models.run("2Y", Path(directory))
            summary = pd.read_csv(Path(directory) / "summary.csv")
            dates = summary.loc[summary["period"].eq("2026"), "end_date"]
            self.assertEqual(set(dates), {expected_end})
            self.assertIn(expected_end, output.getvalue())

    def test_custom_trend_source_uses_fixed_components(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(report, "save_plots"), redirect_stdout(StringIO()):
                run_six_models.run("2Y", Path(directory), trend_source="custom")
            summary = pd.read_csv(Path(directory) / "summary.csv")
            self.assertEqual(len(summary), 12)
            trends = summary.loc[summary["strategy"].isin(["EWMA", "KAMA"])]
            self.assertEqual(len(trends), 4)
            self.assertTrue(trends["parameters"].str.contains("position size=1").all())
            for model in ("ewma", "kama"):
                table = pd.read_csv(Path(directory) / f"{model}_best_parameters.csv")
                self.assertEqual(set(table["selection_source"]), {"user specified"})

    def test_unknown_trend_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "trend_source must be one of"):
            run_six_models.run("2Y", Path("unused"), trend_source="grid")

    def test_missing_out_of_sample_prices_fails_before_writing(self):
        index = pd.to_datetime(["2025-12-30", "2025-12-31"])
        prices = {"2Y future": pd.Series([100.0, 101.0], index=index, name="2Y future")}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results"
            with patch.object(reference.cdf, "load_single_future_prices", return_value=prices):
                with self.assertRaisesRegex(ValueError, "No 2Y future prices"):
                    run_six_models.run("2Y", output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
