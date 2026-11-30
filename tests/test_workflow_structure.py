from contextlib import redirect_stdout
import importlib
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


class WorkflowStructureTests(unittest.TestCase):
    def test_legacy_and_package_imports_share_modules(self):
        names = {
            "backtest_normal_cdf_signal": "run_backtest.backtest_normal_cdf_signal",
            "backtest_ewma_extreme_strategy": "run_backtest.backtest_ewma_extreme_strategy",
            "backtest_kama_extreme_strategy": "run_backtest.backtest_kama_extreme_strategy",
            "search_ewma_kama_rank_sum": "training_model.search_ewma_kama_rank_sum",
            "search_ewma_kama_trading_cost_grid": "training_model.search_ewma_kama_trading_cost_grid",
            "search_2y_cdf_rank_sum": "training_model.search_2y_cdf_rank_sum",
            "search_5y_10y_cdf_rank_sum": "training_model.search_5y_10y_cdf_rank_sum",
            "search_cdf_custom_vol_daily_weekly": "training_model.search_cdf_custom_vol_daily_weekly",
            "rank_search_metrics": "training_model.rank_search_metrics",
        }
        for legacy, current in names.items():
            with self.subTest(module=legacy):
                self.assertIs(importlib.import_module(legacy), importlib.import_module(current))

    def test_data_and_output_paths_remain_at_repository_root(self):
        cdf = importlib.import_module("run_backtest.backtest_normal_cdf_signal")
        ewma = importlib.import_module("run_backtest.backtest_ewma_extreme_strategy")
        kama = importlib.import_module("run_backtest.backtest_kama_extreme_strategy")
        self.assertEqual(cdf.FUTURE_PRICE_CSV, ROOT / "future_price.csv")
        self.assertEqual(cdf.BACKTEST_DATA_FILE, ROOT / "US_future_data.xlsx")
        self.assertEqual(cdf.MARKET_DATA_FILE, ROOT / "market_data.xlsx")
        for output in (cdf.PRESENTATION_OUTPUT_DIR, ewma.OUTPUT_DIR, kama.OUTPUT_DIR):
            self.assertEqual(output, ROOT / "presentation report")

    def test_legacy_and_package_cli_help(self):
        for legacy, current in (
            ("backtest_normal_cdf_signal.py", "run_backtest.backtest_normal_cdf_signal"),
            ("backtest_ewma_extreme_strategy.py", "run_backtest.backtest_ewma_extreme_strategy"),
            ("backtest_kama_extreme_strategy.py", "run_backtest.backtest_kama_extreme_strategy"),
            ("search_ewma_kama_trading_cost_grid.py", "training_model.search_ewma_kama_trading_cost_grid"),
            ("search_cdf_custom_vol_daily_weekly.py", "training_model.search_cdf_custom_vol_daily_weekly"),
        ):
            for arguments in ([legacy, "--help"], ["-m", current, "--help"]):
                with self.subTest(arguments=arguments):
                    result = subprocess.run(
                        [sys.executable, *arguments],
                        cwd=ROOT, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage:", result.stdout)

    def test_training_entry_point_saves_winners_for_each_product(self):
        rank = importlib.import_module("training_model.search_ewma_kama_rank_sum")
        previous = importlib.import_module("training_model.search_ewma_kama_trading_cost_grid")
        parameters = {
            "EWMA": {"n": (5,), "m": (5,)},
            "KAMA": {
                "alpha_fast_n": (2,),
                "alpha_slow_n": (10,),
                "er_lookback_days": (5,),
                "kama_extreme_window_m": (3,),
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            with (
                patch.object(previous, "PARAMETERS", parameters),
                patch.object(rank, "OUTPUT_DIR", output),
                redirect_stdout(StringIO()),
            ):
                rank.main()
            self.assertTrue((output / "parameter_space.csv").is_file())
            for model in ("ewma", "kama"):
                grid = pd.read_csv(output / f"{model}_parameter_grid.csv")
                winners = pd.read_csv(output / f"{model}_best_parameters.csv")
                self.assertEqual(len(grid), 3)
                self.assertEqual(set(winners["instrument"]), set(previous.INSTRUMENTS))
                self.assertTrue(winners["selected_best"].all())

    def test_analysis_legacy_imports_share_relocated_modules(self):
        used = importlib.import_module("analyse_code.analyze_best_four_futures_strategies")
        self.assertIs(importlib.import_module("analyze_best_four_futures_strategies"), used)
        self.assertEqual(used.RESULTS, ROOT / "results")
        for path in (ROOT / "not_used").glob("analyze_*.py"):
            legacy = (
                "component_analysis.analyze_component_portfolio"
                if path.stem == "analyze_component_portfolio"
                else path.stem
            )
            with self.subTest(module=legacy):
                self.assertIs(
                    importlib.import_module(legacy),
                    importlib.import_module(f"not_used.{path.stem}"),
                )

    def test_workflow_imports_do_not_load_unrelated_analysis(self):
        code = """
import importlib
import pkgutil
import sys
for name in ("model_code", "training_model", "run_backtest"):
    package = importlib.import_module(name)
    for module in pkgutil.iter_modules(package.__path__, name + "."):
        importlib.import_module(module.name)
unexpected = [name for name in sys.modules if name == "not_used" or name.startswith("not_used.")]
if unexpected:
    raise SystemExit(f"Workflow imported unrelated analysis: {unexpected}")
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_relocated_analysis_paths_remain_at_original_locations(self):
        cases = {
            "analyze_dbmf_correlation": {
                "INPUT_FILE": ROOT / "DBMF_COMP.csv",
                "OUTPUT_DIR": ROOT / "results",
            },
            "analyze_dbmf_garch_volatility": {
                "INPUT_FILE": ROOT / "DBMF_COMP.csv",
                "OUTPUT_DIR": ROOT / "vol_analysis",
            },
            "analyze_dbmf_monthly_returns": {
                "INPUT_FILE": ROOT / "future_price.csv",
                "OUTPUT_DIR": ROOT / "component_analysis" / "results",
            },
            "analyze_dbmf_sharpe": {
                "INPUT_FILE": ROOT / "bbg_data.xlsx",
                "OUTPUT_DIR": ROOT / "component_analysis" / "results",
            },
            "analyze_future_data": {
                "INPUT_FILE": ROOT / "future_price.csv",
                "OUTPUT_DIR": ROOT / "component_analysis" / "results",
            },
            "analyze_market_data_correlations": {
                "INPUT_FILE": ROOT / "market_data.xlsx",
                "OUTPUT_DIR": ROOT / "results",
                "ROLLING_PLOT_DIR": ROOT / "correlation_figures",
            },
            "analyze_5y_future_yield_correlation": {"OUTPUT_DIR": ROOT / "results"},
            "analyze_weekly_sign_agreement_next_week_futures": {"ROOT": ROOT},
            "analyze_component_portfolio": {
                "OUTPUT_DIR": ROOT / "component_analysis" / "results",
            },
        }
        for name, paths in cases.items():
            module = importlib.import_module(f"not_used.{name}")
            for attribute, expected in paths.items():
                with self.subTest(module=name, attribute=attribute):
                    self.assertEqual(getattr(module, attribute), expected)

    def test_relocated_analysis_cli_help(self):
        for arguments in (
            ["analyze_2y_all_rank_sum_six_models.py", "--help"],
            ["-m", "not_used.analyze_2y_all_rank_sum_six_models", "--help"],
            ["analyze_future_data.py", "--help"],
            ["component_analysis\\analyze_component_portfolio.py", "--help"],
            ["-m", "not_used.analyze_component_portfolio", "--help"],
        ):
            with self.subTest(arguments=arguments):
                result = subprocess.run(
                    [sys.executable, *arguments],
                    cwd=ROOT, capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
