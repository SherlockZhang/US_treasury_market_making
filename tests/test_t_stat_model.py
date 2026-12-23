import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
import os
import shutil
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from signal_generator.t_stat_model import generate_position_signals, load_default_config
from run_backtest import backtest_normal_cdf_signal as cdf
from signal_generator import run_t_stat_model as runner
from signal_generator.run_t_stat_model import load_prices


ROOT = Path(__file__).resolve().parent.parent


class FakeElement:
    def __init__(self, value):
        self.value = value

    def hasElement(self, name, excludeNullElements=False):
        return name in self.value and (
            not excludeNullElements or self.value[name] is not None
        )

    def getElement(self, name):
        return FakeElement(self.value[name])

    def numValues(self):
        return len(self.value)

    def getValueAsElement(self, index):
        return FakeElement(self.value[index])

    def getElementAsDatetime(self, name):
        return self.value[name]

    def getElementAsFloat(self, name):
        return self.value[name]

    def __str__(self):
        return str(self.value)


class FakeEvent:
    def __init__(self, event_type, messages):
        self.event_type = event_type
        self.messages = messages

    def eventType(self):
        return self.event_type

    def __iter__(self):
        return iter(self.messages)


class BloombergTests(unittest.TestCase):
    def setUp(self):
        self.events = SimpleNamespace(
            RESPONSE=1, PARTIAL_RESPONSE=2, REQUEST_STATUS=3, SESSION_STATUS=4
        )
        self.session = MagicMock()
        self.session.start.return_value = True
        self.session.openService.return_value = True
        self.request = self.session.getService.return_value.createRequest.return_value
        self.api = SimpleNamespace(
            Event=self.events, SessionOptions=MagicMock(), Session=MagicMock(return_value=self.session)
        )
        self.start = date(2020, 1, 1)
        self.end = date(2020, 1, 3)

    def response(self, event_type, observations):
        return FakeEvent(event_type, [FakeElement({"securityData": {"fieldData": observations}})])

    def test_request_tickers_and_partial_responses(self):
        tickers = {
            "2Y": "TU1 COMB Comdty",
            "5Y": "FV1 COMB Comdty",
            "10Y": "TY1 COMB Comdty",
        }
        for product, ticker in tickers.items():
            with self.subTest(product=product):
                self.request.reset_mock()
                self.session.nextEvent.side_effect = [
                    self.response(self.events.PARTIAL_RESPONSE, [{"date": self.start, "PX_LAST": 100.0}]),
                    self.response(self.events.RESPONSE, [{"date": self.end, "PX_LAST": 101.0}]),
                ]
                with patch.dict(sys.modules, {"blpapi": self.api}):
                    actual = runner.load_bloomberg_prices(product, self.start, self.end)
                self.assertEqual(actual.to_dict("records"), [
                    {"date": self.start, "price": 100.0}, {"date": self.end, "price": 101.0}
                ])
                self.request.getElement.assert_any_call("securities")
                self.request.getElement.return_value.appendValue.assert_any_call(ticker)
                self.request.getElement.return_value.appendValue.assert_any_call("PX_LAST")
                self.request.set.assert_any_call("startDate", "20200101")
                self.request.set.assert_any_call("endDate", "20200103")
                self.request.set.assert_any_call("periodicitySelection", "DAILY")
                self.api.SessionOptions.return_value.setServerHost.assert_called_with("localhost")
                self.api.SessionOptions.return_value.setServerPort.assert_called_with(8194)
                self.session.getService.return_value.createRequest.assert_called_with("HistoricalDataRequest")
                self.session.stop.assert_called()

    def test_response_errors_and_missing_data_are_not_silenced(self):
        cases = (
            (FakeEvent(self.events.RESPONSE, [FakeElement({"responseError": "denied"})]), "response error"),
            (FakeEvent(self.events.RESPONSE, [FakeElement({"securityData": {"securityError": "denied"}})]), "security error"),
            (FakeEvent(self.events.RESPONSE, [FakeElement({"securityData": {"fieldExceptions": ["bad field"]}})]), "field error"),
            (self.response(self.events.RESPONSE, [{"date": self.start}]), "incomplete"),
            (self.response(self.events.RESPONSE, []), "no PX_LAST"),
            (FakeEvent(self.events.REQUEST_STATUS, [FakeElement({"error": "failed"})]), "request failed"),
        )
        with patch.dict(sys.modules, {"blpapi": self.api}):
            for event, message in cases:
                with self.subTest(message=message):
                    self.session.reset_mock()
                    self.session.nextEvent.side_effect = [event]
                    with self.assertRaisesRegex((RuntimeError, ValueError), message):
                        runner.load_bloomberg_prices("5Y", self.start, self.end)
                    self.session.stop.assert_called_once()

    def test_timeout_and_missing_sdk_are_explicit(self):
        with patch.dict(sys.modules, {"blpapi": self.api}), patch.object(runner, "monotonic", side_effect=[0, 31]):
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                runner.load_bloomberg_prices("10Y", self.start, self.end)
            self.session.stop.assert_called_once()
        with patch.dict(sys.modules, {"blpapi": None}):
            with self.assertRaisesRegex(ModuleNotFoundError, "Bloomberg requires blpapi"):
                runner.load_bloomberg_prices("10Y", self.start, self.end)

    def test_connection_errors_stop_session(self):
        with patch.dict(sys.modules, {"blpapi": self.api}):
            self.session.start.return_value = False
            with self.assertRaisesRegex(RuntimeError, "Could not start Bloomberg session"):
                runner.load_bloomberg_prices("2Y", self.start, self.end)
            self.session.stop.assert_called_once()
            self.session.reset_mock()
            self.session.start.return_value = True
            self.session.openService.return_value = False
            with self.assertRaisesRegex(RuntimeError, "Could not open Bloomberg"):
                runner.load_bloomberg_prices("2Y", self.start, self.end)
            self.session.stop.assert_called_once()


class TStatModelTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2022-01-03", periods=400)
        returns = 0.0001 + 0.002 * np.sin(np.arange(len(dates)) / 9)
        self.data = pd.DataFrame({"date": dates, "price": 100 * np.cumprod(1 + returns)})

    def test_positions_match_existing_backtest(self):
        for product in ("2Y", "5Y", "10Y"):
            default = load_default_config(product)
            for config in (
                default,
                replace(default, signal_cutoff=0.1, rebalance_threshold_fraction=0.1),
                replace(default, volatility_scaling=False, rebalance_frequency="daily",
                        rebalance_threshold_fraction=0.2, lookback_days=32),
            ):
                with self.subTest(product=product, config=config):
                    actual = generate_position_signals(self.data, product, config)
                    prices = self.data.set_index("date")["price"].rename(f"{product} future")
                    expected = cdf.run_backtest(
                        prices,
                        lookback_days=config.lookback_days,
                        volatility_lookback_days=config.volatility_lookback_days,
                        target_annualized_volatility=config.target_annualized_volatility,
                        position_rounding_increment=config.position_rounding_increment,
                        use_volatility_scaling=config.volatility_scaling,
                        rebalance_frequency=config.rebalance_frequency,
                        position_cap=config.position_cap,
                        signal_cutoff=config.signal_cutoff,
                        position_change_threshold_fraction=config.rebalance_threshold_fraction,
                        signal_mode="rounded",
                    )["position"]
                    pd.testing.assert_series_equal(actual, expected)

    def test_output_range_preserves_history_and_rejects_bad_data(self):
        full = generate_position_signals(self.data, "2Y")
        start, end = self.data["date"].iloc[200], self.data["date"].iloc[250]
        filtered = generate_position_signals(self.data, "2Y", start_date=start, end_date=end)
        pd.testing.assert_series_equal(filtered, full.loc[start:end])
        self.assertTrue(full.iloc[:64].eq(0).all())
        with self.assertRaisesRegex(ValueError, "duplicate dates"):
            generate_position_signals(pd.concat([self.data, self.data.iloc[:1]]), "2Y")
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            generate_position_signals(self.data.assign(price=0), "2Y")
        with self.assertRaisesRegex(ValueError, "start_date"):
            generate_position_signals(self.data, "2Y", start_date=end, end_date=start)
        flat = generate_position_signals(self.data.assign(price=100.0), "2Y")
        self.assertTrue(flat.eq(0).all())

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "product"):
            load_default_config("30Y")
        with self.assertRaisesRegex(ValueError, "lookback_days"):
            replace(load_default_config("2Y"), lookback_days=1)
        with self.assertRaisesRegex(ValueError, "position_cap"):
            replace(load_default_config("2Y"), position_cap=-1)

    def test_runner_accepts_both_csv_layouts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            simple = root / "simple.csv"
            self.data.to_csv(simple, index=False)
            pd.testing.assert_frame_equal(
                load_prices(simple, "5Y"), self.data, check_dtype=False
            )
            multi = root / "multi.csv"
            pd.DataFrame({
                "Date": self.data["date"], "2Y future": self.data["price"],
                "Date.1": self.data["date"], "5Y future": self.data["price"] + 1,
            }).to_csv(multi, index=False)
            loaded = load_prices(multi, "5Y")
            np.testing.assert_array_equal(loaded["price"], self.data["price"] + 1)
            output = root / "positions.csv"
            result = subprocess.run(
                [sys.executable, str(ROOT / "signal_generator" / "run_t_stat_model.py"), "--product", "5Y",
                 "--input", str(simple), "--output", str(output), "--lookback-days", "32",
                 "--start-date", "2023-01-02"],
                cwd=ROOT, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"Loading prices from CSV: {simple}", result.stdout)
            actual = pd.read_csv(output, parse_dates=["date"]).set_index("date")["position"]
            config = replace(load_default_config("5Y"), lookback_days=32)
            expected = generate_position_signals(self.data, "5Y", config, start_date="2023-01-02")
            pd.testing.assert_series_equal(actual, expected, check_freq=False)

    def test_copied_folder_runs_without_repository_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "signal_generator", root / "signal_generator",
                            ignore=shutil.ignore_patterns("__pycache__"))
            prices = root / "prices.csv"
            self.data.to_csv(prices, index=False)
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            for command in (
                [str(root / "signal_generator" / "run_t_stat_model.py")],
                ["-m", "signal_generator.run_t_stat_model"],
            ):
                for product in ("2Y", "5Y", "10Y"):
                    output = root / f"{product}.csv"
                    result = subprocess.run(
                        [sys.executable, *command, "--product", product,
                         "--input", str(prices), "--output", str(output)],
                        cwd=root, env=env, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    actual = pd.read_csv(output, parse_dates=["date"]).set_index("date")["position"]
                    expected = generate_position_signals(self.data, product)
                    pd.testing.assert_series_equal(actual, expected, check_freq=False)

    def test_runner_defaults_to_bloomberg_and_writes_filtered_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "positions.csv"
            args = [
                "run_t_stat_model.py", "--product", "10Y",
                "--data-start-date", "2022-01-03", "--data-end-date", "2023-07-14",
                "--start-date", "2023-01-02", "--output", str(output),
            ]
            stdout = StringIO()
            with patch.object(sys, "argv", args), patch.object(
                runner, "load_bloomberg_prices", return_value=self.data
            ) as load, redirect_stdout(stdout):
                runner.main()
            load.assert_called_once_with("10Y", date(2022, 1, 3), date(2023, 7, 14))
            self.assertIn(
                "Loading prices from Bloomberg: TY1 COMB Comdty (PX_LAST, 2022-01-03 to 2023-07-14)",
                stdout.getvalue(),
            )
            actual = pd.read_csv(output, parse_dates=["date"]).set_index("date")["position"]
            expected = generate_position_signals(self.data, "10Y", start_date="2023-01-02")
            pd.testing.assert_series_equal(actual, expected, check_freq=False)


if __name__ == "__main__":
    unittest.main()
