import csv
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import update_future_prices as updater
from signal_generator.run_t_stat_model import load_prices


class UpdateFuturePricesTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "future_price.csv"
        self.original = (
            "\ufeffDate,5Y future,,Date,2Y future,,Date ,10Y future,,note\r\n"
            "1/1/2016,90,,1/1/2016,91,,1/1/2016,92,,keep\r\n"
            "1/2/2016,93,,1/2/2016,94,,1/2/2016,95,,\r\n"
            ",,,,,,,,,\r\n"
        ).encode("utf-8")
        self.path.write_bytes(self.original)
        self.start = date(2025, 1, 2)
        self.end = date(2025, 1, 6)
        self.data = {
            "2Y": pd.DataFrame({"date": ["2025-01-06", "2025-01-02"], "price": [102.5, 101.5]}),
            "5Y": pd.DataFrame({"date": ["2025-01-03"], "price": [105.0]}),
            "10Y": pd.DataFrame({"date": ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-05"],
                                 "price": [110.0, 111.0, 112.0, 111.5]}),
        }

    def test_replaces_all_products_preserving_layout_and_independent_dates(self):
        with patch.object(updater, "load_bloomberg_prices", side_effect=lambda product, start, end: self.data[product]) as fetch:
            updater.update_prices(self.path, self.start, self.end)
        self.assertEqual(fetch.call_count, 3)
        for call in fetch.call_args_list:
            self.assertEqual(call.args[1:], (self.start, self.end))
        content = self.path.read_bytes()
        self.assertTrue(content.startswith(b"\xef\xbb\xbf"))
        self.assertEqual(content.count(b"\r\n"), content.count(b"\n"))
        with self.path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.reader(file))
        self.assertEqual(rows[0], ["Date", "5Y future", "", "Date", "2Y future", "", "Date ", "10Y future", "", "note"])
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[1], ["1/3/2025", "105.0", "", "1/2/2025", "101.5", "",
                                   "1/2/2025", "110.0", "", "keep"])
        self.assertEqual(rows[2][0:2], ["", ""])
        self.assertEqual(rows[2][3:5], ["1/6/2025", "102.5"])
        self.assertEqual(rows[4][6:8], ["1/6/2025", "112.0"])
        for product, expected in self.data.items():
            actual = load_prices(self.path, product)
            self.assertEqual(len(actual), len(expected))
            self.assertTrue(actual["date"].is_monotonic_increasing)

    def test_failure_leaves_original_file_unchanged(self):
        cases = [
            RuntimeError("Bloomberg failed"),
            pd.DataFrame({"date": ["2025-01-07"], "price": [1.0]}),
            pd.DataFrame({"date": ["2025-01-02"], "price": [float("nan")]}),
        ]
        for last in cases:
            with self.subTest(last=type(last)), patch.object(
                updater, "load_bloomberg_prices", side_effect=[self.data["2Y"], self.data["5Y"], last]
            ):
                with self.assertRaises((RuntimeError, ValueError)):
                    updater.update_prices(self.path, self.start, self.end)
            self.assertEqual(self.path.read_bytes(), self.original)

    def test_rejects_bad_range_and_invalid_header_before_fetch(self):
        with patch.object(updater, "load_bloomberg_prices") as fetch:
            with self.assertRaisesRegex(ValueError, "Start date"):
                updater.update_prices(self.path, self.end, self.start)
            self.path.write_text("Date,5Y future\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "2Y future"):
                updater.update_prices(self.path, self.start, self.end)
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
