"""Compatibility entry point for the KAMA backtest."""

import sys

from run_backtest import backtest_kama_extreme_strategy as _module

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
