"""Compatibility entry point for the normal-CDF backtest."""

import sys

from run_backtest import backtest_normal_cdf_signal as _module

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
