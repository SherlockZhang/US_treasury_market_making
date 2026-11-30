"""Compatibility entry point for the CDF volatility grid search."""

import sys

from training_model import search_cdf_custom_vol_daily_weekly as _module

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
