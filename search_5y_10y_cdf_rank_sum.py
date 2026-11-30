"""Compatibility entry point for the 5Y/10Y CDF rank-sum search."""

import sys

from training_model import search_5y_10y_cdf_rank_sum as _module

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
