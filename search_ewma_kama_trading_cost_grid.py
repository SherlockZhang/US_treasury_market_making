"""Compatibility entry point for the EWMA/KAMA cost-adjusted search."""

import sys

from training_model import search_ewma_kama_trading_cost_grid as _module

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
