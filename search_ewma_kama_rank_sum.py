"""Compatibility entry point for the EWMA/KAMA rank-sum search."""

import sys

from training_model import search_ewma_kama_rank_sum as _module

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
