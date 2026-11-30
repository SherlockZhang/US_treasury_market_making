"""Compatibility import for the rank-sum metrics."""

import sys

from training_model import rank_search_metrics as _module

sys.modules[__name__] = _module
