"""Compatibility entry point for the relocated analysis."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("not_used.analyze_best_scaled_cdf_futures_strategies", run_name="__main__", alter_sys=True)
else:
    from not_used import analyze_best_scaled_cdf_futures_strategies as _module
    sys.modules[__name__] = _module
