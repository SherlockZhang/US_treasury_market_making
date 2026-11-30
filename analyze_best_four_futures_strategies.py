"""Compatibility entry point for the four-futures analysis."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("analyse_code.analyze_best_four_futures_strategies", run_name="__main__", alter_sys=True)
else:
    from analyse_code import analyze_best_four_futures_strategies as _module
    sys.modules[__name__] = _module
