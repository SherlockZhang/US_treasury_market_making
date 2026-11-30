"""Compatibility entry point for the relocated analysis."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("not_used.analyze_5y_10y_best_four_gross_win_filtered", run_name="__main__", alter_sys=True)
else:
    from not_used import analyze_5y_10y_best_four_gross_win_filtered as _module
    sys.modules[__name__] = _module
