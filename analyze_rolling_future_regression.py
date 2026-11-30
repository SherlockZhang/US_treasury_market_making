"""Compatibility entry point for the relocated analysis."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("not_used.analyze_rolling_future_regression", run_name="__main__", alter_sys=True)
else:
    from not_used import analyze_rolling_future_regression as _module
    sys.modules[__name__] = _module
