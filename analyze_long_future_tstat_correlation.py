"""Compatibility entry point for the relocated analysis."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("not_used.analyze_long_future_tstat_correlation", run_name="__main__", alter_sys=True)
else:
    from not_used import analyze_long_future_tstat_correlation as _module
    sys.modules[__name__] = _module
