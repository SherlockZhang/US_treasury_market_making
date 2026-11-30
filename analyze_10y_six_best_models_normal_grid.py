"""Compatibility entry point for the relocated analysis."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("not_used.analyze_10y_six_best_models_normal_grid", run_name="__main__", alter_sys=True)
else:
    from not_used import analyze_10y_six_best_models_normal_grid as _module
    sys.modules[__name__] = _module
