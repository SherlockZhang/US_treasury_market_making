"""Compatibility entry point for the relocated analysis."""

import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("not_used.analyze_weekly_sign_agreement_next_week_futures", run_name="__main__", alter_sys=True)
else:
    from not_used import analyze_weekly_sign_agreement_next_week_futures as _module
    sys.modules[__name__] = _module
