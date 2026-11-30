"""Compatibility entry point for the component portfolio analysis."""

from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    runpy.run_module("not_used.analyze_component_portfolio", run_name="__main__", alter_sys=True)
else:
    from not_used import analyze_component_portfolio as _module
    sys.modules[__name__] = _module
