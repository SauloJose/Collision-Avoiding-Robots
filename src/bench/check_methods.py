"""Check the registered methods: list ``conf/methods`` and run a few steps of each one.

From the root: python -m src.bench.check_methods [name ...]
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile

from src.bench.benchmark import BenchmarkConfig, BenchmarkRunner
from src.bench.methods import Method, available_methods, get_method

STEPS = 5


def describe(method: Method) -> str:
    kind = "learned" if method.is_learned else "planner"
    lines = [
        f"{method.name} ({method.label})",
        f"  {kind}, {method.kinematics}: {method.file} -> {method.loader or method.class_name}",
    ]
    for title in ("parameters", "calibrated"):
        values = getattr(method, title)
        if values:
            lines.append(f"  {title}: " + ", ".join(f"{k}={v}" for k, v in values.items()))
    if method.checkpoint:
        lines.append(f"  checkpoint: {method.checkpoint}")
    return "\n".join(lines)


def check(method: Method) -> str | None:
    """Runs the method without objects, with noise, and in a mixed team. Returns the error, if any."""
    prefix = "H" if method.holonomic else "NH"
    scenarios = (f"NO_{prefix}_R6_env0", f"{prefix}_env5_high", "C_env1")
    with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
        try:
            BenchmarkRunner(
                BenchmarkConfig(
                    method=method.name,
                    scenarios=scenarios,
                    episodes=1,
                    max_steps=STEPS,
                    goal_tolerance=0.2,
                    output_path=Path(folder) / "check.json",
                )
            ).run()
        except Exception as exc:  # any error of the method is the answer of the check
            return f"{type(exc).__name__}: {exc}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*", metavar="name", help="Methods (default: all).")
    failures = 0
    try:
        methods = [get_method(n) for n in parser.parse_args().methods or available_methods()]
    except ValueError as exc:
        parser.error(str(exc))
    for method in methods:
        print(describe(method), flush=True)
        error = check(method)
        failures += error is not None
        print(f"  {'OK' if error is None else f'FAILED: {error}'}\n", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
