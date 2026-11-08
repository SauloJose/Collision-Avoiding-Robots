"""Reusable benchmark runner for IR-Sim environments and navigation methods."""

__all__ = ["BenchmarkConfig", "BenchmarkRunner", "BenchmarkSummary"]


def __getattr__(name: str):
    if name in __all__:
        from .benchmark import BenchmarkConfig, BenchmarkRunner, BenchmarkSummary

        return {
            "BenchmarkConfig": BenchmarkConfig,
            "BenchmarkRunner": BenchmarkRunner,
            "BenchmarkSummary": BenchmarkSummary,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
