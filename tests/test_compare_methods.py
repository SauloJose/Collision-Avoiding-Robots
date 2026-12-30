"""Tests of the paired comparison. From the root: python -m unittest tests.test_compare_methods"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from src.bench import compare_methods
from src.bench.compare_methods import compare, holm, mcnemar_p, wilson_interval


def episode(seed: int, success: bool, time: float = 5.0) -> dict:
    return {
        "seed": seed,
        "success": success,
        "mean_arrival_time": time,
        "min_clearance": 0.1,
        "individual_success_rate": 1.0 if success else 0.5,
    }


def by_key(episodes: list[dict], scenario: str = "s") -> dict:
    return {(scenario, e["seed"]): e for e in episodes}


class StatisticsTests(unittest.TestCase):
    def test_mcnemar_is_the_exact_binomial_test(self) -> None:
        self.assertEqual(mcnemar_p(0, 0), 1.0)
        self.assertEqual(mcnemar_p(4, 4), 1.0)
        self.assertAlmostEqual(mcnemar_p(0, 5), 0.0625)
        self.assertAlmostEqual(mcnemar_p(6, 0), 0.03125)
        self.assertAlmostEqual(mcnemar_p(2, 8), mcnemar_p(8, 2))

    def test_wilson_keeps_a_width_at_the_extremes(self) -> None:
        for k, expected in ((0, (0.0, 0.037)), (50, (0.404, 0.596)), (100, (0.963, 1.0))):
            for value, limit in zip(wilson_interval(k, 100), expected):
                self.assertAlmostEqual(value, limit, places=3)

    def test_holm_keeps_the_order_and_never_decreases(self) -> None:
        for value, expected in zip(holm([0.04, 0.01, 0.03]), (0.06, 0.03, 0.06)):
            self.assertAlmostEqual(value, expected)
        self.assertEqual(holm([0.9, 0.8]), [1.0, 1.0])


class ComparisonTests(unittest.TestCase):
    def test_only_the_same_scenario_and_seed_are_paired(self) -> None:
        a = by_key([episode(s, True) for s in range(4)]) | by_key([episode(0, True)], "other")
        b = by_key([episode(s, s != 3) for s in range(2, 6)])
        (result,) = compare(a, b)
        self.assertEqual((result.scenario, result.pairs), ("s", 2))
        self.assertEqual((result.successes, result.only_a, result.only_b), ((2, 1), 1, 0))
        self.assertEqual(compare(a, b, ["other"]), [])

    def test_the_time_uses_only_the_episodes_both_solved(self) -> None:
        a = by_key([episode(s, True, 5.0 + 0.1 * s) for s in range(10)])
        b = by_key([episode(s, s < 8, 4.0 if s < 8 else 50.0) for s in range(10)])
        (result,) = compare(a, b)
        time = result.metrics["mean_arrival_time"]
        self.assertEqual(time.pairs, 8)
        self.assertAlmostEqual(time.mean, 1.35)
        self.assertLess(time.interval[0], time.mean)
        self.assertGreater(time.interval[1], time.mean)
        self.assertAlmostEqual(time.p, 2 / 2**8)  # exact: all the differences have the same sign
        self.assertIsNone(result.metrics["min_clearance"].p)  # no difference to test


class CommandLineTests(unittest.TestCase):
    def run_main(self, runs: list[tuple[dict, list[dict]]]) -> str:
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for i, (config, episodes) in enumerate(runs):
                paths.append(Path(folder) / f"{i}.json")
                data = {"config": config, "scenarios": {"s": {"episode_results": episodes}}}
                paths[-1].write_text(json.dumps(data), encoding="utf-8")
            out = io.StringIO()
            with mock.patch("sys.argv", ["compare_methods", *map(str, paths)]), redirect_stdout(out):
                self.assertEqual(compare_methods.main(), 0)
            return out.getvalue()

    def test_table_and_warning(self) -> None:
        good, bad = ([episode(s, ok) for s in range(6)] for ok in (True, False))
        same = self.run_main([({"start_jitter": 0.05}, good), ({"start_jitter": 0.05}, bad)])
        self.assertIn("only A: 6, only B: 0, McNemar p = 0.031", same)
        self.assertNotIn("WARNING", same)
        self.assertIn(
            "WARNING: the runs differ in start_jitter",
            self.run_main([({"start_jitter": 0.05}, good), ({"start_jitter": 0.0}, bad)]),
        )

    def test_nothing_in_common_is_an_error(self) -> None:
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()) as error:
            self.run_main([({}, [episode(0, True)]), ({}, [episode(1, True)])])
        self.assertIn("no episode with the same scenario and seed", error.getvalue())


if __name__ == "__main__":
    unittest.main()
