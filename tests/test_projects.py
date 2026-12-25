"""Command line of the test projects. From the root: python -m unittest tests.test_projects"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import runpy
import unittest
from unittest import mock

from src.bench.methods import ROOT_DIR
from src.world_utils import add_environment_arguments, selected_world_path

ENVIRONMENTS = ROOT_DIR / "environments"


class ScenarioOptionTests(unittest.TestCase):
    def path(self, *argv: str, **defaults) -> Path:
        parser = argparse.ArgumentParser()
        add_environment_arguments(parser, **defaults)
        return selected_world_path(parser.parse_args(argv))

    def test_names_and_paths(self) -> None:
        # Regression: --benchmark only accepted a fixed list, without the newer scenarios.
        benchmark = ENVIRONMENTS / "benchmark"
        cases = {
            ("--benchmark", "env1"): benchmark / "cenario1" / "env1.yaml",
            ("--benchmark", "PICK_env6_medium"): benchmark / "cenario6" / "PICK_env6_medium.yaml",
            ("--world", "world_ro"): benchmark / "worlds" / "world_ro.yaml",
            ("--path", "environments/benchmark/cenario2/SO_env2.yaml"): (
                benchmark / "cenario2" / "SO_env2.yaml"
            ),
            (): benchmark / "cenario3" / "NH_env3.yaml",
        }
        for argv, expected in cases.items():
            self.assertEqual(self.path(*argv, default_world="NH_env3"), expected)
        with self.assertRaises(FileNotFoundError):
            self.path("--benchmark", "missing")

    def test_test_scenarios(self) -> None:
        folder = ENVIRONMENTS / "teste" / "homo" / "circular"
        defaults = {"num_robots": 100, "kinematics": "non_holonomic", "wide": True}
        wide = folder / "non_holonomic" / "objects" / "none" / "homo_env_100_wide.yaml"
        self.assertEqual(self.path(**defaults), wide)
        self.assertEqual(self.path("--congested", **defaults), wide.with_name("homo_env_100.yaml"))
        # Any option of the test scenarios replaces the default world.
        self.assertEqual(
            self.path("-n", "2", "--kinematics", "holonomic", default_world="NH_env3"),
            folder / "holonomic" / "objects" / "none" / "homo_env_2.yaml",
        )
        with self.assertRaisesRegex(ValueError, "Cannot combine"):
            self.path("--benchmark", "env1", "-n", "2")


class EntryTests(unittest.TestCase):
    def run_entry(self, entry: Path, *argv: str) -> None:
        shown = io.StringIO()
        options = [str(entry), "--no-render", "--max-steps", "1", *argv]
        with (
            mock.patch("sys.argv", options),
            redirect_stdout(shown),
            redirect_stderr(io.StringIO()),
        ):
            runpy.run_path(str(entry), run_name="__main__")
        self.assertRegex(shown.getvalue(), r"finished on \w+\.yaml: steps=1, success=False")

    def test_every_project_runs(self) -> None:
        entries = [
            entry
            for entry in sorted((ROOT_DIR / "projects").glob("*/entry.py"))
            if "planner_main" in entry.read_text(encoding="utf-8")
        ]
        self.assertGreater(len(entries), 10)
        for entry in entries:
            with self.subTest(project=entry.parent.name):
                self.run_entry(entry)

    def test_every_project_has_a_readme_in_the_index(self) -> None:
        projects = ROOT_DIR / "projects"
        index = (projects / "README.md").read_text(encoding="utf-8")
        for entry in sorted(projects.glob("*/entry.py")):
            with self.subTest(project=entry.parent.name):
                self.assertTrue(entry.with_name("README.md").is_file())
                self.assertIn(f"({entry.parent.name}/README.md)", index)

    def test_mixed_teams_run_as_in_the_benchmark(self) -> None:
        for project in ("ORCA_proj", "NH_ORCA_proj"):  # an omni method and a diff one
            with self.subTest(project=project):
                self.run_entry(ROOT_DIR / "projects" / project / "entry.py", "--benchmark", "C_env1")


if __name__ == "__main__":
    unittest.main()
