"""Progress bar of a benchmark run, with the remaining time estimated while it runs.

The cost of an episode is split in three parts, measured in the episodes that already finished:

* setup: reset of the environment, once per episode;
* inference: the decision of the whole team, at each step;
* reading: the rest of the step (sensors of the whole team, simulation, and metrics).

Inference and reading are stored per robot, so they extend to scenarios with other team sizes. The
LiDARs of IR-Sim, which cost more than everything else in the YAMLs that have them, are timed apart
(``sensor_time``), once per scenario: the estimate includes them before their scenarios begin.

Nothing is measured inside the steps: the runner times the setup and all the steps of each episode,
and the metrics already store the decision times. The reading is what is left of the steps.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, NamedTuple, TextIO

import numpy as np

from src.bench.report import BOLD, CLEAR_LINE, CYAN, GREEN, RESET, YELLOW
from src.bench.scenarios import read_world

# Decisions left out of the estimate in the first episode of a scenario: they may compile code.
COMPILING_STEPS = 5


class ScenarioLoad(NamedTuple):
    """What a scenario simulates at each step."""

    robots: int
    sensors: float = 0.0  # seconds IR-Sim takes to read the LiDARs of the whole team


def team_size(path: Path) -> tuple[int, int]:
    """(robots, LiDAR beams of the whole team) of a YAML, without creating the environment."""
    total = beams = 0
    for robot in read_world(path)["robot"]:
        count = int(robot.get("number", 1))
        total += count
        beams += count * sum(int(s.get("number", 0)) for s in robot.get("sensors") or ())
    return total, beams


def sensor_time(sim: Any, repetitions: int = 3) -> float:
    """Seconds IR-Sim takes to read the LiDARs of the team: the slowest of a few readings."""
    slowest = 0.0
    for _ in range(repetitions):
        started = perf_counter()
        for robot in sim.robot_list:
            robot.sensor_step()
        slowest = max(slowest, perf_counter() - started)
    return slowest


class _Stat:
    """Running mean and maximum."""

    __slots__ = ("count", "total", "maximum")

    def __init__(self) -> None:
        self.count, self.total, self.maximum = 0, 0.0, 0.0

    def add(self, value: float) -> None:
        self.count += 1
        self.total += value
        self.maximum = max(self.maximum, value)

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else 0.0


class _Pace:
    """Costs of the finished episodes: per step of the team, or per step of a robot."""

    __slots__ = ("reading", "inference", "steps")

    def __init__(self) -> None:
        self.reading, self.inference, self.steps = _Stat(), _Stat(), _Stat()

    def add(self, reading: float, inference: float, steps: int) -> None:
        self.reading.add(reading)
        self.inference.add(inference)
        self.steps.add(steps)


class TimeEstimator:
    def __init__(
        self,
        loads: list[ScenarioLoad],
        episodes: int,
        max_steps: int,
    ) -> None:
        self.loads = loads
        self.left = [episodes] * len(loads)
        self.max_steps = max_steps
        self._setup = _Stat()
        self._team = [_Pace() for _ in loads]  # of each scenario, per step of the team
        self._robot = _Pace()  # of all of them, per step of a robot, without the LiDARs

    def add(
        self, position: int, steps: int, setup: float, reading: float, inference: float
    ) -> None:
        """Finished episode of the scenario in ``position``; times in seconds, per step of the team
        (``setup``: of the episode)."""
        load = self.loads[position]
        self.left[position] -= 1
        self._setup.add(setup)
        self._team[position].add(reading, inference, steps)
        own = max(0.0, reading - load.sensors)
        self._robot.add(own / load.robots, inference / load.robots, steps)

    def has_episodes(self, position: int) -> bool:
        return self._team[position].steps.count > 0

    def remaining(self) -> tuple[float, float] | None:
        """(expected, maximum) seconds left, or None before the first episode finishes.

        Expected: the mean times, and the mean number of steps of the episodes. Maximum: every
        episode left takes ``max_steps``, with the slowest reading and the slowest inference so far.
        A scenario that already has episodes uses its own values. The others use the times per robot
        and the mean of the steps of the scenarios, with one more that takes ``max_steps``: the ones
        in which a method deadlocks come last, and without it they would never be expected.
        """
        if not self._setup.count:
            return None
        steps = [team.steps.mean for team in self._team if team.steps.count] + [self.max_steps]
        unseen_steps = sum(steps) / len(steps)
        expected = maximum = 0.0
        for load, left, team in zip(self.loads, self.left, self._team):
            if team.steps.count:
                pace, scale, sensors, steps_left = team, 1, 0.0, team.steps.mean
            else:
                pace, scale, sensors = self._robot, load.robots, load.sensors
                steps_left = unseen_steps
            mean = scale * (pace.reading.mean + pace.inference.mean) + sensors
            slowest = scale * (pace.reading.maximum + pace.inference.maximum) + sensors
            expected += left * (self._setup.mean + steps_left * mean)
            maximum += left * (self._setup.maximum + self.max_steps * slowest)
        return expected, maximum


class ProgressBar:
    def __init__(
        self, total: int, stream: TextIO, estimator: TimeEstimator, *, width: int = 24
    ) -> None:
        self.total = total
        self.stream = stream
        self.estimator = estimator
        self.width = width
        self.completed = 0

    def start(self) -> None:
        self._render("starting")

    def advance(
        self, position: int, status: str, setup: float, running: float, decision_times_ms: list[float]
    ) -> None:
        """Finished episode of the scenario in ``position``: seconds of its setup and of its steps."""
        decisions = np.asarray(decision_times_ms) / 1000.0
        steps = len(decisions)
        first = not self.estimator.has_episodes(position)
        usual = decisions[COMPILING_STEPS:] if first and steps > COMPILING_STEPS else decisions
        self.estimator.add(
            position,
            steps=steps,
            setup=setup,
            reading=(running - float(decisions.sum())) / steps,
            inference=float(usual.mean()),
        )
        self.completed += 1
        self._render(status)

    def _render(self, status: str) -> None:
        ratio = self.completed / self.total
        filled = int(self.width * ratio)
        bar = f"{GREEN}{'=' * filled}{RESET}{'-' * (self.width - filled)}"
        remaining = self.estimator.remaining()
        eta = "--"
        if remaining is not None:
            expected, maximum = map(format_duration, remaining)
            eta = f"{expected} (max {maximum})"
        self.stream.write(
            f"\r{BOLD}Benchmark{RESET} [{bar}] {CYAN}{self.completed}/{self.total}{RESET} "
            f"{YELLOW}{ratio:6.1%}{RESET} | ETA {eta} | {status}{CLEAR_LINE}"
        )
        self.stream.flush()

    def finish(self) -> None:
        self.stream.write("\n")
        self.stream.flush()


def format_duration(seconds: float) -> str:
    """42s, 14m 05s, 2h 07m."""
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m {total % 60:02d}s"
    return f"{total // 3600}h {total % 3600 // 60:02d}m"
