"""Remaining time of a benchmark run, estimated while it runs.

The cost of an episode is split in three parts, measured in the episodes that already finished:

* setup: reset of the environment, once per episode;
* inference: the decision of the whole team, at each step;
* reading: the rest of the step (sensors of the whole team, simulation, and metrics).

Inference and reading are stored per robot, so they extend to scenarios with other team sizes. The
LiDARs of IR-Sim, which cost more than everything else in the YAMLs that have them, are timed apart
(``sensor_time``), once per scenario: the estimate includes them before their scenarios begin.

Nothing is measured inside the steps: the runner reads the clock three times per episode and adds up
the decision times that the metrics already store.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, NamedTuple

import yaml

_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class ScenarioLoad(NamedTuple):
    """What a scenario simulates at each step."""

    robots: int
    sensors: float = 0.0  # seconds IR-Sim takes to read the LiDARs of the whole team


def team_size(path: Path) -> tuple[int, int]:
    """(robots, LiDAR beams of the whole team) of a YAML, without creating the environment."""
    world = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=_Loader)
    robots = world["robot"]
    robots = robots if isinstance(robots, list) else [robots]
    total = beams = 0
    for robot in robots:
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


def format_duration(seconds: float) -> str:
    """42s, 14m 05s, 2h 07m."""
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m {total % 60:02d}s"
    return f"{total // 3600}h {total % 3600 // 60:02d}m"
