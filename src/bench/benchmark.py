"""Runs one method on the scenarios of the benchmark and saves its metrics.

``BenchmarkConfig`` is a run: the method, the scenarios, and the options. ``BenchmarkRunner`` has the
loop over scenarios and episodes. The command line that builds them is in ``command_line.py``, and
what the run writes, in ``report.py``:

    python -m src.bench.benchmark --method orca --environment 1
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

from src.bench.controllers import Controller, create_controller, load_policy
from src.bench.methods import DEFAULT_METHOD, ROOT_DIR, PolicySetup, get_method
from src.bench.metrics import MetricCollector, count_violations, summarize_episodes
from src.bench.perception import (
    DEFAULT_LOCALIZATION_STD,
    DEFAULT_POS_STD,
    DEFAULT_VEL_ALPHA,
    PerceptionConfig,
    PerceptionNoise,
)
from src.bench.progress import ProgressBar, ScenarioLoad, TimeEstimator, sensor_time, team_size
from src.bench.report import BenchmarkSummary, export_to_csv
from src.bench.scenarios import (
    NOISE_LEVELS,
    command_kinematics,
    episode_seeds,
    method_scenarios,
    noise_level_of,
    resolve_scenario,
)
from src.gymnasium_env import IRSimGymEnv
from src.onboard_converter import conversion_counts, drive_kinematics

# Maximum displacement (m) of the start of each robot, drawn in each episode. Without it, a
# deterministic method would repeat the same episode N times.
DEFAULT_START_JITTER = 0.05


def _check_number(name: str, value: float | None, *, positive: bool) -> None:
    """A finite number, positive or nonnegative. None (not given) is accepted."""
    if value is not None and not (np.isfinite(value) and (value > 0 or (value == 0 and not positive))):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}.")


def _level_values(
    name: str, values: dict[str, float] | None, base: dict[str, float]
) -> dict[str, float]:
    """Deviation of each noise level: base, replaced by the levels given in values."""
    values = values or {}
    unknown = set(values) - set(NOISE_LEVELS)
    if unknown:
        raise ValueError(f"{name}: unknown levels {sorted(unknown)} (use {', '.join(NOISE_LEVELS)}).")
    for level, std in values.items():
        _check_number(f"{name}[{level}]", std, positive=False)
    merged = {**base, **values}
    return {level: float(merged[level]) for level in NOISE_LEVELS if level in merged}


@dataclass
class BenchmarkConfig:
    """Options of a run. The defaults are the ones of the command line, which reads them here."""

    method: str = DEFAULT_METHOD
    # Names or YAML paths. None: the ones of conf/scenarios.yaml for the method.
    scenarios: tuple[str, ...] | None = None
    episodes: int = 10
    max_steps: int = 500
    seed: int = 0
    goal_tolerance: float = 0.2  # m
    # A freeze: slower than velocity_epsilon (m/s) for more than deadlock_time (s).
    velocity_epsilon: float = 0.01
    deadlock_time: float = 2.0
    contact_tolerance: float = 1e-8  # m
    acceleration_limits: tuple[float, float] | None = None
    render: bool = False
    render_interval: float = 0.05  # s
    checkpoint: str | None = None  # None: the one of the YAML of the method
    controller_options: dict[str, Any] = field(default_factory=dict)
    output_path: Path | None = None  # None: output_dir/BENCHMARK/<method>/
    stop_on_collision: bool = False
    device: str = "cpu"
    show_lidar: bool | None = None  # None: draw_lidar of the YAML of the method
    # Only the scenarios of these environments (cenario<N>), in place of ``scenarios``.
    environments: tuple[int, ...] | None = None
    # Errors of the positions of the others (perception) and of its own (localization), which do
    # not touch the simulation. The deviation (m) comes from the level of the scenario
    # (_low/_medium/_high), or is the same in all of them (perception_pos_std, localization_std).
    perception: bool = True
    perception_pos_std: float | None = None
    perception_vel_alpha: float = DEFAULT_VEL_ALPHA
    start_jitter: float = DEFAULT_START_JITTER
    step_time: float | None = None  # s (--steptime is in ms). None: the one of each scenario YAML
    robot_v_max: float | None = None  # m/s, every robot. None: the one of each scenario YAML
    robot_w_max: float | None = None  # rad/s, the diff robots. None: the one of each scenario YAML
    # Inferences of a learned method discarded before the first episode of each scenario.
    warmup_steps: int = 5
    # Deviation (m) of each noise level. Levels left out keep DEFAULT_POS_STD, the std of the
    # LiDARs of the YAMLs, and DEFAULT_LOCALIZATION_STD.
    perception_level_std: dict[str, float] | None = None
    lidar_level_std: dict[str, float] | None = None
    localization_std: float | None = None
    localization_level_std: dict[str, float] | None = None
    # YAML that set the run (configs/default.yaml or the one of --config); None: none.
    config_file: str | None = None

    def __post_init__(self) -> None:
        method = get_method(self.method)
        self.method = method.name
        self.checkpoint = self.checkpoint or method.checkpoint
        if self.show_lidar is None:
            self.show_lidar = method.draw_lidar
        self._check_values()
        self._check_device()
        self.output_path = self._named_output()  # before the scenarios: it depends on what was given
        self.scenarios = self._chosen_scenarios()

    def _check_values(self) -> None:
        for name in (
            "episodes", "max_steps", "goal_tolerance", "render_interval", "step_time",
            "robot_v_max", "robot_w_max",
        ):  # fmt: skip
            _check_number(name, getattr(self, name), positive=True)
        for name in (
            "seed", "velocity_epsilon", "deadlock_time", "contact_tolerance", "start_jitter",
            "warmup_steps", "perception_pos_std", "localization_std",
        ):  # fmt: skip
            _check_number(name, getattr(self, name), positive=False)
        _check_number("radius_factor", self.controller_options.get("radius_factor"), positive=True)
        PerceptionConfig(vel_alpha=self.perception_vel_alpha)  # checks it
        if self.acceleration_limits is not None:
            if len(self.acceleration_limits) != 2:
                raise ValueError("acceleration_limits must have two values.")
            for limit in self.acceleration_limits:
                _check_number("acceleration_limits", limit, positive=True)
        self.perception_level_std = _level_values(
            "perception_level_std", self.perception_level_std, DEFAULT_POS_STD
        )
        self.localization_level_std = _level_values(
            "localization_level_std", self.localization_level_std, DEFAULT_LOCALIZATION_STD
        )
        if self.lidar_level_std is not None:
            self.lidar_level_std = _level_values("lidar_level_std", self.lidar_level_std, {})

    def _check_device(self) -> None:
        """Fails here, and not in the middle of the run. There is no silent change to the CPU."""
        self.device = str(self.device).strip().lower()
        if self.device == "cpu":
            return
        if not get_method(self.method).is_learned:
            raise ValueError(
                f"--device {self.device} only applies to the DRL methods; '{self.method}' always "
                "runs on the CPU."
            )
        from src.nn.device import resolve_device  # PyTorch, only when the GPU is requested

        resolve_device(self.device)

    def _chosen_scenarios(self) -> tuple[str, ...]:
        if self.environments is not None and self.scenarios is not None:
            raise ValueError("Use --environment or --scenarios, not both.")
        scenarios = self.scenarios
        if scenarios is None:
            scenarios = method_scenarios(self.method, self.environments)
        elif isinstance(scenarios, (str, Path)):
            scenarios = [scenarios]
        if not scenarios:
            raise ValueError("At least one scenario must be selected.")
        return tuple(dict.fromkeys(map(str, scenarios)))  # a repeated one would count twice

    def _named_output(self) -> Path:
        """Path of the JSON, with the method and what sets the run apart in the name of the file.

        So the methods of a run, and a run with other options, do not overwrite each other. A
        relative path starts at the root of the repository.
        """
        tags = "" if self.device == "cpu" else f"_{self.device.replace(':', '')}"
        if self.environments:
            tags += "_env" + "-".join(map(str, self.environments))
        if self.perception_pos_std is not None:
            tags += f"_pstd{self.perception_pos_std:g}"
        if self.localization_std is not None:
            tags += f"_locstd{self.localization_std:g}"
        if not self.perception:
            tags += "_noperc"
        if self.start_jitter != DEFAULT_START_JITTER:
            tags += f"_jit{self.start_jitter:g}"
        if self.step_time is not None:
            tags += f"_steptime{self.step_time * 1000:g}ms"
        if self.robot_v_max is not None:
            tags += f"_vmax{self.robot_v_max:g}"
        if self.robot_w_max is not None:
            tags += f"_wmax{self.robot_w_max:g}"
        if self.output_path is None:
            if self.scenarios is not None:
                tags += "_partial"
            folder = Path("output_dir") / "BENCHMARK" / self.method
            return folder / f"results_{self.method}{tags}.json"
        path = Path(self.output_path).expanduser()
        stem = path.stem
        if f"_{self.method}" not in f"_{stem.lower()}":
            stem += f"_{self.method}"
        if tags not in stem.lower():
            stem += tags
        return path.with_name(f"{stem}{path.suffix or '.json'}")

    def perception_config(self, scenario: str) -> PerceptionConfig:
        """Deviations of the noise of a scenario."""
        if not self.perception:
            return PerceptionConfig()
        return PerceptionConfig.for_scenario(
            scenario,
            pos_std=self.perception_pos_std,
            vel_alpha=self.perception_vel_alpha,
            level_std=self.perception_level_std,
            localization_std=self.localization_std,
            localization_level_std=self.localization_level_std,
        )


@contextmanager
def _quiet() -> Iterator[None]:
    """Hides what IR-Sim and the methods print, which would break the progress bar."""
    with open(os.devnull, "w", encoding="utf-8") as nothing:
        with redirect_stdout(nothing), redirect_stderr(nothing):
            yield


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        # Network and observation of a learned method: loaded once per run.
        self._setup: PolicySetup | None = None

    def run(self) -> BenchmarkSummary:
        """Runs every scenario and writes the JSON and the CSVs."""
        config = self.config
        output = ROOT_DIR / config.output_path  # an absolute path replaces ROOT_DIR
        started = perf_counter()
        # What is finished stays in this file: an interrupted run does not lose it.
        partial = output.with_name(f"{output.stem}.incomplete.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        scenarios: dict[str, dict[str, Any]] = {}
        progress = ProgressBar(
            len(config.scenarios) * config.episodes, sys.stderr, self._time_estimator()
        )
        progress.start()
        try:
            with _quiet():
                self._setup = load_policy(config.method, self._controller_options())
                for position, scenario in enumerate(config.scenarios):
                    scenarios[scenario] = self._run_scenario(scenario, position, progress)
                    summary = self._summary(scenarios, perf_counter() - started)
                    partial.write_text(summary.to_json() + "\n", encoding="utf-8")
                output.write_text(summary.to_json() + "\n", encoding="utf-8")
                export_to_csv(summary, output)
                partial.unlink()
            return summary
        finally:
            progress.finish()

    def _controller_options(self) -> dict[str, Any]:
        config = self.config
        return {
            **config.controller_options,
            "checkpoint": config.checkpoint,
            "arrival_threshold": config.goal_tolerance,
            "device": config.device,
        }

    def _summary(self, scenarios: dict[str, dict[str, Any]], total_time: float) -> BenchmarkSummary:
        """The configuration goes along with the results, with the values that depend on it."""
        config, method = self.config, get_method(self.config.method)
        noises = {scenario: config.perception_config(scenario) for scenario in config.scenarios}
        return BenchmarkSummary(
            method=config.method,
            config={
                **asdict(config),
                "planner_parameters": dict(method.parameters),
                "planner_calibration": dict(method.calibrated),
                "perception_pos_std_by_scenario": {s: n.pos_std for s, n in noises.items()},
                "localization_std_by_scenario": {s: n.localization_std for s, n in noises.items()},
            },
            scenarios=scenarios,
            total_time=total_time,
        )

    # ---------- remaining time ----------
    def _time_estimator(self) -> TimeEstimator:
        """Reads the size of every team, and times the LiDARs of the scenarios that have them."""
        loads: list[ScenarioLoad] = []
        for scenario in self.config.scenarios:
            try:
                path = resolve_scenario(scenario)
            except FileNotFoundError:  # reported when its turn comes
                loads.append(ScenarioLoad(0))
                continue
            robots, beams = team_size(path)
            loads.append(ScenarioLoad(robots, self._sensor_time(path) if beams else 0.0))
        return TimeEstimator(loads, self.config.episodes, self.config.max_steps)

    @staticmethod
    def _sensor_time(path: Path) -> float:
        with _quiet():
            env = IRSimGymEnv(path)
            try:
                return sensor_time(env.sim)
            finally:
                env.close()

    # ---------- scenario ----------
    def _run_scenario(self, scenario: str, position: int, progress: ProgressBar) -> dict[str, Any]:
        """Runs the episodes of a scenario. Returns its data in the summary."""
        config = self.config
        path = resolve_scenario(scenario)
        kinematics = command_kinematics(config.method, path)
        seeds = episode_seeds(config.seed, scenario, config.episodes)
        env = self._make_env(path, scenario, kinematics, seeds[0])
        try:
            perception = PerceptionNoise(
                config.perception_config(scenario), dt=float(env.sim.step_time)
            )
            controller = create_controller(
                config.method,
                env,
                {**self._controller_options(), "perception": perception, "setup": self._setup},
            )
            if self._setup is not None:
                self._warm_up(env, controller, seeds[0])
            robots = [drive_kinematics(robot) for robot in env.sim.robot_list]
            episodes, converted, reduced = [], 0, 0
            for number, seed in enumerate(seeds, start=1):
                collector, setup, running = self._run_episode(env, controller, perception, seed)
                episodes.append(collector.finish(scenario, seed))
                conversions = conversion_counts(env.sim)
                converted, reduced = converted + conversions[0], reduced + conversions[1]
                progress.advance(
                    position, f"{scenario} ep {number}", setup, running, collector.decision_times_ms
                )
        finally:
            env.close()

        data = summarize_episodes(episodes)
        data["robot_kinematics"] = robots  # the ones of the YAML, with or without a converter
        if kinematics is not None:
            native = [i for i, kind in enumerate(robots) if kind == kinematics]
            violations, decisions = count_violations(data, native)
            data["kinematic_adapter"] = True
            data["adapter_saturation_rate"] = reduced / converted if converted else 0.0
            data["kinematic_violation_rate_native"] = violations / decisions if decisions else None
        return data

    def _make_env(
        self, path: Path, scenario: str, kinematics: str | None, seed: int
    ) -> IRSimGymEnv:
        config = self.config
        return IRSimGymEnv(
            path,
            render_mode="human" if config.render else None,
            render_interval=config.render_interval,
            max_episode_steps=config.max_steps,
            arrival_threshold=config.goal_tolerance,
            seed=seed,
            stop_on_collision=config.stop_on_collision,
            command_kinematics=kinematics,
            start_jitter=config.start_jitter,
            step_time=config.step_time,
            lidar_std=(config.lidar_level_std or {}).get(noise_level_of(scenario)),
            show_lidar=config.show_lidar,
            robot_v_max=config.robot_v_max,
            robot_w_max=config.robot_w_max,
        )

    def _warm_up(self, env: IRSimGymEnv, controller: Controller, seed: int) -> None:
        """First inferences of a network, slower than the others: discarded, outside the measures.

        They come before the first episode, which restores every state that they change.
        """
        observation, _ = env.reset(seed=seed)
        controller.reset(seed)
        for _ in range(self.config.warmup_steps):
            controller.act(env.sim, observation)
        self._wait_for_device()

    def _run_episode(
        self, env: IRSimGymEnv, controller: Controller, perception: PerceptionNoise, seed: int
    ) -> tuple[MetricCollector, float, float]:
        """One episode: what was measured, and the seconds of its setup and of its steps."""
        config = self.config
        started = perf_counter()
        perception.reset(seed)
        observation, _ = env.reset(seed=seed)
        controller.reset(seed)
        dt = float(env.sim.step_time)
        collector = MetricCollector(
            env.sim,
            dt=dt,
            max_steps=config.max_steps,
            goal_tolerance=config.goal_tolerance,
            velocity_epsilon=config.velocity_epsilon,
            deadlock_time=config.deadlock_time,
            contact_tolerance=config.contact_tolerance,
            acceleration_limits=config.acceleration_limits,
        )
        low, high = env.action_space.low, env.action_space.high
        ready = perf_counter()
        for step in range(1, config.max_steps + 1):
            controller.sense(env.sim)  # the simulation of the sensor is not decision time
            self._wait_for_device()
            asked = perf_counter()
            commands = np.asarray(controller.act(env.sim, observation), dtype=np.float64)
            self._wait_for_device()
            collector.decision_times_ms.append((perf_counter() - asked) * 1000.0)
            collector.record_commands(commands)  # as asked for, before the limits of the robots
            observation, _, terminated, truncated, _ = env.step(
                np.clip(commands, low, high).astype(np.float32)
            )
            collector.record_step(step * dt)
            if terminated or truncated:
                break
        return collector, ready - started, perf_counter() - ready

    def _wait_for_device(self) -> None:
        """The calls to a GPU return before it finishes, and the clock would stop too early."""
        if self.config.device != "cpu":
            import torch

            torch.cuda.synchronize(torch.device(self.config.device))


if __name__ == "__main__":
    from src.bench.command_line import main

    main()
