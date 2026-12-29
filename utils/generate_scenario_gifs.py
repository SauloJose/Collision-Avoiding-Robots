"""Records one GIF per scenario variation, in the style of the ones of the README.

Each GIF is the first episode of the benchmark (seed 0) for that method and scenario: one frame per
simulation step, and the last one held. A GIF that already exists is kept, unless --overwrite.

    python utils/generate_scenario_gifs.py
    python utils/generate_scenario_gifs.py --only H_env3 --output-dir some/folder
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
from PIL import Image

from src.bench.benchmark import DEFAULT_START_JITTER
from src.bench.controllers import create_controller
from src.bench.methods import get_method
from src.bench.perception import PerceptionConfig, PerceptionNoise
from src.bench.scenarios import (
    command_kinematics,
    episode_seeds,
    method_scenarios,
    noise_level_of,
    resolve_scenario,
)
from src.gymnasium_env import IRSimGymEnv

OUTPUT_DIR = ROOT_DIR / "docs" / "results" / "gifs"
# Method that drives each environment; it runs the variations of its kinematics and the mixed ones.
ASSIGNMENTS = {0: "orca", 1: "hpstn", 2: "avocado", 3: "avocado", 4: "avocado", 5: "hpstn"}
LIDAR_STD = {"low": 0.01, "medium": 0.05, "high": 0.15}  # lidar_std_levels of the default run
SIZE_PX, DPI = (560, 448), 56  # the 10 x 8 in figure of IR-Sim
LAST_FRAME_MS = 2500


def _show_lidars(sim, shown: tuple[int, ...]) -> None:
    """Draws only the LiDARs of the robots in ``shown``: all of them would cover the scene."""
    for robot_id, robot in enumerate(sim.robot_list):
        visible = robot_id in shown
        robot.plot_kwargs["show_sensor"] = visible
        for sensor in robot.sensors:
            if not visible:
                sensor.plot_clear()
            elif not sensor.plot_patch_list:  # added after the first drawing (HPSTN)
                sensor.plot(robot.ax, robot.state, **robot.plot_kwargs)


def _capture(env: IRSimGymEnv, title: str, shown: tuple[int, ...]) -> Image.Image:
    _show_lidars(env.sim, shown)
    plot = env.sim._env_plot
    plot.ax.set_title(title)
    plot.fig.set_dpi(DPI)
    plot.fig.set_size_inches(SIZE_PX[0] / DPI, SIZE_PX[1] / DPI)
    canvas = FigureCanvasAgg(plot.fig)
    canvas.draw()
    frame = Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())
    return frame.quantize(128, dither=Image.Dither.NONE)


def generate_gif(method: str, scenario: str, output: Path, max_steps: int) -> str:
    """Records the episode. Returns how it ended, for the log."""
    path = resolve_scenario(scenario)
    seed = episode_seeds(0, scenario, 1)[0]
    env = IRSimGymEnv(
        path,
        render_mode="human",
        render_interval=0.001,
        max_episode_steps=max_steps,
        seed=seed,
        command_kinematics=command_kinematics(method, path),
        start_jitter=DEFAULT_START_JITTER,
        lidar_std=LIDAR_STD.get(noise_level_of(scenario)),
    )
    try:
        dt = float(env.sim.step_time)
        perception = PerceptionNoise(PerceptionConfig.for_scenario(scenario), dt=dt)
        controller = create_controller(
            method, env, {"perception": perception, "arrival_threshold": env.arrival_threshold}
        )
        perception.reset(seed)
        observation, _ = env.reset(seed=seed)
        controller.reset(seed)

        spec, shown = get_method(method), ()
        title = f"{spec.label} — {scenario}   |   "
        if spec.draw_lidar:
            shown = (0, len(env.sim.robot_list) // 2)
            title += "LiDAR: " + ", ".join(f"r{i}" for i in shown) + "   |   "

        frames, collided = [], set()
        low, high = env.action_space.low, env.action_space.high
        for step in range(1, max_steps + 1):
            controller.sense(env.sim)
            commands = np.asarray(controller.act(env.sim, observation), dtype=np.float64)
            observation, _, terminated, truncated, info = env.step(
                np.clip(commands, low, high).astype(np.float32)
            )
            frames.append(_capture(env, f"{title}t = {step * dt:.1f} s", shown))
            collided |= {i for i, hit in enumerate(info["robot_collisions"]) if hit}
            if terminated or truncated:
                break
    finally:
        env.close()

    durations = [round(dt * 1000)] * (len(frames) - 1) + [LAST_FRAME_MS]
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True
    )
    arrived = int(np.sum(info["goal_distances"] <= env.arrival_threshold))
    return (
        f"{step * dt:.1f} s, {'all arrived' if info['is_success'] else 'NOT all arrived'} "
        f"({arrived}/{len(info['goal_distances'])}), robots that collided: {sorted(collided) or 'none'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--only", nargs="+", help="only the scenarios whose name is one of these")
    parser.add_argument("--overwrite", action="store_true", help="replace the GIFs that exist")
    args = parser.parse_args()

    for environment, method in ASSIGNMENTS.items():
        for scenario in method_scenarios(method, (environment,)):
            if args.only and scenario not in args.only:
                continue
            output = args.output_dir / f"{method}_S{environment}_{scenario}.gif"
            if output.exists() and not args.overwrite:
                print(f"[gif] {output.name}: kept, it already exists", flush=True)
                continue
            result = generate_gif(method, scenario, output, args.max_steps)
            size = output.stat().st_size / 1e6
            print(f"[gif] {output.name}: {result}, {size:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
