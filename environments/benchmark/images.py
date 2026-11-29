import argparse
from pathlib import Path
import re
import sys

# Sets the non-interactive backend BEFORE importing pyplot or irsim
import matplotlib
matplotlib.use("Agg")

import irsim
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCHMARK_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def clean_default_labels_goals_and_lidars(ax) -> None:
    """Removes default labels, the translucent ghost robot at the goal, and the LiDAR beams."""
    # 1. Removes the texts of the axes (such as r0, r1, g0, g1 coming from the YAML)
    for txt in list(ax.texts):
        txt.remove()

    # 2. Removes dashed lines, goal markers, or individual LiDAR rays
    for line in list(ax.lines):
        if (
            line.get_linestyle() == "--"
            or line.get_marker() not in ("None", "", None)
            or (line.get_alpha() is not None and line.get_alpha() < 1.0)
        ):
            line.remove()

    # 3. Removes LineCollections (LiDAR beams)
    for col in list(ax.collections):
        if isinstance(col, LineCollection):
            col.remove()

    # 4. Removes the translucent "ghost robot" (patches with alpha < 1.0)
    for patch in list(ax.patches):
        alpha = patch.get_alpha()
        facecolor = patch.get_facecolor()
        has_rgba_alpha = (
            isinstance(facecolor, (tuple, list, np.ndarray))
            and len(facecolor) == 4
            and 0 < facecolor[3] < 1.0
        )
        if (alpha is not None and alpha < 1.0) or has_rgba_alpha:
            patch.remove()


def create_star_vertices(cx: float, cy: float, outer_radius: float = 0.25) -> np.ndarray:
    """Generates the vertices of a 5-point star at the real scale of the map (radius 0.25)."""
    inner_radius = outer_radius * 0.42
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 10, endpoint=False)
    radii = np.where(np.arange(10) % 2 == 0, outer_radius, inner_radius)
    xs = cx + radii * np.cos(angles)
    ys = cy + radii * np.sin(angles)
    return np.column_stack((xs, ys))


def draw_custom_elements(env, ax) -> None:
    """Draws 'r{n}' above the robot, the star at the goal, and 'g{n}' below the star."""
    robots = getattr(env, "robot_list", []) or []

    if not robots and hasattr(env, "robot") and env.robot is not None:
        robots = [env.robot]

    for idx, robot in enumerate(robots):
        robot_id = getattr(robot, "id", idx)

        # --- 1. Label r{n} near the robot ---
        state = getattr(robot, "state", None)
        if state is not None:
            x = float(state[0, 0]) if getattr(state, "ndim", 1) > 1 else float(state[0])
            y = float(state[1, 0]) if getattr(state, "ndim", 1) > 1 else float(state[1])

            radius = float(getattr(robot, "radius", 0.25) or 0.25)
            offset = radius + 0.08

            # 'r{n}' above the robot
            ax.text(
                x,
                y + offset,
                f"r{robot_id}",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="bottom",
                color="black",
                zorder=10,
            )

        # --- 2. Transparent yellow star (radius 0.25) and label g{n} at the goal position ---
        goal = getattr(robot, "goal", None)
        if goal is not None:
            gx = float(goal[0, 0]) if getattr(goal, "ndim", 1) > 1 else float(goal[0])
            gy = float(goal[1, 0]) if getattr(goal, "ndim", 1) > 1 else float(goal[1])

            star_radius = 0.25
            star_vertices = create_star_vertices(gx, gy, outer_radius=star_radius)
            star_patch = plt.Polygon(
                star_vertices,
                closed=True,
                facecolor="#FFD700",  # Golden yellow
                edgecolor="#B8860B",  # Subtle dark golden outline
                linewidth=0.8,
                alpha=0.45,           # Transparent
                zorder=8,
            )
            ax.add_patch(star_patch)

            # 'g{n}' below the goal star
            goal_offset = star_radius + 0.08
            ax.text(
                gx,
                gy - goal_offset,
                f"g{robot_id}",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="top",
                color="black",
                zorder=10,
            )


def resolve_output_filename(yaml_stem: str, folder_name: str) -> str:
    """Defines the final file name:
    - In cenario1, 'env1' becomes 'cenario1.png' and the others keep the YAML name
    - In the other scenarios, 'H_env{something}' becomes 'cenario{something}.png'
    - The others keep the original name
    """
    if folder_name == "cenario1":
        return "cenario1.png" if yaml_stem == "env1" else f"{yaml_stem}.png"

    match = re.fullmatch(r"H_env(.+)", yaml_stem)
    if match:
        return f"cenario{match.group(1)}.png"

    return f"{yaml_stem}.png"


def run_scenario(environment_path: Path, simulate: bool = False) -> None:
    folder_name = environment_path.parent.name

    match = re.search(r"\d+", folder_name)
    scenario_num = match.group(0) if match else folder_name

    output_dir = ROOT_DIR / "results" / "cenarios" / f"cenario{scenario_num}"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_filename = resolve_output_filename(environment_path.stem, folder_name)
    screenshot_path = output_dir / output_filename

    env = irsim.make(str(environment_path), display=False)
    try:
        robots = getattr(env, "robot_list", []) or (
            [env.robot] if hasattr(env, "robot") and env.robot is not None else []
        )
        for robot in robots:
            # Turns off goal, default text, and sensors in the properties of the robot
            for attr in ("show_goal", "show_text", "show_goal_text", "show_traj"):
                if hasattr(robot, attr):
                    setattr(robot, attr, False)

            if hasattr(robot, "plot_attr") and isinstance(robot.plot_attr, dict):
                robot.plot_attr["show_goal"] = False
                robot.plot_attr["show_text"] = False
                robot.plot_attr["show_sensor"] = False
                robot.plot_attr["goal_alpha"] = 0.0

            sensors = getattr(robot, "sensors", None) or getattr(robot, "lidar", None) or []
            if not isinstance(sensors, (list, tuple)):
                sensors = [sensors]
            for sensor in sensors:
                if hasattr(sensor, "plot"):
                    sensor.plot = False
                if hasattr(sensor, "show"):
                    sensor.show = False

        env.render(0.0)

        env_plot = getattr(env, "_env_plot", None)
        fig = getattr(env_plot, "fig", None) or plt.gcf()
        ax = getattr(env_plot, "ax", None) or plt.gca()

        clean_default_labels_goals_and_lidars(ax)
        draw_custom_elements(env, ax)

        # Sets the size of the X and Y axis labels and of the numbers (ticks) to 16 pt
        ax.set_xlabel(ax.get_xlabel() or "x [m]", fontsize=16)
        ax.set_ylabel(ax.get_ylabel() or "y [m]", fontsize=16)
        ax.tick_params(axis="both", which="major", labelsize=16)

        fig.savefig(screenshot_path, dpi=300, bbox_inches="tight")
        print(f"[{folder_name}] Screenshot saved to: {screenshot_path}")

        if simulate:
            for _ in range(1000):
                env.step()
                env.render(0.0)
                if env.done():
                    break
    finally:
        env.end()
        plt.close("all")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render images of every benchmark scenario in IR-Sim in headless mode."
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Also run the 1000 simulation steps after saving the initial image.",
    )
    args = parser.parse_args()

    scenario_dirs = sorted(
        [d for d in BENCHMARK_DIR.glob("cenario*") if d.is_dir()],
        key=lambda d: int(re.search(r"\d+", d.name).group(0))
        if re.search(r"\d+", d.name)
        else -1,
    )

    if not scenario_dirs:
        print(f"No 'cenario*' folder found in {BENCHMARK_DIR}")
        return

    for scenario_dir in scenario_dirs:
        yaml_files = sorted(scenario_dir.glob("*.yaml"))

        if not yaml_files:
            print(f"Warning: no .yaml file found in {scenario_dir}")
            continue

        for yaml_path in yaml_files:
            run_scenario(yaml_path, simulate=args.simulate)


if __name__ == "__main__":
    main()