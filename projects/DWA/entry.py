"""Entrypoint and CLI runner for the DWA controller."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dwa import DWA
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy
from src.world_utils import add_environment_arguments, selected_world_path


def make_argument_parser(
    description: str = "Run DWA differential-drive navigation simulation in IR-Sim.",
    *,
    render_default: bool = True,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)

    add_environment_arguments(
        parser,
        default_num_robots=50,
        default_kinematics="non_holonomic",
        default_wide=False,
    )

    # --- Parâmetros de Simulação ---
    sim_group = parser.add_argument_group("Simulation settings")
    sim_group.add_argument("--max-steps", type=int, default=2000)
    sim_group.add_argument("--seed", type=int, default=0)
    render_group = sim_group.add_mutually_exclusive_group()
    render_group.add_argument("--render", dest="render", action="store_true")
    render_group.add_argument("--no-render", dest="render", action="store_false")
    parser.set_defaults(render=render_default)
    sim_group.add_argument("--render-interval", type=float, default=0.05)
    sim_group.add_argument("--arrival-threshold", type=float, default=0.5)

    # --- Parâmetros Específicos do DWA ---
    dwa_group = parser.add_argument_group("DWA specific parameters")
    traj_group = dwa_group.add_mutually_exclusive_group()
    traj_group.add_argument("--show-predicted-trajectory", dest="show_predicted_trajectory", action="store_true")
    traj_group.add_argument("--no-show-predicted-trajectory", dest="show_predicted_trajectory", action="store_false")
    parser.set_defaults(show_predicted_trajectory=True)

    return parser


def run_dwa(args: argparse.Namespace) -> None:
    environment_path = selected_world_path(
        args,
        default_world="NH_env4",
        default_use_teste=False,
        default_num_robots=50,
        default_kinematics="non_holonomic",
        default_wide=False,
    )
    print(f"Environment: {environment_path}")

    env = IRSimGymEnv(
        environment_path,
        render_mode="human" if args.render else None,
        render_interval=args.render_interval,
        max_episode_steps=args.max_steps,
        arrival_threshold=args.arrival_threshold,
        seed=args.seed,
    )

    try:
        dwa = DWA(
            sampling_interval=float(env.sim.step_time),
            arrival_threshold=args.arrival_threshold,
        )

        predicted_path = None
        arrived = False

        def act(sim, observation):
            nonlocal predicted_path, arrived
            del observation
            commands = []
            arrived = True
            predicted_path = None
            for robot_id in range(len(sim.robot_list)):
                action, robot_arrived, path = dwa.step(sim, robot_id=robot_id)
                commands.append(action.reshape(2))
                arrived = arrived and robot_arrived
                if predicted_path is None and path is not None:
                    predicted_path = path
            return np.stack(commands)

        def draw_prediction(sim, step):
            del step
            if args.show_predicted_trajectory and predicted_path is not None:
                sim.draw_trajectory(
                    np.vstack((predicted_path.x, predicted_path.y)),
                    traj_type="r--",
                    label="DWA prediction",
                    refresh=True,
                    linewidth=1.5,
                )

        result = run_gymnasium_policy(
            env,
            act,
            max_steps=args.max_steps,
            title="DWA Simulation",
            after_step=draw_prediction,
        )

        if arrived or result.info.get("is_success"):
            print(f"Goal reached at step {result.steps}.")
        elif result.info.get("collision"):
            print(f"Simulation ended at step {result.steps}.")
        elif result.truncated:
            print(f"Reached the {args.max_steps}-step limit.")
    finally:
        env.close()


def main() -> None:
    parser = make_argument_parser()
    args = parser.parse_args()
    run_dwa(args)


if __name__ == "__main__":
    main()