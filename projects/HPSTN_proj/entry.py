"""Entrypoint and CLI runner for a trained HPSTN policy in IR-Sim."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.nn.hpstn.hpstn_runner import CHECKPOINT_NAMES, run_trained_policy
from src.world_utils import add_environment_arguments, selected_world_path


def make_argument_parser(
    description: str = "Run a trained HPSTN policy through Gymnasium and IR-Sim.",
    *,
    render_default: bool = True,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)

    # --- Modelo e Dispositivo ---
    model_group = parser.add_argument_group("HPSTN model & device settings")
    model_group.add_argument(
        "--checkpoint",
        default="O_HPSTN",
        help=(
            f"Built-in checkpoint name {CHECKPOINT_NAMES} or a checkpoint directory "
            "containing config.yaml and best_model.pt (default: O_HPSTN)."
        ),
    )
    model_group.add_argument(
        "--device",
        default="cpu",
        help="Inference device: cpu, cuda or cuda:N (default: cpu).",
    )

    # --- Seleção de Cenário ---
    add_environment_arguments(
        parser,
        default_num_robots=50,
        default_kinematics="non_holonomic",
        default_wide=False,
    )

    # --- Parâmetros de Simulação ---
    sim_group = parser.add_argument_group("Simulation settings")
    sim_group.add_argument("--max-steps", type=int, default=300)
    sim_group.add_argument("--seed", type=int, default=0)
    render_group = sim_group.add_mutually_exclusive_group()
    render_group.add_argument("--render", dest="render", action="store_true")
    render_group.add_argument("--no-render", dest="render", action="store_false")
    parser.set_defaults(render=render_default)
    sim_group.add_argument("--render-interval", type=float, default=0.05)
    sim_group.add_argument("--arrival-threshold", type=float, default=0.2)
    sim_group.add_argument(
        "--lidar-display",
        action="store_true",
        help="Display LiDAR beams in the simulation window.",
    )

    return parser


def main() -> None:
    parser = make_argument_parser(render_default=True)
    args = parser.parse_args()

    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive.")
    if args.arrival_threshold <= 0:
        raise ValueError("--arrival-threshold must be positive.")
    if args.render_interval <= 0:
        raise ValueError("--render-interval must be positive.")

    environment_path = selected_world_path(
        args,
        default_world="world_ro",
        default_use_teste=False,
        default_num_robots=50,
        default_kinematics="non_holonomic",
        default_wide=False,
    )
    args.path = str(environment_path)
    args.world = None

    run_trained_policy(args)


if __name__ == "__main__":
    main()