"""Run the reusable RL-RVO policy implementation on an IR-Sim environment."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.nn.rlrvo.rl_rvo_runner import make_argument_parser, run_trained_policy


def main() -> None:
    parser = make_argument_parser(
        "Run a trained RL-RVO policy through Gymnasium and IR-Sim.",
        render_default=True,
    )
    args = parser.parse_args()

    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive.")
    if args.arrival_threshold <= 0:
        raise ValueError("--arrival-threshold must be positive.")
    if args.render_interval <= 0:
        raise ValueError("--render-interval must be positive.")

    run_trained_policy(args)


if __name__ == "__main__":
    main()