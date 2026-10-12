"""Run an HPSTN checkpoint through the IR-Sim-backed Gymnasium environment."""

from hpstn_runner import make_argument_parser, run_trained_policy


def main() -> None:
    args = make_argument_parser(
        "Run a trained HPSTN policy through Gymnasium and IR-Sim.",
        render_default=True,
    ).parse_args()
    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive.")
    if args.arrival_threshold <= 0:
        raise ValueError("--arrival-threshold must be positive.")
    if args.render_interval <= 0:
        raise ValueError("--render-interval must be positive.")
    run_trained_policy(args)


if __name__ == "__main__":
    main()