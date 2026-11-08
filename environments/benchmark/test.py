from pathlib import Path

import irsim

# Altere este caminho para o arquivo YAML que deseja visualizar.
ENVIRONMENT_PATH = Path(__file__).resolve().parent / "env6.yaml"


def main() -> None:
    if not ENVIRONMENT_PATH.is_file():
        raise FileNotFoundError(f"Environment file not found: {ENVIRONMENT_PATH}")

    env = irsim.make(str(ENVIRONMENT_PATH))
    try:
        if ENVIRONMENT_PATH.name.lower() == "env6.yaml":
            goal_labels = ["g6", "g7", "g1", "g5", "g3", "g4", "g8", "g2"]
            for index, (robot, goal_label) in enumerate(
                zip(env.robot_list, goal_labels), start=1
            ):
                robot.set_text(f"r{index}")
                robot.set_goal_text(goal_label)

        for _ in range(1000):
            env.step()
            env.render(0.05)
            if env.done():
                break
    finally:
        env.end()


if __name__ == "__main__":
    main()
