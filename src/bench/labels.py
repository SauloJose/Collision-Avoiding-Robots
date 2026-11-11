"""Display labels for benchmark robots and their goals."""

from typing import Any


def label_benchmark_robots(sim: Any) -> None:
    for robot_id, robot in enumerate(sim.robot_list):
        label = f"r{robot_id}"
        robot.set_text(label)
        if robot.goal is not None:
            robot.set_goal_text(f"g{robot_id}")
