"""Run the VO planner through the Gymnasium interface."""

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.gymnasium_env import IRSimGymEnv
from src.vo import PyVO


ENVIRONMENT_PATH = (
    ROOT_DIR
    / "environments"
    / "linear"
    / "homo"
    / "holonomic"
    / "objects"
    / "mixed"
    / "homo_env_1.yaml"
)
MAX_STEPS = 1500
ARRIVAL_THRESHOLD = 0.2
T_H = 2.0
D_MAX = 3.0


def _obstacle_data(env, robot_id: int, velocities: np.ndarray) -> list[dict]:
    robot = env.sim.robot_list[robot_id]
    obstacles = []
    for other_id, other in enumerate(env.sim.robot_list):
        if other_id != robot_id:
            obstacles.append(
                {
                    "pos": np.asarray(other.state, dtype=np.float64).reshape(-1)[:2],
                    "v": velocities[other_id],
                    "radius": float(other.radius),
                }
            )

    infos = env.sim.get_obstacle_info_list()
    for obstacle_id, obstacle in enumerate(env.sim.obstacle_list):
        info = infos[obstacle_id]
        center = np.asarray(info.center, dtype=np.float64).reshape(-1)[:2]
        vertices = getattr(info, "vertex", None)
        if getattr(obstacle, "shape", None) == "polygon" and vertices is not None:
            vertices = np.asarray(vertices, dtype=np.float64)
            if vertices.ndim == 2 and vertices.shape[0] == 2 and vertices.shape[1] >= 3:
                center = vertices.mean(axis=1)
        obstacles.append(
            {
                "pos": center,
                "v": np.asarray(info.velocity, dtype=np.float64).reshape(-1)[:2],
                "radius": float(info.radius),
            }
        )
    return obstacles


def main() -> None:
    env = IRSimGymEnv(
        ENVIRONMENT_PATH,
        render_mode="human",
        max_episode_steps=MAX_STEPS,
        arrival_threshold=ARRIVAL_THRESHOLD,
    )
    try:
        env.reset(seed=0)
        planner = PyVO(dt=0.1, a_max=1.5, v_max=1.5, n_samples=50)
        velocities = np.zeros((len(env.sim.robot_list), 2), dtype=np.float64)
        for _ in range(MAX_STEPS):
            new_velocities = np.zeros_like(velocities)
            for robot_id, robot in enumerate(env.sim.robot_list):
                new_velocities[robot_id] = planner.select_velocity(
                    pos_a=np.asarray(robot.state, dtype=np.float64).reshape(-1)[:2],
                    v_a=velocities[robot_id],
                    radius_a=float(robot.radius),
                    obstacles=_obstacle_data(env, robot_id, velocities),
                    pos_goal=np.asarray(robot.goal, dtype=np.float64).reshape(-1)[:2],
                    t_h=T_H,
                    d_max=D_MAX,
                )
            velocities = new_velocities
            _, _, terminated, truncated, _ = env.step(velocities.astype(np.float32))
            if terminated or truncated:
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
