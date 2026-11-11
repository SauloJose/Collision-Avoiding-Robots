import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# GLOBAL CONTROL AND SIMULATION PARAMETERS
ENVIRONMENT_FORMAT = "linear"
ROBOT_GROUP = "homo"
ROBOT_KINEMATICS = "holonomic"
OBJECT_TYPE = "mixed"
ENVIRONMENT_FILE = f"{ROBOT_GROUP}_env_1.yaml"
ENV_NAME = str(
    ROOT_DIR
    / "environments"
    / "teste"
    / ROBOT_GROUP
    / ENVIRONMENT_FORMAT
    / ROBOT_KINEMATICS
    / "objects"
    / OBJECT_TYPE
    / ENVIRONMENT_FILE
)

# VO PLANNER AND KINEMATIC PARAMETERS
DT = 0.1                 # Time step (s)
A_MAX = 1.5              # Maximum acceleration (m/s^2)
V_MAX = 1.0              # Maximum speed (m/s)
N_SAMPLES = 50           # Number of velocity-space samples
T_H = 2.0                # Collision-avoidance time horizon (s)
D_MAX = 3.0              # Maximum obstacle consideration distance (m)

# SIMULATION LOOP PARAMETERS
MAX_STEPS = 1500         # Maximum number of simulation steps
RENDER_TIME = 0.05       # Render interval per frame (s)
ARRIVAL_THRESHOLD = 0.2  # Goal-arrival distance tolerance (m)


from src.vo import PyVO
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy

env = IRSimGymEnv(
    ENV_NAME,
    render_mode="human",
    render_interval=RENDER_TIME,
    max_episode_steps=MAX_STEPS,
    arrival_threshold=ARRIVAL_THRESHOLD,
)

# Instantiate the VO planner
vo_planner = PyVO(
    dt=DT,
    a_max=A_MAX,
    v_max=V_MAX,
    n_samples=N_SAMPLES
)

current_velocities = np.zeros((len(env.sim.robot_list), 2), dtype=np.float64)


def act(sim, observation):
    del observation
    robot_list = sim.robot_list
    new_velocities = np.zeros_like(current_velocities)

    for idx, robot in enumerate(robot_list):
        pos_a = robot.state[0:2].flatten()
        goal_a = robot.goal[0:2].flatten()
        radius_a = robot.radius
        v_a = current_velocities[idx]

        obstacles = [
            {
                'pos': other.state[0:2].flatten(),
                'v': current_velocities[other_idx],
                'radius': other.radius
            }
            for other_idx, other in enumerate(robot_list)
            if other_idx != idx
        ]

        for obs in getattr(sim, 'obstacle_list', []):
            obs_pos = obs.state[0:2].flatten()
            obs_radius = getattr(obs, 'radius', 0.3)

            if hasattr(obs, 'velocity') and obs.velocity is not None:
                obs_v = np.asarray(obs.velocity)[0:2].flatten()
            elif hasattr(obs, 'vel') and obs.vel is not None:
                obs_v = np.asarray(obs.vel)[0:2].flatten()
            elif hasattr(obs, 'state') and obs.state.size >= 4:
                obs_v = obs.state[2:4].flatten()
            else:
                obs_v = np.zeros(2)

            obstacles.append({
                'pos': obs_pos,
                'v': obs_v,
                'radius': obs_radius
            })

        v_new = vo_planner.select_velocity(
            pos_a=pos_a,
            v_a=v_a,
            radius_a=radius_a,
            obstacles=obstacles,
            pos_goal=goal_a,
            t_h=T_H,
            d_max=D_MAX
        )

        if np.any(np.isnan(v_new)) or np.any(np.isinf(v_new)):
            v_new = np.zeros(2)

        new_velocities[idx] = v_new
    current_velocities[:] = new_velocities
    return new_velocities


result = run_gymnasium_policy(
    env,
    act,
    max_steps=MAX_STEPS,
    title="VO Simulation - The robot uses VO to avoid all obstacles",
)
if result.info.get("is_success"):
    print(f"All robots reached their goals in {result.steps} steps!")
elif result.info.get("collision"):
    print(f"Collision detected at step {result.steps}!")
print("\nSimulation finished!")