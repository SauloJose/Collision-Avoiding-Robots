"""Entrypoint for the AVOCADO simulation."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# --- ENVIRONMENT AND EXECUTION ---
NUM_ROBOTS         = 10
ENVIRONMENT_FORMAT = "circular"
ROBOT_GROUP        = "homo"
ROBOT_KINEMATICS   = "holonomic"
OBJECT_TYPE        = "none"
ENVIRONMENT_FILE   = f"{ROBOT_GROUP}_env_{NUM_ROBOTS}.yaml"

# Opção 1: Cenário holonômico do benchmark (H_env2..H_env5)
# ENV_NAME = str(
#     ROOT_DIR
#     / "environments"
#     / "benchmark"
#     / "cenario4"
#     / "H_env4.yaml"
# )

# Opção 2: Cenários parametrizados de environments/teste/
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

MAX_STEPS         = 8000                      # Maximum number of simulation iterations
RENDER_TIME       = 0.1                       # Renderer update interval (s)

# --- AVOCADO NAVIGATION PARAMETERS ---
T_H               = 1.5                       # Agent collision-avoidance time horizon (s)
T_H_OBST          = 1.5                       # Obstacle collision-avoidance time horizon (s)
D_MAX             = 6.0                       # Spatial neighbor search radius (m)
MAX_NEIGHBORS     = 14                        # Maximum number of nearest neighbors evaluated
BASE_BIAS         = 0.05                      # Angular offset (rad) to break circular symmetry
NOISE_SCALE       = 0.02                      # Stochastic perturbation scale in v_pref

# --- GEOMETRY AND SUCCESS CRITERIA ---
SAFETY_MARGIN     = 0.05                      # Radius inflation for an additional safety margin (m)
ARRIVAL_THRESHOLD = 0.15                      # Goal-distance tolerance for stopping (m)

from src.bench.controllers import AVOCADOController
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy

# --- EXECUTION ---
env = IRSimGymEnv(
    ENV_NAME,
    render_mode="human",
    render_interval=RENDER_TIME,
    max_episode_steps=MAX_STEPS,
    arrival_threshold=ARRIVAL_THRESHOLD,
)

controller = AVOCADOController(
    env,
    options={
        "neighbor_dist": D_MAX,
        "max_neighbors": MAX_NEIGHBORS,
        "time_horizon": T_H,
        "time_horizon_obst": T_H_OBST,
        "base_bias": BASE_BIAS,
        "noise_scale": NOISE_SCALE,
        "safety_margin": SAFETY_MARGIN,
        "arrival_threshold": ARRIVAL_THRESHOLD,
    },
)

robot_count = len(env.sim.robot_list)
result = run_gymnasium_policy(
    env,
    controller.act,
    max_steps=MAX_STEPS,
    title=f"AVOCADO Simulation - {robot_count} ROBOTS",
)

if result.info.get("is_success"):
    print(f"All robots reached their goals in {result.steps} steps!")
print("\nSimulation finished!")