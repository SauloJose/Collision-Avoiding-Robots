"""Entrypoint for the RVO (Reciprocal Velocity Obstacle) simulation.

This runner uses the same IRSimAdapter as the other planners (Mode.RVO).
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# --- ENVIRONMENT AND EXECUTION ---
NUM_ROBOTS        = 50
ENVIRONMENT_FORMAT = "circular"
ROBOT_GROUP        = "homo"
ROBOT_KINEMATICS   = "holonomic"
OBJECT_TYPE        = "none"
ENVIRONMENT_FILE   = f"{ROBOT_GROUP}_env_{NUM_ROBOTS}.yaml"
ENV_NAME           = str(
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


ENV_NAME = str(
    ROOT_DIR
    / "environments"
    / "benchmark"
    / "cenario2"
    / f"env2NO.yaml"
)

MAX_STEPS         = 1500
RENDER_TIME       = 0.05

# --- AGENT DYNAMICS ---
DT                = 0.1
V_MAX             = 1.0
A_MAX             = 3.0

# --- RVO NAVIGATION PARAMETERS ---
T_H               = 4.0
D_MAX             = 4.0
N_SAMPLES         = 40     # 40x40 = 1600 velocity samples per robot

# --- GEOMETRY AND SUCCESS CRITERIA ---
DEFAULT_RADIUS    = 0.3
SAFETY_MARGIN     = 0.1
ARRIVAL_THRESHOLD = 0.1

from src.rvo import PyRVO
from src.adapter import IRSimAdapter, Mode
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

# 1. Pure RVO core (simulator-independent)
planner = PyRVO(
    dt=DT,
    a_max=A_MAX,
    v_max=V_MAX,
    n_samples=N_SAMPLES,
    t_h=T_H,
    d_max=D_MAX,
)

# 2. Unified IR-Sim -> planner adapter (RVO mode)
adapter = IRSimAdapter(
    planner=planner,
    safety_margin=SAFETY_MARGIN,
    arrival_threshold=ARRIVAL_THRESHOLD,
    default_radius=DEFAULT_RADIUS,
    mode=Mode.RVO,
)

result = run_gymnasium_policy(
    env,
    adapter.act,
    max_steps=MAX_STEPS,
    title=f"RVO Simulation - {NUM_ROBOTS} ROBOTS",
)
if result.info.get("is_success"):
    print(f"All robots reached their goals in {result.steps} steps!")
print("\nSimulation finished!")