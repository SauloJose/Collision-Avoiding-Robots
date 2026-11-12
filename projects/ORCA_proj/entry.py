"""Entrypoint for the ORCA simulation."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# --- ENVIRONMENT AND EXECUTION ---
NUM_ROBOTS        = 20
ENVIRONMENT_FORMAT = "circular"
ROBOT_GROUP        = "homo"
ROBOT_KINEMATICS   = "holonomic"
OBJECT_TYPE        = "none"
ENVIRONMENT_FILE   = f"{ROBOT_GROUP}_env_{NUM_ROBOTS}.yaml"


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

ENV_NAME = str(
    ROOT_DIR
    / "environments"
    / "benchmark"
    / "cenario4"
    / f"env4.yaml"
)

MAX_STEPS         = 8000                      # Maximum number of simulation iterations
RENDER_TIME       = 0.1                       # Renderer update interval (s)

# --- AGENT DYNAMICS ---
DT                = 0.1                       # Simulation time step (s)
V_MAX             = 1.0                       # Maximum robot linear speed (m/s)
A_MAX             = 20.5                      # Maximum acceleration per step (m/s^2)

# --- ORCA NAVIGATION PARAMETERS ---
T_H               = 5                         # Collision-avoidance time horizon (s)
D_MAX             = max(T_H * V_MAX, 16.0)      # Spatial neighbor search radius (m)
MAX_NEIGHBORS     = 8                           # Maximum number of nearest neighbors evaluated by the LP
BASE_BIAS         = 0.25                        # Angular offset in v_pref (~14 degrees) to break symmetry

# --- GEOMETRY AND SUCCESS CRITERIA ---
DEFAULT_RADIUS    = 0.3                       # Fallback radius for robots/obstacles without an exact size
SAFETY_MARGIN     = 0.1                       # Radius inflation for an additional safety margin (m)
ARRIVAL_THRESHOLD = 0.1                       # Goal-distance tolerance for stopping (m)

from src.orca import PyORCA
from src.adapter import IRSimAdapter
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

# 1. Instantiate the pure ORCA core (simulator-independent)
planner = PyORCA(
    dt=DT,
    v_max=V_MAX,
    a_max=A_MAX,
    t_h=T_H,
    d_max=D_MAX,
    max_neighbors=MAX_NEIGHBORS,
    base_bias=BASE_BIAS,
)

# 2. Instantiate the adapter to translate IR-Sim data for PyORCA
adapter = IRSimAdapter(
    planner=planner,
    safety_margin=SAFETY_MARGIN,
    arrival_threshold=ARRIVAL_THRESHOLD,
    default_radius=DEFAULT_RADIUS,
)

result = run_gymnasium_policy(
    env,
    adapter.act,
    max_steps=MAX_STEPS,
    title=f"ORCA Simulation - {NUM_ROBOTS} ROBOTS",
)
if result.info.get("is_success"):
    print(f"All robots reached their goals in {result.steps} steps!")
print("\nSimulation finished!")