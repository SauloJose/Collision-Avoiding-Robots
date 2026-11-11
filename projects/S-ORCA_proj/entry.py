"""
Entrypoint for the S-ORCA (differential-drive) simulation.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# --- ENVIRONMENT / EXECUTION ---
NUM_ROBOTS        = 100
ENVIRONMENT_FORMAT = "circular"
ROBOT_GROUP        = "homo"
ROBOT_KINEMATICS   = "non_holonomic"
OBJECT_TYPE        = "none"
ENVIRONMENT_VARIANT = "_wide" if NUM_ROBOTS in {40, 50, 100, 200, 400, 1000} else ""
ENVIRONMENT_FILE   = f"{ROBOT_GROUP}_env_{NUM_ROBOTS}{ENVIRONMENT_VARIANT}.yaml"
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
MAX_STEPS         = 1500
RENDER_TIME       = 0.1

# --- AGENT DYNAMICS ---
DT                = 0.1
V_MAX             = 1.0
A_MAX             = 20.5

# --- NAVIGATION PARAMETERS (S-ORCA) ---
T_H               = 1.5
D_MAX             = 6.0
MAX_NEIGHBORS     = 10
BASE_BIAS         = 0.25

# --- S-ORCA-SPECIFIC PARAMETERS ---
D_SCALE           = 0.2     # D = D_SCALE * r  (Snape et al. use D = r)
WHEEL_BASE        = None    # L: wheelbase. If None, S-ORCA falls back to L = 2r.

# --- GEOMETRY / SUCCESS CRITERIA ---
DEFAULT_RADIUS    = 0.3
SAFETY_MARGIN     = 0.1
ARRIVAL_THRESHOLD = 0.1

from src.sorca import PySORCA
from src.adapter import IRSimAdapter, Mode   # <-- import Mode alongside the adapter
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

# 1. Instantiate the pure S-ORCA planner (simulator-agnostic).
planner = PySORCA(
    dt=DT,
    v_max=V_MAX,
    a_max=A_MAX,
    t_h=T_H,
    d_max=D_MAX,
    max_neighbors=MAX_NEIGHBORS,
    base_bias=BASE_BIAS,
    D_scale=D_SCALE,          # <-- NEW: shift of the effective center
    wheel_base=WHEEL_BASE,    # <-- NEW: wheelbase (L). None => L = 2r fallback
)

# 2. Adapter must be told we are running the DIFFERENTIAL mode.
#    Otherwise it would call `compute_velocities`, which PySORCA does not have.
adapter = IRSimAdapter(
    planner=planner,
    safety_margin=SAFETY_MARGIN,
    arrival_threshold=ARRIVAL_THRESHOLD,
    default_radius=DEFAULT_RADIUS,
    mode=Mode.DIFF,           # <-- CRITICAL: differential-drive mode
)

result = run_gymnasium_policy(
    env,
    adapter.act,
    max_steps=MAX_STEPS,
    title=f"S-ORCA Simulation - {NUM_ROBOTS} ROBOTS",
)
if result.info.get("is_success"):
    print(f"All robots reached their goals in {result.steps} steps!")
print("\nSimulation finished!")