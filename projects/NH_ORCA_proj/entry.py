"""
Entrypoint for the NH-ORCA (differential-drive) simulation.

Reference:
    Alonso-Mora et al. (2013), "Optimal Reciprocal Collision Avoidance for
    Multiple Non-Holonomic Robots", ISRR 2011 / STAR v. 86.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# --- ENVIRONMENT / EXECUTION ---
NUM_ROBOTS        = 50
ENVIRONMENT_FORMAT = "circular"
ROBOT_GROUP        = "homo"
ROBOT_KINEMATICS   = "non_holonomic"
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
    / "cenario4"
    / f"NH_env4.yaml"
)
MAX_STEPS         = 1500
RENDER_TIME       = 0.1

# --- AGENT DYNAMICS ---
DT                = 0.1
V_MAX             = 1.0
A_MAX             = 20.5

# --- NAVIGATION PARAMETERS (NH-ORCA / ORCA core) ---
T_H               = 1.0      # ORCA time horizon
D_MAX             = 3.0      # neighbor search radius
MAX_NEIGHBORS     = 8
BASE_BIAS         = 0.25

# --- NH-ORCA-SPECIFIC PARAMETERS ---
E_TRACK           = 0.01     # maximum tracking error E (m)
T_MANEUVER        = 0.35     # maneuver time T (s) to align heading
N_RAYS            = 32       # rays used to sample S_AHV -> P_AHV
P_AHV_MODE        = "A"      # "A" = sampled polygon, "B" = inscribed rectangle
W_MAX             = None     # angular velocity limit; None => 2 * V_MAX
WHEEL_BASE        = None     # L: wheelbase. None => L = 2r fallback

# --- GEOMETRY / SUCCESS CRITERIA ---
DEFAULT_RADIUS    = 0.3
SAFETY_MARGIN     = 0.1
ARRIVAL_THRESHOLD = 0.1

from src.nhorca import PyNHORCA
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

# 1. Instantiate the pure NH-ORCA planner (simulator-agnostic).
#    NOTE: NH-ORCA does NOT displace the effective center; it only expands
#    the collision radius by the tracking error E. There is therefore no
#    `D_scale` parameter here (unlike S-ORCA).
planner = PyNHORCA(
    dt=DT,
    v_max=V_MAX,
    a_max=A_MAX,
    t_h=T_H,
    d_max=D_MAX,
    max_neighbors=MAX_NEIGHBORS,
    base_bias=BASE_BIAS,
    # --- NH-ORCA-specific ---
    E=E_TRACK,
    T_maneuver=T_MANEUVER,
    n_rays=N_RAYS,
    p_ahv_mode=P_AHV_MODE,
    w_max=W_MAX,
    wheel_base=WHEEL_BASE,
)

# 2. Adapter in NH mode: goals stay in the real frame; only the collision
#    radius is expanded internally by E.
adapter = IRSimAdapter(
    planner=planner,
    safety_margin=SAFETY_MARGIN,
    arrival_threshold=ARRIVAL_THRESHOLD,
    default_radius=DEFAULT_RADIUS,
    mode=Mode.NH,             # <-- NH-ORCA, not S-ORCA
)

result = run_gymnasium_policy(
    env,
    adapter.act,
    max_steps=MAX_STEPS,
    title=f"NH-ORCA Simulation - {NUM_ROBOTS} ROBOTS",
)
if result.info.get("is_success"):
    print(f"All robots reached their goals in {result.steps} steps!")
print("\nSimulation finished!")