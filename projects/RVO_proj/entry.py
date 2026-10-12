"""
Entrypoint para a simulação com RVO (Reciprocal Velocity Obstacle),
agora usando o mesmo IRSimAdapter dos outros planners (modo Mode.RVO).
"""

import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# --- AMBIENTE E EXECUÇÃO ---
NUM_ROBOTS        = 50
ENVIRONMENT_FORMAT = "circular"
ROBOT_GROUP        = "homo"
ROBOT_KINEMATICS   = "holonomic"
OBJECT_TYPE        = "none"
ENVIRONMENT_FILE   = f"{ROBOT_GROUP}_env_{NUM_ROBOTS}.yaml"
ENV_NAME           = str(
    ROOT_DIR
    / "environments"
    / ENVIRONMENT_FORMAT
    / ROBOT_GROUP
    / ROBOT_KINEMATICS
    / "objects"
    / OBJECT_TYPE
    / ENVIRONMENT_FILE
)
MAX_STEPS         = 1500
RENDER_TIME       = 0.05

# --- DINÂMICA DOS AGENTES ---
DT                = 0.1
V_MAX             = 1.0
A_MAX             = 3.0

# --- PARÂMETROS DE NAVEGAÇÃO (RVO) ---
T_H               = 4.0
D_MAX             = 4.0
N_SAMPLES         = 40     # 40x40 = 1600 amostras de velocidade por robô

# --- GEOMETRIA E CRITÉRIOS DE SUCESSO ---
DEFAULT_RADIUS    = 0.3
SAFETY_MARGIN     = 0.1
ARRIVAL_THRESHOLD = 0.1

import irsim
from src.rvo import PyRVO
from src.adapter import IRSimAdapter, Mode


# --- EXECUÇÃO ---
env = irsim.make(ENV_NAME)
env.set_title(f"RVO Simulation - {NUM_ROBOTS} ROBOTS")

# 1. Núcleo puro do RVO (independente de simulador)
planner = PyRVO(
    dt=DT,
    a_max=A_MAX,
    v_max=V_MAX,
    n_samples=N_SAMPLES,
    t_h=T_H,
    d_max=D_MAX,
)

# 2. Adaptador unificado IR-Sim -> planner (modo RVO)
adapter = IRSimAdapter(
    planner=planner,
    safety_margin=SAFETY_MARGIN,
    arrival_threshold=ARRIVAL_THRESHOLD,
    default_radius=DEFAULT_RADIUS,
    mode=Mode.RVO,
)

# 3. Loop principal
for step in range(MAX_STEPS):
    actions, all_arrived = adapter.step(env)

    env.step(action=actions)
    env.render(RENDER_TIME)

    if all_arrived:
        print(f"Todos os robôs chegaram com sucesso em {step} passos!")
        break

env.end()
print("\nSimulação finalizada!")