"""Run the pretrained RL-RVO (drl_rvo_nav) policy through IRSimGymEnv.

Fiel a Han et al., RA-L 2022.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# =====================================================================
# Configuração de Caminhos e Namespaces de Módulos
# =====================================================================
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]

import gymnasium as _gym

sys.modules.setdefault("gym", _gym)
sys.modules.setdefault("gym.spaces", _gym.spaces)

if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import project.drl_rvo_nav.policy_rnn_ac as policy_module

# Registra os alias de namespace para evitar erros de importação na desserialização
sys.modules.setdefault("project.drl_rvo_nav.policy_rnn_ac", policy_module)
sys.modules.setdefault("drl_rvo_nav.policy_rnn_ac", policy_module)
sys.modules.setdefault("policy_rnn_ac", policy_module)

import numpy as np
import torch
from src.gymnasium_env import IRSimGymEnv

# =====================================================================
# Constantes (Tabela I do Paper)
# =====================================================================
MU = 1.0
TAU = 0.2
V_MAX = 1.0
TE_OFFSET = 0.2
MAX_NEIGH = 5  # κ do paper
MAX_COLLISION_TIME = 5.0
NEIGHBOR_REGION = 4.0


# =====================================================================
# Carregamento do Modelo PyTorch
# =====================================================================
def load_rl_rvo_model(checkpoint, device="cpu"):
    """Carrega o modelo garantindo os parâmetros arquiteturais exatos do checkpoint."""
    checkpoint_data = torch.load(
        str(checkpoint), map_location=device, weights_only=False
    )

    if isinstance(checkpoint_data, torch.nn.Module):
        model = checkpoint_data
    elif isinstance(checkpoint_data, dict):
        state_dict = None
        for key in ["model_state", "model", "state_dict", "policy"]:
            if key in checkpoint_data and isinstance(checkpoint_data[key], dict):
                state_dict = checkpoint_data[key]
                break

        if state_dict is None:
            state_dict = checkpoint_data

        # Cria os espaços de observação e ação exigidos pelo rnn_ac
        obs_space = _gym.spaces.Box(low=-np.inf, high=np.inf, shape=(46,))
        act_space = _gym.spaces.Box(low=-1.0, high=1.0, shape=(2,))

        # Instancia a classe rnn_ac com a arquitetura exata do pre_train_check_point_1000.pt
        model = policy_module.rnn_ac(
            observation_space=obs_space,
            action_space=act_space,
            state_dim=6,
            rnn_input_dim=8,
            rnn_hidden_dim=256,
            hidden_sizes_ac=(256, 256),
            hidden_sizes_v=(256, 256),
            rnn_mode="biGRU",
        )

        model.load_state_dict(state_dict)
    else:
        raise TypeError(f"Formato de checkpoint não suportado: {type(checkpoint_data)}")

    model.to(device)

    is_cuda_device = str(device).startswith("cuda") and torch.cuda.is_available()
    for m in model.modules():
        if hasattr(m, "use_gpu"):
            m.use_gpu = is_cuda_device

    model.eval()
    return model


# =====================================================================
# Funções Auxiliares de Cinemática e Geometria RVO
# =====================================================================
def _theta_of(robot):
    return float(np.asarray(robot.state).reshape(-1)[2])


def get_world_velocity(robot, mode: str):
    """Obtém a velocidade no referencial global usado pelo RL-RVO."""
    vel = np.asarray(robot.velocity, dtype=np.float64).reshape(-1)
    if mode == "diff":
        if vel.size < 1:
            raise ValueError("A differential-drive robot has no linear velocity.")
        speed = float(vel[0])
        theta = _theta_of(robot)
        return speed * float(np.cos(theta)), speed * float(np.sin(theta))
    if vel.size < 2:
        raise ValueError("A holonomic robot must expose two velocity components.")
    # IR-Sim stores holonomic velocity directly in the world frame.
    return float(vel[0]), float(vel[1])


def build_self_state(
    vx, vy, theta, gx, gy, px, py, radius, v_max=V_MAX, arrival_thresh=0.2
):
    """Constrói o estado o_self = [vx, vy, theta, vxd, vyd, radius] (6D)."""
    dx, dy = gx - px, gy - py
    d = float(np.hypot(dx, dy))

    if d < arrival_thresh:
        vxd, vyd = 0.0, 0.0
    else:
        vxd, vyd = v_max * dx / d, v_max * dy / d

    return np.array([vx, vy, theta, vxd, vyd, radius], dtype=np.float32)


def expected_collision_time(p_rel, v_rel, R):
    """Calcula o tempo estimado de colisão tau_e."""
    a = float(v_rel @ v_rel)
    if a < 1e-9:
        return 0.0 if (p_rel @ p_rel) < R * R else np.inf
    b = -2.0 * float(p_rel @ v_rel)
    c = float(p_rel @ p_rel) - R * R
    disc = b * b - 4 * a * c
    if disc < 0:
        return np.inf
    sq = float(np.sqrt(disc))
    t1, t2 = (-b - sq) / (2 * a), (-b + sq) / (2 * a)
    if t2 < 0:
        return np.inf
    collision_time = t1 if t1 > 0 else 0.0
    return collision_time if collision_time < MAX_COLLISION_TIME else np.inf


def build_neighbor_obs(
    p_self,
    v_self,
    r_self,
    p_other,
    v_other,
    r_other,
    *,
    is_robot: bool,
):
    """Constrói a observação de vizinhos o_sur^j = [vp, vl, vr, d, re] (8D)."""
    p_rel = np.asarray(p_other, np.float64) - np.asarray(p_self, np.float64)
    d = float(np.linalg.norm(p_rel))
    v_self = np.asarray(v_self, np.float64)
    v_other = np.asarray(v_other, np.float64)
    vp = (
        (v_self + v_other) / 2.0
        if is_robot and np.any(v_other != 0.0)
        else v_other
    )
    R = r_self + r_other
    half_angle = (
        np.pi / 2
        if d <= R + 1e-6
        else float(np.arcsin(np.clip(R / d, 0, 1)))
    )
    phi = float(np.arctan2(p_rel[1], p_rel[0]))
    left = np.array(
        [np.cos(phi + half_angle), np.sin(phi + half_angle)], np.float64
    )
    right = np.array(
        [np.cos(phi - half_angle), np.sin(phi - half_angle)], np.float64
    )
    v_rel = v_self - v_other
    te = expected_collision_time(p_rel, v_rel, R)
    re = 0.0 if not np.isfinite(te) else 1.0 / (te + TE_OFFSET)
    return np.array(
        [
            vp[0],
            vp[1],
            left[0],
            left[1],
            right[0],
            right[1],
            d - r_other,
            re,
        ],
        np.float32,
    )


def world_vel_to_diff(vx, vy, theta, *, tau=TAU):
    """Converte velocidade desejada (vx, vy) para comandos diferenciais (v, omega)."""
    v = float(np.hypot(vx, vy))
    if v < 1e-6:
        return 0.0, 0.0
    alpha = float(np.arctan2(vy, vx))
    zeta = (theta - alpha + np.pi) % (2 * np.pi) - np.pi
    return v * float(np.cos(zeta)), -zeta / tau


def select_neighbors(neigh_list):
    """Keep the closest/highest-risk neighbors without padding the RNN input."""
    real = list(neigh_list[:MAX_NEIGH])
    if not real:
        return np.zeros((1, 8), dtype=np.float32)
    return np.stack(real).astype(np.float32)


def is_in_neighbor_region(p_self, p_other):
    distance = float(
        np.linalg.norm(np.asarray(p_other, np.float64) - np.asarray(p_self, np.float64))
    )
    return 0.0 < distance <= NEIGHBOR_REGION


def get_robot_mode(robot):
    """Identifica o modelo cinemático ('diff' ou 'omni')."""
    for attr in ("kinematics", "robot_mode", "vel_type"):
        if hasattr(robot, attr):
            raw = getattr(robot, attr)
            if isinstance(raw, dict):
                raw = raw.get("name", str(raw))
            val = str(raw).lower()
            if "diff" in val:
                return "diff"
            if "omni" in val:
                return "omni"
    return "diff"


# =====================================================================
# Inferência com Passagem de Vetor 1D
# =====================================================================
def predict_action(model, state6, neigh_arr, device, *, std_factor=1e-5):
    """Run the checkpoint policy on its 6-value state and variable neighbor sequence."""
    obs_1d = np.round(
        np.concatenate([state6, neigh_arr.reshape(-1)]), 2
    ).astype(np.float32)
    obs_tensor = torch.tensor(obs_1d, dtype=torch.float32, device=device)

    with torch.no_grad():
        if hasattr(model, "act"):
            out = model.act(obs_tensor, std_factor)
        elif hasattr(model, "step"):
            out = model.step(obs_tensor, std_factor)
        else:
            out = model(obs_tensor)

    if isinstance(out, tuple):
        action = out[0]
    else:
        action = out

    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()

    action_array = np.asarray(action, dtype=np.float32).reshape(-1)
    if action_array.shape != (2,) or not np.isfinite(action_array).all():
        raise ValueError(
            "The RL-RVO policy must return two finite velocity increments."
        )
    return action_array


# =====================================================================
# Argument Parser
# =====================================================================
def make_argument_parser(description, *, render_default=True):
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--config",
        type=Path,
        default=_REPO
        / "environments"
        / "teste"
        / "homo"
        / "circular"
        / "holonomic"
        / "objects"
        / "none"
        / "homo_env_10.yaml",
    )
    p.add_argument(
        "--checkpoint", type=Path, default=_HERE / "checkpoints" / "pre_train.pt"
    )
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arrival-threshold", type=float, default=0.2)
    p.add_argument("--render-interval", type=float, default=0.05)
    p.add_argument("--mu", type=float, default=MU)
    p.add_argument("--tau", type=float, default=TAU)
    p.add_argument("--device", type=str, default="cpu", help="Device ('cpu' ou 'cuda')")
    render_group = p.add_mutually_exclusive_group()
    render_group.add_argument("--render", dest="render", action="store_true")
    render_group.add_argument("--no-render", dest="render", action="store_false")
    p.set_defaults(render=render_default)
    p.add_argument("--verbose", action="store_true")
    return p


# =====================================================================
# Loop Principal
# =====================================================================
def run_trained_policy(args):
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[alerta] GPU solicitada, mas CUDA não está disponível. Usando CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    env = IRSimGymEnv(
        environment_path=args.config,
        render_mode="human" if args.render else None,
        render_interval=args.render_interval,
        max_episode_steps=args.max_steps,
        arrival_threshold=args.arrival_threshold,
        seed=args.seed,
    )

    try:
        n = len(env.sim.robot_list)
        modes = [get_robot_mode(robot) for robot in env.sim.robot_list]
        mode_summary = ", ".join(
            f"{mode}={modes.count(mode)}" for mode in sorted(set(modes))
        )
        print(
            f"[info] {n} robots | modes={mode_summary} | "
            f"mu={args.mu} tau={args.tau} | device={device}"
        )

        a_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(n, 2)
        a_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(n, 2)
        speed_limits = np.maximum(np.abs(a_low[:, 0]), np.abs(a_high[:, 0]))
        model = load_rl_rvo_model(args.checkpoint, device=device)

        obs, _ = env.reset()
        for step in range(args.max_steps):
            wvel = [
                get_world_velocity(robot, modes[k])
                for k, robot in enumerate(env.sim.robot_list)
            ]
            actions = []
            dbg_ai = []

            for i in range(n):
                row = obs["robots"][i]
                px, py, th, gx, gy = (
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                )
                rad = float(row[7])
                vx, vy = wvel[i]
                p_self = np.array([px, py], np.float64)
                v_self = np.array([vx, vy], np.float64)

                # 1. Estado próprio (6D)
                state6 = build_self_state(
                    vx,
                    vy,
                    th,
                    gx,
                    gy,
                    px,
                    py,
                    rad,
                    v_max=float(speed_limits[i]),
                    arrival_thresh=args.arrival_threshold,
                )

                # 2. Estado dos vizinhos (8D cada)
                neigh = []
                for j in range(n):
                    if i == j:
                        continue
                    orow = obs["robots"][j]
                    other_position = np.asarray(orow[:2], np.float64)
                    if not is_in_neighbor_region(p_self, other_position):
                        continue
                    neigh.append(
                        build_neighbor_obs(
                            p_self,
                            v_self,
                            rad,
                            other_position,
                            np.array(wvel[j], np.float64),
                            float(orow[7]),
                            is_robot=True,
                        )
                    )
                for ob in obs.get("obstacles", []):
                    ox, oy, ovx, ovy, orad = ob
                    obstacle_position = np.array([float(ox), float(oy)], np.float64)
                    if not is_in_neighbor_region(p_self, obstacle_position):
                        continue
                    neigh.append(
                        build_neighbor_obs(
                            p_self,
                            v_self,
                            rad,
                            obstacle_position,
                            np.array([float(ovx), float(ovy)], np.float64),
                            float(orad),
                            is_robot=False,
                        )
                    )

                # 3. Ordenação por risco r_e (decrescente) e distância d (crescente)
                neigh.sort(key=lambda x: (x[7], -x[6]), reverse=True)
                neigh_arr = select_neighbors(neigh)

                # 4. Inferência
                if state6[3] == 0.0 and state6[4] == 0.0:
                    a_inc = np.array([0.0, 0.0], dtype=np.float32)
                else:
                    a_inc = predict_action(model, state6, neigh_arr, device)
                    a_inc = np.clip(a_inc, -1.0, 1.0)

                dbg_ai.append(float(np.abs(a_inc).mean()))

                # 5. Modulação da velocidade desejada
                if state6[3] == 0.0 and state6[4] == 0.0:
                    vxn, vyn = 0.0, 0.0
                else:
                    vxn = float(
                        np.clip(
                            args.mu * float(a_inc[0]) + vx,
                            -speed_limits[i],
                            speed_limits[i],
                        )
                    )
                    vyn = float(
                        np.clip(
                            args.mu * float(a_inc[1]) + vy,
                            -speed_limits[i],
                            speed_limits[i],
                        )
                    )

                # 6. Conversão cinemática para comando de controle
                if modes[i] == "diff":
                    v_cmd, w_cmd = world_vel_to_diff(vxn, vyn, th, tau=args.tau)
                    actions.append(
                        [
                            float(np.clip(v_cmd, a_low[i][0], a_high[i][0])),
                            float(np.clip(w_cmd, a_low[i][1], a_high[i][1])),
                        ]
                    )
                else:
                    actions.append(
                        [
                            float(np.clip(vxn, a_low[i][0], a_high[i][0])),
                            float(np.clip(vyn, a_low[i][1], a_high[i][1])),
                        ]
                    )

            obs, _, term, trunc, info = env.step(np.asarray(actions, np.float32))
            if term or trunc:
                ok = info.get("is_success", info.get("success", False))
                col = info.get("collision", False)
                print(f"[fim] step={step} success={ok} collision={col}")
                break
    finally:
        env.close()


if __name__ == "__main__":
    parser = make_argument_parser(
        "Run RL-RVO policy through Gymnasium and IR-Sim.", render_default=True
    )
    args = parser.parse_args()
    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive.")
    if args.arrival_threshold <= 0:
        raise ValueError("--arrival-threshold must be positive.")
    if args.render_interval <= 0:
        raise ValueError("--render-interval must be positive.")
    run_trained_policy(args)