"""Reusable RL-RVO (Han et al., RA-L 2022) policy for IR-Sim Gymnasium envs.

Usage::

    env = IRSimGymEnv("world.yaml")
    policy = RLRVOPolicy(env, "checkpoints/pre_train.pt")
    obs, _ = env.reset()
    policy.reset()
    while True:
        obs, r, term, trunc, info = env.step(policy.act(obs))

``act(obs) -> (n_robots, 2)`` array in the env's native command space
(``[vx, vy]`` for holonomic robots, ``[v, omega]`` for differential drive).
``reset()`` / ``act()`` is the minimal planner interface to share with the
other benchmark methods.

``pre_train.pt`` is a fully pickled, already trained ``rnn_ac`` module
(``torch.save(model)``): no training is needed, only the class definition in
``policy_rnn_ac.py`` must be importable under the path stored in the pickle.
"""

from __future__ import annotations

import contextlib
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .project.drl_rvo_nav import policy_rnn_ac as policy_module
from .rl_rvo_obs import (
    MAX_NEIGHBORS,
    NEIGHBOR_REGION,
    build_self_state,
    get_robot_mode,
    get_world_velocity,
    is_in_neighbor_region,
    neighbor_features,
    omni_to_diff,
    select_neighbors,
    world_velocity_to_omni_command,
)

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "pre_train.pt"

# Architecture of pre_train.pt (verified from the pickle / pre_train.txt).
_ARCH = dict(
    state_dim=6,
    rnn_input_dim=8,
    rnn_hidden_dim=256,
    hidden_sizes_ac=(256, 256),
    hidden_sizes_v=(256, 256),
    rnn_mode="biGRU",
)


@dataclass
class RLRVOConfig:
    """Everything that is not the network itself."""

    neighbor_region: float = NEIGHBOR_REGION   # m, args.neighbors_region
    max_neighbors: int = MAX_NEIGHBORS         # args.neighbors_num
    # The policy was trained/tested on a robot radius INFLATED by radius_exp
    # (0.2 m in policy_test_world.yaml): own radius = physical + margin, while
    # neighbors enter with their physical radius.
    radius_margin: float = 0.2
    arrival_threshold: float = 0.2             # goal_threshold in policy_test.py
    v_max: float | None = 1.0                   # Maximum linear speed in m/s
    mu: float = 1.0                            # acceler_vel: v_cmd = mu * a + v
    std_factor: float = 1e-5                   # policy_test.py
    deterministic: bool = True                 # use the Gaussian mean, skip sampling
    guarantee_time: float = 0.2                # omni2diff, diff robots only
    heading: str = "auto"                      # 'state' | 'velocity' | 'auto'


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _pickle_aliases():
    """The pickle references ``project.drl_rvo_nav.policy_rnn_ac.rnn_ac``.

    Temporarily map that path (and its parents, which ``__import__`` needs)
    to the vendored module instead of requiring the author's repo layout.
    """
    names = ("project", "project.drl_rvo_nav", "project.drl_rvo_nav.policy_rnn_ac")
    saved = {n: sys.modules.get(n) for n in names}
    sys.modules["project"] = types.ModuleType("project")
    sys.modules["project.drl_rvo_nav"] = types.ModuleType("project.drl_rvo_nav")
    sys.modules["project.drl_rvo_nav.policy_rnn_ac"] = policy_module
    try:
        yield
    finally:
        for n, mod in saved.items():
            if mod is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = mod


def load_rl_rvo_model(checkpoint, device="cpu"):
    """Load ``pre_train.pt`` (full module) or a ``{'model_state': ...}`` dict.

    SECURITY: full-module checkpoints are pickles and run arbitrary code on
    load; only open files you trust.
    """
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"RL-RVO checkpoint not found: {path}")

    with _pickle_aliases():
        data = torch.load(str(path), map_location=device, weights_only=False)

    if isinstance(data, torch.nn.Module):
        model = data
    elif isinstance(data, dict):
        state = next(
            (data[k] for k in ("model_state", "model", "state_dict") if isinstance(data.get(k), dict)),
            data,
        )
        obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(46,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        model = policy_module.rnn_ac(obs_space, act_space, use_gpu=False, **_ARCH)
        model.load_state_dict(state, strict=True)
    else:
        raise TypeError(f"Unsupported checkpoint content: {type(data)}")

    model.to(device)
    on_cuda = torch.device(device).type == "cuda" and torch.cuda.is_available()
    for m in model.modules():          # the pickle was saved with use_gpu=True
        if hasattr(m, "use_gpu"):
            m.use_gpu = on_cuda
    model.eval()
    return model


def predict_action(model, state6, neigh_arr, device, *, std_factor=1e-5, deterministic=False):
    """Network forward pass: 6-D self state + (k, 8) neighbors -> 2 increments."""
    obs = np.round(
        np.concatenate([np.asarray(state6).reshape(-1), np.asarray(neigh_arr).reshape(-1)]), 2
    ).astype(np.float32)
    tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
    with torch.no_grad():
        if deterministic and hasattr(model, "pi"):
            out = model.pi._distribution(tensor, std_factor).mean
        elif hasattr(model, "act"):
            out = model.act(tensor, std_factor)
        else:
            out = model(tensor)
    if isinstance(out, tuple):
        out = out[0]
    if isinstance(out, torch.Tensor):
        out = out.detach().cpu().numpy()
    action = np.round(np.asarray(out, dtype=np.float32).reshape(-1), 2)  # as post_train.py
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError("The RL-RVO policy must return two finite velocity increments.")
    return action


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
class RLRVOPolicy:
    """Wraps checkpoint + observation building + kinematic conversion."""

    def __init__(self, env, checkpoint=DEFAULT_CHECKPOINT, *, device="cpu", config=None):
        self.cfg = config or RLRVOConfig()
        if self.cfg.heading not in ("auto", "state", "velocity"):
            raise ValueError("heading must be 'auto', 'state' or 'velocity'.")
        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            print("[rl-rvo] CUDA requested but unavailable; using CPU.")
            device = "cpu"
        self.device = torch.device(device)
        self._env = getattr(env, "unwrapped", env)
        robots = self._env.sim.robot_list
        self.n = len(robots)
        self.modes = [get_robot_mode(r) for r in robots]
        if self.cfg.v_max is not None and (
            not np.isfinite(self.cfg.v_max) or self.cfg.v_max <= 0
        ):
            raise ValueError("v_max must be a positive finite speed or None.")

        low = np.asarray(env.action_space.low, np.float32).reshape(self.n, 2)
        high = np.asarray(env.action_space.high, np.float32).reshape(self.n, 2)
        self._low, self._high = low, high
        if self.cfg.v_max is not None:
            self._v_max = np.full(self.n, float(self.cfg.v_max))
        else:
            self._v_max = np.maximum(np.abs(low[:, 0]), np.abs(high[:, 0])).astype(np.float64)

        self.model = load_rl_rvo_model(checkpoint, self.device)
        self._last_heading = np.zeros(self.n)
        self._heading_ready = False

    # -- planner interface -------------------------------------------------
    def reset(self):
        self._heading_ready = False

    def act(self, observation) -> np.ndarray:
        robots = np.asarray(observation["robots"], np.float64)
        obstacles = np.asarray(
            observation.get("obstacles", np.empty((0, 5))), np.float64
        ).reshape(-1, 5)
        if robots.shape[0] != self.n:
            raise ValueError(f"Expected {self.n} robots, got {robots.shape[0]}.")

        # Never cache robot objects: IRSimGymEnv rebuilds the sim on reset.
        sim_robots = self._env.sim.robot_list
        world_v = np.array(
            [get_world_velocity(r, m) for r, m in zip(sim_robots, self.modes)], np.float64
        )
        if not self._heading_ready:
            self._last_heading = robots[:, 2].copy()
            self._heading_ready = True

        actions = np.zeros((self.n, 2), np.float32)
        for i in range(self.n):
            actions[i] = self._act_one(i, robots, world_v, obstacles)
        return actions

    # -- internals ---------------------------------------------------------
    def _heading(self, i, state_theta, v):
        use_velocity = self.cfg.heading == "velocity" or (
            self.cfg.heading == "auto" and self.modes[i] == "omni"
        )
        if not use_velocity:
            return state_theta
        if np.hypot(v[0], v[1]) > 0.05:      # holonomic robots have no meaningful yaw
            self._last_heading[i] = np.arctan2(v[1], v[0])
        return self._last_heading[i]

    def _act_one(self, i, robots, world_v, obstacles):
        cfg = self.cfg
        p, v = robots[i, :2], world_v[i]
        goal = robots[i, 3:5]
        r_self = robots[i, 7] + cfg.radius_margin
        theta = self._heading(i, robots[i, 2], v)

        state6 = build_self_state(
            v[0], v[1], theta, goal[0], goal[1], p[0], p[1], r_self,
            v_max=float(self._v_max[i]), arrival_thresh=cfg.arrival_threshold,
        )
        if state6[2] == 0.0 and state6[3] == 0.0:      # arrived: hold still
            return np.zeros(2, np.float32)

        records = []
        for j in range(self.n):
            if j != i and is_in_neighbor_region(p, robots[j, :2], cfg.neighbor_region):
                records.append(
                    neighbor_features(p, v, r_self, robots[j, :2], world_v[j],
                                      robots[j, 7], reciprocal=True)
                )
        for ox, oy, ovx, ovy, orad in obstacles:
            if is_in_neighbor_region(p, (ox, oy), cfg.neighbor_region):
                records.append(
                    neighbor_features(p, v, r_self, (ox, oy), (ovx, ovy), orad, reciprocal=False)
                )

        a_inc = predict_action(
            self.model, state6, select_neighbors(records, cfg.max_neighbors), self.device,
            std_factor=cfg.std_factor, deterministic=cfg.deterministic,
        )
        vn = cfg.mu * np.clip(a_inc, -1.0, 1.0) + v
        max_speed = self._v_max[i]
        if self.modes[i] == "diff":
            cmd = omni_to_diff(
                vn[0], vn[1], float(robots[i, 2]),
                v_max=float(max_speed), w_max=float(self._high[i, 1]),
                guarantee_time=cfg.guarantee_time,
            )
        else:
            speed = float(np.linalg.norm(vn))
            if speed > max_speed:
                vn *= max_speed / speed
            cmd = world_velocity_to_omni_command(
                float(vn[0]),
                float(vn[1]),
                float(robots[i, 2]),
            )
        return np.clip(np.asarray(cmd, np.float32), self._low[i], self._high[i])