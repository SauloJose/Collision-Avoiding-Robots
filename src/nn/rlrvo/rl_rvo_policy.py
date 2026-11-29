"""Reusable RL-RVO (Han et al., RA-L 2022) policy for non-holonomic IR-Sim Gymnasium envs.

Usage::

    env = IRSimGymEnv("world.yaml")
    policy = RLRVOPolicy(env, "checkpoints/pre_train.pt")
    obs, _ = env.reset()
    policy.reset()
    while True:
        obs, r, term, trunc, info = env.step(policy.act(obs))

``act(obs) -> (n_robots, 2)`` array in the differential-drive command space ``[v, omega]``.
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

from src.scene import Obstacles, read_obstacles, update_moving

from .project.drl_rvo_nav import policy_rnn_ac as policy_module
from .rl_rvo_obs import (
    MAX_COLLISION_TIME,
    MAX_NEIGHBORS,
    NEIGHBOR_REGION,
    build_self_state,
    clip_segment,
    get_robot_mode,
    get_world_velocity,
    is_in_neighbor_region,
    line_features,
    neighbor_features,
    omni_to_diff,
    select_neighbors,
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

    neighbor_region: float = NEIGHBOR_REGION       # m, args.neighbors_region
    max_neighbors: int = MAX_NEIGHBORS             # args.neighbors_num
    ctime_threshold: float = MAX_COLLISION_TIME    # rvo_inter.ctime_threshold
    # The policy was trained/tested on a robot radius INFLATED by radius_exp
    # (0.2 m in policy_test_world.yaml): own radius = physical + margin, while
    # neighbors enter with their physical radius.
    radius_margin: float = 0.2
    arrival_threshold: float = 0.2                 # goal_threshold in policy_test.py
    v_max: float | None = 1.5                      # Maximum linear speed in m/s
    mu: float = 1.0                                # acceler_vel: v_cmd = mu * a + v
    std_factor: float = 1e-5                       # policy_test.py
    deterministic: bool = True                     # use the Gaussian mean, skip sampling
    guarantee_time: float = 0.2                    # omni2diff heading-correction time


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
    """Wraps checkpoint + observation building + differential-drive conversion."""

    def __init__(
        self, env, checkpoint=DEFAULT_CHECKPOINT, *, device="cpu", config=None, perception=None
    ):
        self.cfg = config or RLRVOConfig()
        self.perception = perception
        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            print("[rl-rvo] CUDA requested but unavailable; using CPU.")
            device = "cpu"
        self.device = torch.device(device)
        self._env = getattr(env, "unwrapped", env)
        robots = self._env.sim.robot_list
        self.n = len(robots)
        for r in robots:
            get_robot_mode(r)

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
        self.reset()

    # -- planner interface -------------------------------------------------
    def reset(self):
        """Start of an episode: the map is read again."""
        self._obstacles = None

    def act(self, observation) -> np.ndarray:
        robots = np.asarray(observation["robots"], np.float64)
        if robots.shape[0] != self.n:
            raise ValueError(f"Expected {self.n} robots, got {robots.shape[0]}.")

        # Never cache robot objects: IRSimGymEnv rebuilds the sim on reset.
        sim = self._env.sim
        world_v = np.array([get_world_velocity(r) for r in sim.robot_list], np.float64)
        if self._obstacles is None:
            self._obstacles = read_obstacles(sim)
        else:
            self._obstacles = update_moving(sim, self._obstacles)
        obstacles = self._obstacles

        noisy = self.perception is not None and self.perception.enabled
        if noisy:
            seen_pos, seen_vel = self.perception.observe_per_observer(
                np.concatenate([robots[:, :2], obstacles.moving_pos]),
                np.concatenate([world_v, obstacles.moving_vel]),
                self.n,
            )
        actions = np.zeros((self.n, 2), np.float32)
        for i in range(self.n):
            positions, velocities, around = robots[:, :2], world_v, obstacles
            if noisy:
                positions, velocities = seen_pos[i, : self.n], seen_vel[i, : self.n]
                around = obstacles._replace(
                    moving_pos=seen_pos[i, self.n :], moving_vel=seen_vel[i, self.n :]
                )
            actions[i] = self._act_one(i, robots, positions, velocities, around)
        return actions

    # -- internals ---------------------------------------------------------
    def _records(self, i: int, robots, positions, velocities, obstacles: Obstacles, r_self: float):
        """Neighbor records: robots (RVO), circles (VO) and polygon edges (lines).

        The expected collision time is the one "under the current velocity", as the paper
        defines it. The authors' code uses the last requested velocity instead.
        """
        cfg = self.cfg
        p, v = positions[i], velocities[i]
        action = v
        records = []
        for j in range(self.n):
            if j != i and is_in_neighbor_region(p, positions[j], cfg.neighbor_region):
                records.append(
                    neighbor_features(
                        p, v, r_self, positions[j], velocities[j], robots[j, 7],
                        reciprocal=True, action=action, ctime_threshold=cfg.ctime_threshold,
                    )
                )
        still = np.zeros((len(obstacles.circle_pos), 2))
        for center, velocity, size in zip(
            np.concatenate([obstacles.circle_pos, obstacles.moving_pos]),
            np.concatenate([still, obstacles.moving_vel]),
            np.concatenate([obstacles.circle_radii, obstacles.moving_radii]),
        ):
            if is_in_neighbor_region(p, center, cfg.neighbor_region):
                records.append(
                    neighbor_features(
                        p, v, r_self, center, velocity, size,
                        reciprocal=False, action=action, ctime_threshold=cfg.ctime_threshold,
                    )
                )
        for polygon in obstacles.polygons:
            for k in range(len(polygon) if len(polygon) > 2 else 1):
                part = clip_segment(
                    p, polygon[k], polygon[(k + 1) % len(polygon)], cfg.neighbor_region
                )
                if part is not None:
                    records.append(line_features(p, r_self, *part, action=action))
        return records

    def _act_one(self, i: int, robots, positions, velocities, obstacles: Obstacles) -> np.ndarray:
        cfg = self.cfg
        p, v = positions[i], velocities[i]
        theta = float(robots[i, 2])
        goal = robots[i, 3:5]
        r_self = round(float(robots[i, 7]) + cfg.radius_margin, 2)

        state6 = build_self_state(
            v[0], v[1], theta, goal[0], goal[1], p[0], p[1], r_self,
            v_max=float(self._v_max[i]), arrival_thresh=cfg.arrival_threshold,
        )
        if state6[2] == 0.0 and state6[3] == 0.0:      # arrived: hold still
            return np.zeros(2, np.float32)

        records = self._records(i, robots, positions, velocities, obstacles, r_self)
        a_inc = predict_action(
            self.model, state6, select_neighbors(records, cfg.max_neighbors), self.device,
            std_factor=cfg.std_factor, deterministic=cfg.deterministic,
        )
        vn = cfg.mu * np.clip(a_inc, -1.0, 1.0) + v
        cmd = omni_to_diff(
            float(vn[0]),
            float(vn[1]),
            theta,
            v_max=float(self._v_max[i]),
            w_max=float(self._high[i, 1]),
            guarantee_time=cfg.guarantee_time,
        )
        return np.clip(np.asarray(cmd, np.float32), self._low[i], self._high[i])