"""Observation and kinematics layer for the pretrained RL-RVO policy.

Torch-free on purpose: everything here is plain numpy so it can be unit-tested
and compared against the original ``rl_rvo_nav`` code without a GPU stack.

The feature layout is a port of the *code* the checkpoint was trained with
(``gym_env/envs/ir_gym.py::observation`` and ``rvo_inter.py::config_vo_circle2``
in hanruihua/rl_rvo_nav), not of the paper's notation.

Input vector fed to the network (all rounded to 2 decimals):

    [ vx, vy, vxd, vyd, theta, radius,                      # 6  self state
      (vpx, vpy, cos_l, sin_l, cos_r, sin_r, dist, risk)    # 8  per neighbor
      ... up to 5 neighbors ]                               # variable length
"""

from __future__ import annotations

import math
import warnings

import numpy as np

# --- Constants of the pretrained checkpoint (see pre_train.txt / policy_test.py)
NEIGHBOR_REGION = 4.0      # args.neighbors_region
MAX_NEIGHBORS = 5          # args.neighbors_num
MAX_COLLISION_TIME = 5.0   # rvo_inter.ctime_threshold
TE_OFFSET = 0.2            # 1 / (t_e + 0.2)
STATE_DIM = 6
NEIGHBOR_DIM = 8


def wrap_to_pi(theta: float) -> float:
    if theta > math.pi:
        theta -= 2 * math.pi
    if theta < -math.pi:
        theta += 2 * math.pi
    return theta


# ---------------------------------------------------------------------------
# Robot kinematics (IR-Sim objects)
# ---------------------------------------------------------------------------
def get_robot_mode(robot) -> str:
    """Return ``'diff'`` or ``'omni'``; refuse kinematics the policy can't drive."""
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
            if val not in ("", "none"):
                raise NotImplementedError(
                    f"RL-RVO only supports 'diff' and 'omni' robots, got {val!r}."
                )
    warnings.warn("Could not detect robot kinematics; assuming 'diff'.", stacklevel=2)
    return "diff"


def get_world_velocity(robot, mode: str):
    """Velocity in the world frame (what ``vel_omni`` was in the original sim)."""
    vel = np.asarray(robot.velocity, dtype=np.float64).reshape(-1)
    if mode == "diff":
        if vel.size < 1:
            raise ValueError("A differential-drive robot has no linear velocity.")
        theta = float(np.asarray(robot.state).reshape(-1)[2])
        return float(vel[0] * np.cos(theta)), float(vel[0] * np.sin(theta))
    if vel.size < 2:
        raise ValueError("A holonomic robot must expose two velocity components.")
    theta = float(np.asarray(robot.state).reshape(-1)[2])
    cosine, sine = np.cos(theta), np.sin(theta)
    return (
        float(cosine * vel[0] - sine * vel[1]),
        float(sine * vel[0] + cosine * vel[1]),
    )


def world_velocity_to_omni_command(vx: float, vy: float, theta: float):
    """Convert a world-frame velocity to IR-Sim's forward/lateral command."""
    cosine, sine = np.cos(theta), np.sin(theta)
    return (
        float(cosine * vx + sine * vy),
        float(-sine * vx + cosine * vy),
    )


def omni_to_diff(
    vx, vy, theta, *, v_max, w_max, guarantee_time=0.2, tolerance=0.1, mini_speed=0.02
):
    """Port of ``mobile_robot.omni2diff``: world velocity -> (v, omega)."""
    speed = min(math.hypot(vx, vy), v_max)
    diff = wrap_to_pi(theta - math.atan2(vy, vx))
    if -tolerance < diff < tolerance:
        w = 0.0
    else:
        w = min(-diff / guarantee_time, w_max)
    v = max(speed * math.cos(diff), 0.0)
    if speed <= mini_speed:
        v = w = 0.0
    return float(np.round(v, 2)), float(np.round(w, 2))


# ---------------------------------------------------------------------------
# Self state
# ---------------------------------------------------------------------------
def desired_velocity(position, goal, v_max, arrival_thresh):
    """``cal_des_vel_omni``: full speed straight to the goal, 0 once arrived."""
    dx, dy = goal[0] - position[0], goal[1] - position[1]
    d = math.hypot(dx, dy)
    if d > arrival_thresh:
        return v_max * dx / d, v_max * dy / d
    return 0.0, 0.0


def build_self_state(
    vx, vy, theta, gx, gy, px, py, radius, v_max=1.0, arrival_thresh=0.2
):
    """[vx, vy, vxd, vyd, theta, radius].

    NOTE the order: the checkpoint was trained with
    ``concat([cur_vel, des_vel, radian, radius])`` (ir_gym.py), i.e. theta sits
    *after* the desired velocity, unlike the paper's o_self notation.
    ``radius`` must be the *collision* radius (physical + margin).
    """
    vxd, vyd = desired_velocity((px, py), (gx, gy), v_max, arrival_thresh)
    return np.array([vx, vy, vxd, vyd, theta, radius], dtype=np.float32)


# ---------------------------------------------------------------------------
# Neighbor features
# ---------------------------------------------------------------------------
def expected_collision_time(rel_x, rel_y, rel_vx, rel_vy, R):
    """Port of ``reciprocal_vel_obs.cal_exp_tim`` (rel = self - other)."""
    a = rel_vx**2 + rel_vy**2
    b = 2 * rel_x * rel_vx + 2 * rel_y * rel_vy
    c = rel_x**2 + rel_y**2 - R**2
    if c <= 0:
        return 0.0
    disc = b * b - 4 * a * c
    if disc <= 0 or a == 0:
        return math.inf
    sq = math.sqrt(disc)
    t1, t2 = (-b + sq) / (2 * a), (-b - sq) / (2 * a)
    t3 = t1 if t1 >= 0 else math.inf
    t4 = t2 if t2 >= 0 else math.inf
    return min(t3, t4)


def neighbor_features(
    p_self,
    v_self,
    r_self,
    p_other,
    v_other,
    r_other,
    *,
    reciprocal: bool,
    action=(0.0, 0.0),
    ctime_threshold=MAX_COLLISION_TIME,
):
    """One 8-D neighbor record, ported from ``rvo_inter.config_vo_circle2``.

    ``action`` is the candidate velocity used for the risk term. The original
    ``observation()`` calls ``config_vo_inf`` with its default ``action=0``, so
    the checkpoint saw the risk of a *stopped* robot — keep the default.
    ``reciprocal=False`` selects plain VO (obstacles); a neighbor that is
    standing still is also treated as VO, exactly like the original.
    """
    x, y = float(p_self[0]), float(p_self[1])
    vx, vy = float(v_self[0]), float(v_self[1])
    mx, my = float(p_other[0]), float(p_other[1])
    mvx, mvy = float(v_other[0]), float(v_other[1])
    ax, ay = float(action[0]), float(action[1])

    if mvx == 0.0 and mvy == 0.0:
        reciprocal = False

    R = r_self + r_other
    real_dis = math.hypot(y - my, x - mx)
    dis = max(real_dis, R)                      # clamp when already touching
    half_angle = math.asin(min(R / dis, 1.0)) if dis > 0 else math.pi / 2
    angle = math.atan2(my - y, mx - x)
    left = wrap_to_pi(angle + half_angle)
    right = wrap_to_pi(angle - half_angle)

    if reciprocal:
        apex = ((vx + mvx) / 2, (vy + mvy) / 2)
        rel_vx, rel_vy = 2 * ax - mvx - vx, 2 * ay - mvy - vy
    else:
        apex = (mvx, mvy)
        rel_vx, rel_vy = ax - mvx, ay - mvy

    rel = (ax - apex[0], ay - apex[1])
    cross_l = math.cos(left) * rel[1] - rel[0] * math.sin(left)
    cross_r = math.cos(right) * rel[1] - rel[0] * math.sin(right)
    inside_cone = cross_l <= 0 and cross_r >= 0

    exp_time = math.inf
    if inside_cone:
        t = expected_collision_time(x - mx, y - my, rel_vx, rel_vy, R)
        if t < ctime_threshold:
            exp_time = t

    return np.array(
        [
            apex[0], apex[1],
            math.cos(left), math.sin(left),
            math.cos(right), math.sin(right),
            real_dis - r_other,
            1.0 / (exp_time + TE_OFFSET),
        ],
        dtype=np.float32,
    )


def is_in_neighbor_region(p_self, p_other, region=NEIGHBOR_REGION):
    d = float(
        np.linalg.norm(np.asarray(p_other, np.float64) - np.asarray(p_self, np.float64))
    )
    return 0.0 < d <= region


def select_neighbors(records, max_neighbors=MAX_NEIGHBORS):
    """Order and cap the neighbor sequence exactly like ``config_vo_inf``.

    The original sorts by (risk ascending, distance descending) and keeps the
    *last* ``max_neighbors`` — so the most dangerous neighbor comes **last**.
    Sequence order matters for the bidirectional GRU, so don't reverse it.
    """
    if not records or max_neighbors == 0:
        return np.zeros((1, NEIGHBOR_DIM), dtype=np.float32)
    ordered = sorted(records, key=lambda r: (-float(r[7]), float(r[6])), reverse=True)
    return np.stack(ordered[-max_neighbors:]).astype(np.float32)