"""Onboard converter: a single method commanding a team with omni AND diff robots.

Each method plans in a single kinematics: ORCA, RVO, VO, and AVOCADO return [forward, lateral]
(omni); S-ORCA, NH-ORCA, DD-AVOCADO, DWA, Heter-CA, and the DRL policies return [v, w] (diff). In a
mixed YAML (scenario 1), each robot of the other kinematics gets a converter, which plays the role
of the low-level controller of a real robot:

    method --[command in its kinematics]--> converter --[robot command]--> IR-Sim

The converter replaces ``robot.kf``, the extension point of IR-Sim for kinematics. For the method,
the team becomes homogeneous (``kinematics``, ``velocity``, ``vel_min``, and ``vel_max`` become the
ones of its kinematics), so planners, policies, and sensors do not need to know that the team is
mixed. The motion is still integrated by the kinematics of the YAML, within the limits of the
YAML.
"""

from __future__ import annotations

from math import copysign, hypot
from typing import Any

import numpy as np
from irsim.lib import KinematicsHandler
from irsim.util.util import WrapToPi

# Distance (m) from the axle of the diff robot to the point that follows the requested velocity.
# The center deviates at most LOOKAHEAD from the path of that point, and the planners see the
# converted robot with its radius enlarged by that value (``tracking_error``), as in NH-ORCA. It
# must be larger than v_max * dt / 2 (0.075 m in the benchmark) so the heading does not oscillate.
LOOKAHEAD = 0.1
# Below this speed (m/s) the command is treated as "stopped" (same value as IR-Sim).
MIN_SPEED = 0.02
# w_max (rad/s) of an omni robot commanded as diff, if the scenario has no diff robot.
DEFAULT_YAW_RATE = 1.5


class OnboardConverter(KinematicsHandler):
    """Base: accepts commands in another kinematics and keeps the real kinematics of the robot."""

    def __init__(self, robot: Any, command_kinematics: str) -> None:
        super().__init__(command_kinematics, robot.kf.noise, robot.kf.alpha)
        self.drive = robot.kf
        self.drive_min = np.array(robot.vel_min, dtype=np.float64).reshape(-1)
        self.drive_max = np.array(robot.vel_max, dtype=np.float64).reshape(-1)
        # Non-null converted commands and, of these, the ones that had to be reduced.
        self.conversions = 0
        self.saturated = 0

    @staticmethod
    def _set_command_limits(robot: Any, low: list[float], high: list[float]) -> None:
        """Limits seen by the method and by the Gymnasium action space."""
        robot.vel_min = robot.info.vel_min = np.array(low, dtype=np.float64).reshape(2, 1)
        robot.vel_max = robot.info.vel_max = np.array(high, dtype=np.float64).reshape(2, 1)


class OmniCommandedDiff(OnboardConverter):
    """Differential robot that accepts [forward, lateral] (holonomic methods).

    Controlled point: the requested velocity is imposed on the point LOOKAHEAD ahead of the axle,
    which gives v = forward and w = lateral / LOOKAHEAD. If [v, w] exceeds the limits of the
    robot, both are reduced by the same factor, which preserves the direction of motion. If the
    point would have to move backward and the robot does not reverse, the robot turns in place.
    """

    def __init__(self, robot: Any) -> None:
        super().__init__(robot, "omni")
        self._executed = np.zeros((2, 1))
        speed = float(self.drive_max[0])
        self._set_command_limits(robot, [-speed, -speed], [speed, speed])

    def to_drive_command(self, forward: float, lateral: float) -> tuple[np.ndarray, bool]:
        """[forward, lateral] -> ([v, w] always feasible, did it have to be reduced?)."""
        if hypot(forward, lateral) < MIN_SPEED:
            return np.zeros(2), False
        v_min, (v_max, w_max) = self.drive_min[0], self.drive_max
        if forward < 0.0 <= v_min:
            return np.array([0.0, copysign(w_max, lateral)]), True
        command = np.array([forward, lateral / LOOKAHEAD])
        limits = np.array([v_max if forward >= 0.0 else -v_min, w_max])
        excess = max(1.0, float(np.max(np.abs(command) / limits)))
        return command / excess, excess > 1.0 + 1e-6  # floating-point tolerance

    def step(self, state: np.ndarray, velocity: np.ndarray, step_time: float) -> np.ndarray:
        forward, lateral = float(velocity[0, 0]), float(velocity[1, 0])
        command, reduced = self.to_drive_command(forward, lateral)
        self.conversions += int(hypot(forward, lateral) >= MIN_SPEED)
        self.saturated += int(reduced)
        self._executed = command.reshape(2, 1)
        return self.drive.step(state, self._executed, step_time)

    def velocity_to_xy(self, state: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        """Velocity executed in the world (not the requested one), the one the other robots see."""
        if not np.any(velocity):  # stopped: IR-Sim zeroes the velocity of a robot that collided
            return np.zeros((2, 1))
        return self.drive.velocity_to_xy(state, self._executed)


class DiffCommandedOmni(OnboardConverter):
    """Omni robot that accepts [v, w] (differential and DRL methods).

    An omni robot moves forward while it turns, so it reproduces exactly the motion of a
    differential one. The ``omni`` model of IR-Sim has no yaw: the translation stays with it and
    the heading is integrated here, with the w_max of the differential robots of the scenario.
    """

    def __init__(self, robot: Any, yaw_rate: float) -> None:
        super().__init__(robot, "diff")
        self._set_command_limits(
            robot,
            [float(self.drive_min[0]), -yaw_rate],
            [float(self.drive_max[0]), yaw_rate],
        )

    def step(self, state: np.ndarray, velocity: np.ndarray, step_time: float) -> np.ndarray:
        v, w = float(velocity[0, 0]), float(velocity[1, 0])
        self.conversions += int(abs(v) >= MIN_SPEED or w != 0.0)
        next_state = self.drive.step(state, np.array([[v], [0.0]]), step_time)
        next_state[2, 0] = WrapToPi(float(state[2, 0]) + w * step_time)
        return next_state


def install_onboard_converters(sim: Any, command_kinematics: str) -> None:
    """Makes every robot of ``sim`` accept commands in ``command_kinematics``.

    Robots that already have that kinematics do not change at all.
    """
    yaw_rates = [float(r.vel_max[1, 0]) for r in sim.robot_list if r.kinematics == "diff"]
    for robot in sim.robot_list:
        if robot.kinematics == command_kinematics:
            continue
        if (robot.kinematics, command_kinematics) == ("diff", "omni"):
            robot.kf = OmniCommandedDiff(robot)
        elif (robot.kinematics, command_kinematics) == ("omni", "diff"):
            robot.kf = DiffCommandedOmni(robot, max(yaw_rates, default=DEFAULT_YAW_RATE))
        else:
            raise ValueError(
                f"No converter from {command_kinematics!r} to {robot.kinematics!r} robots."
            )


def has_converter(robot: Any) -> bool:
    return isinstance(getattr(robot, "kf", None), OnboardConverter)


def tracking_error(robot: Any) -> float:
    """Largest distance (m) between the robot center and the path the method asked for."""
    return LOOKAHEAD if isinstance(getattr(robot, "kf", None), OmniCommandedDiff) else 0.0


def drive_kinematics(robot: Any) -> str:
    """Real kinematics of the robot (the one of the YAML), with or without a converter."""
    return str(robot.kf.drive.name if has_converter(robot) else robot.kinematics).lower()


def conversion_counts(sim: Any) -> tuple[int, int]:
    """(converted commands, commands that had to be reduced) in the episode."""
    converters = [robot.kf for robot in sim.robot_list if has_converter(robot)]
    return sum(c.conversions for c in converters), sum(c.saturated for c in converters)
