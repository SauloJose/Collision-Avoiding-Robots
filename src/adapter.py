"""Connects a geometric planner to IR-Sim: reads the world, calls the planner, returns commands.

The type of the planner comes from its interface:

* ``compute_velocity``: holonomic planner (ORCA, RVO, VO, AVOCADO). Returns world velocities,
  converted into the [forward, lateral] command of each robot;
* ``compute_control``: differential planner (S-ORCA, NH-ORCA, DD-AVOCADO, DWA, Heter-CA). Returns
  [v, w].

Two optional methods of the planner: ``compute_controls``, which decides for the whole team at once
when there is no perception noise (DD-AVOCADO), and ``sense``, which reads its LiDAR (Heter-CA).

``obstacle_source`` is optional and off by default. It has ``reset()``,
``sense(sim)``, and ``observe(index, positions, radii, obstacles)``, which returns the ``Obstacles`` that robot
``index`` identifies in place of the true ones. The rest of the decision is the same.

The commands leave as the method asked for them, without saturation: the environment is the one
that saturates, and the benchmark measures the kinematic violation before that.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.onboard_converter import tracking_error
from src.scene import (
    Obstacles,
    goal,
    heading,
    position,
    radius,
    read_obstacles,
    update_moving,
    velocity,
    world_to_command,
)


# The planners see the robots and the moving obstacles 10% larger. The papers only guarantee
# zero distance between discs, and here a touch caused by rounding already counts as a collision.
# The value comes from the code of AVOCADO's authors, for their method and their ORCA baseline.
RADIUS_FACTOR = 1.1


class IRSimAdapter:
    def __init__(
        self,
        planner: Any,
        *,
        perception: Any = None,
        radius_factor: float = RADIUS_FACTOR,
        obstacle_source: Any = None,
    ) -> None:
        if obstacle_source is not None and getattr(planner, "identifies_obstacles", False):
            raise ValueError(f"{type(planner).__name__} already identifies the obstacles by itself.")
        self.planner = planner
        self.perception = perception
        self.obstacle_source = obstacle_source
        self.radius_factor = float(radius_factor)
        self._obstacles: Obstacles | None = None
        self._sensed = False

    def reset(self, seed: int | None = None) -> None:
        """New episode: reads the map again and clears the internal state of the planner."""
        self._obstacles = None
        self._sensed = False
        self.planner.reset(seed)
        if self.obstacle_source is not None:
            self.obstacle_source.reset()

    def sense(self, sim: Any) -> None:
        """Reads the sensor of the planner, if it has one, before the decision of this step.

        ``act`` does it when nobody did. Apart from it, the benchmark keeps the simulation of the
        sensor out of the decision time.
        """
        read_sensor = getattr(self.planner, "sense", None)
        if read_sensor is not None:
            read_sensor(sim)
        if self.obstacle_source is not None:
            self.obstacle_source.sense(sim)
        self._sensed = True

    def act(self, sim: Any, observation: Any = None) -> np.ndarray:
        """Commands (N, 2) in the native kinematics of the planner."""
        del observation  # the state comes from the simulator
        if not self._sensed:
            self.sense(sim)
        self._sensed = False
        robots = sim.robot_list
        obstacles = self._read_obstacles(sim)
        positions = np.stack([position(robot) for robot in robots])
        velocities = np.stack([velocity(robot) for robot in robots])
        goals = np.stack([goal(robot) for robot in robots])
        radii = np.array([self.radius_factor * radius(r) + tracking_error(r) for r in robots])
        views = self._views(positions, velocities, obstacles)
        noisy = views is not None
        if self.obstacle_source is not None:
            views = [
                (p, v, self.obstacle_source.observe(i, p, radii, o))
                for i, (p, v, o) in enumerate(views or [(positions, velocities, obstacles)] * len(robots))
            ]

        if hasattr(self.planner, "compute_control"):
            return self._controls(
                robots, positions, velocities, goals, radii, obstacles, views, noisy
            )
        if views is None:
            world = self.planner.compute_velocities(positions, velocities, goals, radii, obstacles)
        else:
            world = np.stack(
                [
                    self.planner.compute_velocity(i, *view[:2], goals, radii, view[2])
                    for i, view in enumerate(views)
                ]
            )
        return np.stack([world_to_command(r, v) for r, v in zip(robots, world)])

    def _controls(
        self, robots, positions, velocities, goals, radii, obstacles, views, noisy
    ) -> np.ndarray:
        thetas = np.array([heading(robot) for robot in robots])
        commands = np.stack(
            [np.asarray(robot.velocity, dtype=np.float64).reshape(-1)[:2] for robot in robots]
        )
        # NH-ORCA uses the planned holonomic velocities, which the robots communicate to each other.
        current_velocities = getattr(self.planner, "current_velocities", None)
        if current_velocities is not None:
            stopped = np.array([bool(getattr(r, "stop_flag", False)) for r in robots])
            velocities = current_velocities(velocities, stopped)

        compute_controls = getattr(self.planner, "compute_controls", None)
        if views is None and compute_controls is not None:
            return compute_controls(positions, thetas, velocities, commands, goals, radii, obstacles)

        controls = np.empty((len(robots), 2))
        for i in range(len(robots)):
            seen = (positions, velocities, commands, obstacles)
            if views is not None and not noisy:  # only the obstacles change from robot to robot
                seen = (positions, velocities, commands, views[i][2])
            elif noisy:
                # Of the others, the robot only knows the position and the velocity it perceived;
                # its own position (seen_pos[i]) has the localization error.
                seen_pos, seen_vel, seen_obstacles = views[i]
                seen_vel = np.where(np.arange(len(robots))[:, None] == i, velocities, seen_vel)
                forward = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
                seen_commands = np.stack(
                    [np.sum(seen_vel * forward, axis=1), np.zeros(len(robots))], axis=1
                )
                seen_commands[i] = commands[i]
                seen = (seen_pos, seen_vel, seen_commands, seen_obstacles)
            controls[i] = self.planner.compute_control(
                i, seen[0], thetas, seen[1], seen[2], goals, radii, seen[3]
            )
        return controls

    def _read_obstacles(self, sim: Any) -> Obstacles:
        """The static ones are read once per episode; the moving ones, at every step."""
        if self._obstacles is None:
            self._obstacles = read_obstacles(sim)
        else:
            self._obstacles = update_moving(sim, self._obstacles)
        obstacles = self._obstacles
        return obstacles._replace(moving_radii=self.radius_factor * obstacles.moving_radii)

    def _views(self, positions, velocities, obstacles):
        """What each robot perceives: [(positions, velocities, obstacles)], or None without noise."""
        if self.perception is None or not self.perception.enabled:
            return None
        n = len(positions)
        seen_pos, seen_vel = self.perception.observe_per_observer(
            np.concatenate([positions, obstacles.moving_pos]),
            np.concatenate([velocities, obstacles.moving_vel]),
            n,
        )
        return [
            (p[:n], v[:n], obstacles._replace(moving_pos=p[n:], moving_vel=v[n:]))
            for p, v in zip(seen_pos, seen_vel)
        ]
