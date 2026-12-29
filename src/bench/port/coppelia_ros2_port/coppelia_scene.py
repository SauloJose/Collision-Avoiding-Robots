"""Builds the scene of an episode in CoppeliaSim, moves its bodies, and reads them back.

Everything is created by code, from the geometry of the mirror world, under one object called
``/HeDCA``. The next run deletes it and builds another one; the rest of the scene is not touched.
"""

from __future__ import annotations

import math
from time import monotonic, sleep
from typing import Any

import numpy as np
import shapely

from coppelia_ros2_port.kinematics import (
    diff_drive_wheel_speeds,
    limit_wheel_speeds,
    planar_pose,
    pose_yaw,
)
from coppelia_ros2_port.world import BodyState, MirrorWorld
from src.onboard_converter import drive_kinematics
from src.scene import final_goal, heading, is_circle, line_points, position, radius, vertices

ROOT_NAME = "HeDCA"
HEIGHT = 0.3  # m, of robots and obstacles: the methods only see the plane
COLORS = {"diff": [0.15, 0.35, 0.9], "omni": [0.15, 0.7, 0.25]}
MOVING_COLOR, STATIC_COLOR, GOAL_COLOR = [0.9, 0.15, 0.1], [0.25, 0.25, 0.28], [0.95, 0.8, 0.1]
FLOOR_COLOR = [0.85, 0.85, 0.85]

# Wheeled robot. The wheels stay inside the footprint of the YAML.
WHEEL_RADIUS, WHEEL_WIDTH = 0.05, 0.02  # m
WHEEL_TRACK = 0.8  # distance between the wheels / width of the robot
CASTER_RADIUS, CASTER_OFFSET = 0.04, 0.6  # m; distance to the center / half length
BODY_CLEARANCE = 0.03  # m, between the body and the floor
BODY_DENSITY, WHEEL_DENSITY = 300.0, 3000.0  # kg/m3
MOTOR_TORQUE = 1.0  # N m
MAX_WHEEL_SPEED = 45.0  # rad/s


class CoppeliaScene:
    """Implements ``episode.Scene`` with the ZMQ Remote API.

    ``physics_dt`` is the step of CoppeliaSim; several of them fit in one step of the scenario.
    """

    def __init__(
        self, host: str = "localhost", port: int = 23000, physics_dt: float = 0.05
    ) -> None:
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        self._client = RemoteAPIClient(host=host, port=port)
        self.sim: Any = self._client.require("sim")
        self.physics_dt = float(physics_dt)
        self._frames: dict[str, int] = {}  # object whose pose is the one of the body
        self._wheels: dict[str, tuple[int, int, float]] = {}  # joints, distance between wheels
        self._root = -1
        self._running = False

    # ---------- construction ----------
    def build(self, world: MirrorWorld, wheeled: set[str]) -> None:
        sim = self.sim
        substeps = world.dt / self.physics_dt
        if substeps < 0.999 or abs(substeps - round(substeps)) > 1e-6:
            raise ValueError(f"The step of the scenario ({world.dt} s) must be N x physics_dt.")
        self._remove_previous()
        self._root = sim.createDummy(0.01)
        sim.setObjectAlias(self._root, ROOT_NAME)
        self._add_floor(world)
        for i, obstacle in enumerate(world.static):
            for part in self._shapes(obstacle, heading(obstacle)):
                pose = planar_pose(*position(obstacle), heading(obstacle))
                self._finish(part, f"static_{i}", STATIC_COLOR, pose)
        for i, robot in enumerate(world.robots):
            self._add_goal(i, final_goal(robot))
        for name, body, state in zip(world.names, world.bodies, world.states()):
            if name in wheeled:
                self._add_wheeled(name, body, state)
            else:
                color = MOVING_COLOR if body in world.moving else COLORS[drive_kinematics(body)]
                self._add_kinematic(name, body, state, color)

        sim.setInt32Param(sim.intparam_dynamic_engine, sim.physics_bullet)
        sim.setFloatParam(sim.floatparam_simulation_time_step, self.physics_dt)
        sim.setStepping(True)
        sim.startSimulation()
        self._running = True

    def _remove_previous(self) -> None:
        sim = self.sim
        previous = sim.getObject(f"/{ROOT_NAME}", {"noError": True})
        if sim.getSimulationState() != sim.simulation_stopped:
            if previous == -1:  # not a simulation of this port
                raise RuntimeError("CoppeliaSim is running another simulation. Stop it first.")
            self._stop()
        if previous != -1:
            sim.removeObjects(sim.getObjectsInTree(previous))

    def _add_floor(self, world: MirrorWorld) -> None:
        outlines = [body.geometry.bounds for body in world.sim.objects]
        goals = [(*final_goal(robot), *final_goal(robot)) for robot in world.robots]
        limits = np.array([*outlines, *goals])
        low, high = limits[:, :2].min(axis=0) - 1.0, limits[:, 2:].max(axis=0) + 1.0
        size, center = high - low, (low + high) / 2.0
        floor = self.sim.createPrimitiveShape(
            self.sim.primitiveshape_cuboid, [float(size[0]), float(size[1]), 0.1]
        )
        self._finish(floor, "floor", FLOOR_COLOR, planar_pose(*center, 0.0, z=-0.05))

    def _add_goal(self, index: int, goal: np.ndarray) -> None:
        marker = self.sim.createPrimitiveShape(
            self.sim.primitiveshape_cylinder, [0.2, 0.2, 0.004]
        )
        self._finish(
            marker, f"goal_{index}", GOAL_COLOR, planar_pose(*goal, 0.0, z=0.002), solid=False
        )

    def _shapes(self, body: Any, theta: float) -> list[int]:
        """Shapes of a body, around its own origin: a cylinder, or prisms over its outline."""
        if is_circle(body):
            size = 2.0 * radius(body)
            shape = self.sim.createPrimitiveShape(
                self.sim.primitiveshape_cylinder, [size, size, HEIGHT]
            )
            self.sim.setObjectPose(shape, planar_pose(0.0, 0.0, 0.0, z=HEIGHT / 2.0))
            return [shape]
        cosine, sine = math.cos(theta), math.sin(theta)
        to_body = np.array([[cosine, -sine], [sine, cosine]])  # row vectors: p @ R(theta)
        if body.shape == "linestring":
            points = (line_points(body) - position(body)) @ to_body
            outline = shapely.LineString(points).buffer(0.01, cap_style="flat", join_style="mitre")
        else:
            outline = shapely.Polygon((vertices(body) - position(body)) @ to_body)
        return [self._prism(np.array(outline.exterior.coords)[:-1], outline)]

    def _prism(self, corners: np.ndarray, outline: Any) -> int:
        """Mesh between z = 0 and z = HEIGHT. The outline does not have to be convex."""
        if not shapely.is_ccw(shapely.LinearRing(corners)):
            corners = corners[::-1]
        n = len(corners)
        points = [[*map(float, c), z] for z in (0.0, HEIGHT) for c in corners]
        faces: list[int] = []
        for i in range(n):
            j = (i + 1) % n
            faces += [i, j, n + j, i, n + j, n + i]
        index = {tuple(np.round(c, 9)): i for i, c in enumerate(corners)}
        for triangle in shapely.constrained_delaunay_triangles(outline).geoms:
            ring = np.array(shapely.geometry.polygon.orient(triangle).exterior.coords)[:3]
            a, b, c = (index[tuple(np.round(p, 9))] for p in ring)
            faces += [a, c, b, n + a, n + b, n + c]  # bottom looks down, top looks up
        return self.sim.createShape(0, 0.0, [v for p in points for v in p], faces)

    def _finish(
        self, shape: int, name: str, color: list[float], pose: list[float] | None = None,
        *, solid: bool = True, parent: int | None = None,
    ) -> None:  # fmt: skip
        """Static shape (the physics does not move it) with a name, a color, and a parent.

        ``pose`` moves the shape from the frame where it was created (the one of the body).
        """
        sim = self.sim
        sim.setObjectAlias(shape, name)
        sim.setShapeColor(shape, "", sim.colorcomponent_ambient_diffuse, color)
        sim.setObjectInt32Param(shape, sim.shapeintparam_static, 1)
        sim.setObjectInt32Param(shape, sim.shapeintparam_respondable, int(solid))
        if pose is not None:
            local = sim.getObjectPose(shape)
            sim.setObjectPose(shape, sim.multiplyPoses(pose, local))
        sim.setObjectParent(shape, self._root if parent is None else parent, True)

    def _add_kinematic(self, name: str, body: Any, state: BodyState, color: list[float]) -> None:
        """A frame at the origin of the body, with its shapes as children."""
        frame = self.sim.createDummy(0.02)
        self.sim.setObjectAlias(frame, name)
        for part in self._shapes(body, state.theta):
            self._finish(part, "body", color, parent=frame)
        self.sim.setObjectParent(frame, self._root, True)
        self.sim.setObjectPose(frame, planar_pose(state.x, state.y, state.theta))
        self._frames[name] = frame

    def _add_wheeled(self, name: str, body: Any, state: BodyState) -> None:
        """Body with two motorized wheels and two casters that slide.

            body (dynamic, with the casters) -- left/right joint -- wheel
        """
        sim = self.sim
        if is_circle(body):
            length = width = 2.0 * radius(body)
            kind = sim.primitiveshape_cylinder
        elif body.shape == "rectangle":
            length, width = float(body.length), float(body.width)
            kind = sim.primitiveshape_cuboid
        else:
            raise ValueError(f"{name}: no wheeled model for the shape {body.shape!r}.")

        parts = []
        for side in (1.0, -1.0):
            size = 2.0 * CASTER_RADIUS
            caster = sim.createPrimitiveShape(sim.primitiveshape_spheroid, [size] * 3)
            x = side * CASTER_OFFSET * length / 2.0
            sim.setObjectPose(caster, planar_pose(x, 0.0, 0.0, z=CASTER_RADIUS))
            parts.append(caster)
        chassis = sim.createPrimitiveShape(kind, [length, width, HEIGHT - BODY_CLEARANCE])
        sim.setObjectPose(chassis, planar_pose(0.0, 0.0, 0.0, z=(HEIGHT + BODY_CLEARANCE) / 2.0))
        chassis = sim.groupShapes([*parts, chassis])
        # Two halves of the mask: the low one is for shapes of the same robot (body and wheels
        # overlap and must not collide), the high one for all the others.
        self._make_dynamic(chassis, BODY_DENSITY, mask=0xFF01, friction=0.0)
        sim.setObjectAlias(chassis, name)
        sim.setShapeColor(
            chassis, "@compound", sim.colorcomponent_ambient_diffuse, COLORS["diff"]
        )
        frame = sim.createDummy(0.02)
        sim.setObjectAlias(frame, "base_link")
        sim.setObjectParent(frame, chassis, True)

        track, joints = WHEEL_TRACK * width, []
        for label, side in (("left", 1.0), ("right", -1.0)):
            # z of the joint and of the wheel along +y of the robot: positive speed goes forward.
            turned = [0.0, side * track / 2.0, WHEEL_RADIUS, -math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
            joint = sim.createJoint(
                sim.joint_revolute, sim.jointmode_dynamic, 0, [2.0 * WHEEL_WIDTH, 0.01]
            )
            sim.setObjectAlias(joint, f"{label}_motor")
            sim.setObjectPose(joint, turned)
            sim.setObjectInt32Param(joint, sim.jointintparam_dynctrlmode, sim.jointdynctrl_velocity)
            sim.setJointTargetForce(joint, MOTOR_TORQUE)
            sim.setObjectParent(joint, chassis, True)
            size = 2.0 * WHEEL_RADIUS
            wheel = sim.createPrimitiveShape(
                sim.primitiveshape_cylinder, [size, size, WHEEL_WIDTH]
            )
            sim.setObjectAlias(wheel, f"{label}_wheel")
            sim.setObjectPose(wheel, turned)
            self._make_dynamic(wheel, WHEEL_DENSITY, mask=0xFF02, friction=1.0)
            sim.setObjectParent(wheel, joint, True)
            joints.append(joint)

        start = planar_pose(state.x, state.y, state.theta)
        sim.setObjectPose(chassis, sim.multiplyPoses(start, sim.getObjectPose(chassis)))
        sim.setObjectParent(chassis, self._root, True)
        self._frames[name] = frame
        self._wheels[name] = (joints[0], joints[1], track)

    def _make_dynamic(self, shape: int, density: float, *, mask: int, friction: float) -> None:
        sim = self.sim
        sim.setObjectInt32Param(shape, sim.shapeintparam_static, 0)
        sim.setObjectInt32Param(shape, sim.shapeintparam_respondable, 1)
        sim.setObjectInt32Param(shape, sim.shapeintparam_respondable_mask, mask)
        sim.computeMassAndInertia(shape, density)
        # Bullet multiplies the frictions of the two shapes in contact.
        for parameter in (sim.bullet_body_friction, sim.bullet_body_oldfriction):
            sim.setEngineFloatParam(parameter, shape, friction)

    # ---------- episode ----------
    def place(self, name: str, state: BodyState) -> None:
        self.sim.setObjectPose(self._frames[name], planar_pose(state.x, state.y, state.theta))

    def drive(self, name: str, v: float, w: float) -> None:
        left, right, track = self._wheels[name]
        speeds = limit_wheel_speeds(
            *diff_drive_wheel_speeds(v, w, WHEEL_RADIUS, track), MAX_WHEEL_SPEED
        )
        self.sim.setJointTargetVelocity(left, speeds[0])
        self.sim.setJointTargetVelocity(right, speeds[1])

    def advance(self, dt: float) -> None:
        for _ in range(round(dt / self.physics_dt)):
            self.sim.step()

    def measure(self, name: str) -> BodyState:
        frame = self._frames[name]
        pose = self.sim.getObjectPose(frame)
        x, y, theta = float(pose[0]), float(pose[1]), pose_yaw(pose)
        if name not in self._wheels:
            return BodyState(x, y, theta)
        linear, angular = self.sim.getObjectVelocity(frame | self.sim.handleflag_axis)
        cosine, sine = math.cos(theta), math.sin(theta)
        return BodyState(
            x, y, theta,
            cosine * linear[0] + sine * linear[1],
            -sine * linear[0] + cosine * linear[1],
            float(angular[2]),
        )  # fmt: skip

    def _stop(self) -> None:
        sim = self.sim
        sim.stopSimulation()
        limit = monotonic() + 10.0
        while sim.getSimulationState() != sim.simulation_stopped:
            if monotonic() > limit:
                raise RuntimeError("CoppeliaSim did not stop the simulation.")
            sleep(0.02)

    def close(self) -> None:
        """Stops the simulation. The objects stay in the scene, to be inspected."""
        if self._running:
            self._running = False
            self.sim.setStepping(False)
            self._stop()
