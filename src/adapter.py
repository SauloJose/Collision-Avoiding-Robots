from typing import Any

import numpy as np


# ============================================================================
# Enum-like class for adapter modes.
#   OMNI -> holonomic planner (PyORCA);  world velocities -> body commands
#   DIFF -> S-ORCA planner (PySORCA);    actions = [[v], [omega]]
#   NH   -> NH-ORCA planner (PyNHORCA);  actions = [[v], [omega]]
#   RVO  -> holonomic RVO planner (PyRVO); world velocities -> body commands
class Mode:
    OMNI = 1
    DIFF = 2
    NH   = 3
    RVO  = 4


# ============================================================================
class IRSimAdapter:
    def __init__(
        self,
        planner,
        safety_margin=0.1,
        arrival_threshold=0.1,
        default_radius=0.3,
        mode=Mode.OMNI,
        perception: Any = None,
        clip_commands: bool = True,
    ):
        self.planner = planner
        self.safety_margin = safety_margin
        self.arrival_threshold = arrival_threshold
        self.default_radius = default_radius
        self.mode = mode
        self.perception = perception
        # False no benchmark: o comando sai cru (antes de qualquer saturação) para a
        # violação cinemática ser medida sobre o que o método pediu; o simulador satura.
        self.clip_commands = clip_commands

        self.current_velocities = None
        self.current_wheels = None

        self.static_pos = np.empty((0, 2), dtype=np.float64)
        self.static_radii = np.empty(0, dtype=np.float64)
        self.static_lines = np.empty((0, 2, 2), dtype=np.float64)

        self._validated = False

    def reset(self) -> None:
        self.current_velocities = None
        self.current_wheels = None
        self._validated = False

    def act(self, env: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        """Return native IR-Sim commands for the planner's world-frame output."""
        del observation
        commands, _ = self.step(env)
        return np.stack(
            [np.asarray(command, dtype=np.float32).reshape(2) for command in commands]
        )

    # ------------------------------------------------------------------
    # State extraction helpers
    # ------------------------------------------------------------------
    def _extract_vec2(self, obj, attr="state"):
        """Return the first two components of `obj.` as a float64 array."""
        val = getattr(obj, attr, None)
        if val is None:
            return np.zeros(2, dtype=np.float64)
        return np.ascontiguousarray(np.asarray(val, dtype=np.float64).flatten()[:2])

    def _extract_world_velocity(self, obj):
        """Return translational velocity in world coordinates."""
        velocity = getattr(obj, "velocity_xy", None)
        if velocity is not None:
            return self._extract_vec2(obj, "velocity_xy")
        return self._extract_vec2(obj, "velocity")

    @staticmethod
    def _world_velocity_to_command(robot, velocity):
        converter = getattr(robot, "vel_world2body", None)
        if callable(converter):
            return np.asarray(
                converter(np.asarray(velocity, dtype=np.float64).reshape(2, 1)),
                dtype=np.float64,
            ).reshape(-1)[:2]
        theta_value = getattr(robot, "theta", None)
        if theta_value is None:
            state = np.asarray(getattr(robot, "state", []), dtype=np.float64).reshape(-1)
            theta = float(state[2]) if state.size > 2 else 0.0
        else:
            theta = float(np.asarray(theta_value).reshape(-1)[0])
        cosine, sine = np.cos(theta), np.sin(theta)
        vx, vy = np.asarray(velocity, dtype=np.float64).reshape(2)
        return np.array(
            [cosine * vx + sine * vy, -sine * vx + cosine * vy],
            dtype=np.float64,
        )

    def _extract_theta(self, obj):
        th = getattr(obj, "theta", None)
        if th is not None:
            return float(np.asarray(th).flatten()[0])
        st = getattr(obj, "state", None)
        if st is not None and np.asarray(st).size >= 3:
            return float(np.asarray(st).flatten()[2])
        return 0.0

    def _get_polygon_xy(self, obj):
        """
        Returns the polygon vertices in (N, 2) format or None.
        Handles the two possible IR-Sim layouts:
          * (2, N): row 0 = x, row 1 = y
          * (N, 2): each row is a vertex
        """
        verts = getattr(obj, "vertices", None)
        if verts is None:
            verts = getattr(obj, "vertex", None)
        if verts is None and hasattr(obj, "get_vertices"):
            try:
                verts = obj.get_vertices()
            except Exception:
                verts = None
        if verts is None and hasattr(obj, "geometry"):
            try:
                geom = obj.geometry
                if hasattr(geom, "exterior"):
                    return np.array(geom.exterior.coords, dtype=np.float64)[:, :2]
            except Exception:
                pass

        if verts is None:
            return None

        v = np.asarray(verts, dtype=np.float64)
        if v.ndim != 2:
            return None
        if v.shape[0] == 2 and v.shape[1] >= 2:
            return v.T
        if v.shape[1] == 2:
            return v
        # last resort
        return v.reshape(-1, 2)

    def _extract_center(self, obj):
        """
        XY center of a robot/obstacle.
        - Polygon: centroid of vertices (IR-Sim's `state` is not reliable for polygons).
        - Circle/robot: `state`.
        """
        verts_xy = self._get_polygon_xy(obj)
        if verts_xy is not None and verts_xy.shape[0] > 0:
            return verts_xy.mean(axis=0)
        return self._extract_vec2(obj, "state")

    def _extract_radius(self, obj):
        """
        Collision radius:
        - If `radius > 0`, use directly (what IR-Sim exposes for polygons: bounding circle).
        - Otherwise, compute maximum distance from centroid to vertices.
        - Otherwise, `default_radius`.
        """
        r = getattr(obj, "radius", None)
        if r is not None:
            try:
                rv = float(np.asarray(r).flatten()[0])
                if rv > 0:
                    return rv
            except Exception:
                pass

        verts_xy = self._get_polygon_xy(obj)
        if verts_xy is not None and verts_xy.shape[0] > 0:
            center = verts_xy.mean(axis=0, keepdims=True)
            return float(np.linalg.norm(verts_xy - center, axis=1).max())

        return self.default_radius

    def _extract_polygon_lines(self, verts_xy):
        """
        Extracts line segments (P1, P2) forming the boundary of a polygon.
        """
        N = len(verts_xy)
        if N < 2:
            return np.empty((0, 2, 2), dtype=np.float64)

        lines = []
        for i in range(N):
            p1 = verts_xy[i]
            p2 = verts_xy[(i + 1) % N]
            lines.append([p1, p2])
        return np.array(lines, dtype=np.float64)

    # ------------------------------------------------------------------
    # Planner classification
    # ------------------------------------------------------------------
    def _is_sorca(self):
        return hasattr(self.planner, "D_scale")

    def _is_nhorca(self):
        return (hasattr(self.planner, "E")
                and hasattr(self.planner, "T_maneuver")
                and not hasattr(self.planner, "D_scale"))

    def _is_rvo(self):
        """
        Detect an RVO-style planner (PyRVO).
        Uses the explicit `planner_type == "rvo"` marker when available,
        otherwise falls back to duck-typing (has `select_velocity`, but is
        neither S-ORCA nor NH-ORCA).
        """
        if getattr(self.planner, "planner_type", None) == "rvo":
            return True
        return (
            hasattr(self.planner, "select_velocity")
            and not self._is_sorca()
            and not self._is_nhorca()
        )

    def _validate_mode(self):
        if self.mode == Mode.DIFF and not self._is_sorca():
            raise ValueError(
                "Mode.DIFF requires an S-ORCA planner (attribute `D_scale`). "
                f"Got planner type: {type(self.planner).__name__}"
            )
        if self.mode == Mode.NH and not self._is_nhorca():
            raise ValueError(
                "Mode.NH requires an NH-ORCA planner (attributes `E`, `T_maneuver`, "
                "and no `D_scale`). "
                f"Got planner type: {type(self.planner).__name__}"
            )
        if self.mode == Mode.OMNI and not hasattr(self.planner, "compute_velocities"):
            raise ValueError(
                "Mode.OMNI requires a holonomic planner with `compute_velocities`."
            )
        if self.mode == Mode.RVO:
            if not self._is_rvo():
                raise ValueError(
                    "Mode.RVO requires an RVO planner (`planner_type == 'rvo'` or a "
                    "`select_velocity` method). "
                    f"Got planner type: {type(self.planner).__name__}"
                )
            if not hasattr(self.planner, "compute_velocities"):
                raise ValueError(
                    "Mode.RVO requires the planner to expose `compute_velocities`."
                )
        self._validated = True

    # ------------------------------------------------------------------
    # Environment initialization
    # ------------------------------------------------------------------
    def init_env(self, env):
        """
        Cache static obstacles (using vertex centroid for polygons or line segments)
        and initialize velocity buffers.
        """
        static_obs = (
            getattr(env, "obstacle_list", None)
            or getattr(env, "obs_list", None)
            or []
        )

        all_pos = []
        all_radii = []
        all_lines = []

        for o in static_obs:
            verts_xy = self._get_polygon_xy(o)
            if verts_xy is not None and len(verts_xy) >= 3:
                lines_sub = self._extract_polygon_lines(verts_xy)
                all_lines.extend(lines_sub)
            else:
                all_pos.append(self._extract_center(o))
                all_radii.append(self._extract_radius(o) + self.safety_margin)

        if all_pos:
            self.static_pos = np.array(all_pos, dtype=np.float64)
            self.static_radii = np.array(all_radii, dtype=np.float64)
        else:
            self.static_pos = np.empty((0, 2), dtype=np.float64)
            self.static_radii = np.empty(0, dtype=np.float64)

        if all_lines:
            self.static_lines = np.array(all_lines, dtype=np.float64)
        else:
            self.static_lines = np.empty((0, 2, 2), dtype=np.float64)

        if self.mode in (Mode.OMNI, Mode.RVO):
            self.current_velocities = np.array(
                [self._extract_world_velocity(r) for r in env.robot_list],
                dtype=np.float64,
            )
        else:
            N = len(env.robot_list)
            self.current_wheels = np.zeros((N, 2), dtype=np.float64)

    # ------------------------------------------------------------------
    # Read-back of real velocities (best effort)
    # ------------------------------------------------------------------
    def _read_back_wheels(self, robot_list, L):
        N = len(robot_list)
        ok = True
        wheels = np.zeros((N, 2), dtype=np.float64)
        for i, r in enumerate(robot_list):
            v_real = getattr(r, "linear_velocity", None)
            w_real = getattr(r, "angular_velocity", None)
            if v_real is None or w_real is None:
                ok = False
                break
            L_i = L if np.isscalar(L) else L[i]
            v_r_i = float(v_real) + float(w_real) * L_i / 2.0
            v_l_i = float(v_real) - float(w_real) * L_i / 2.0
            wheels[i] = [v_l_i, v_r_i]
        if ok:
            self.current_wheels = wheels
        return ok

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------
    def step(self, env):
        if not self._validated:
            self._validate_mode()

        if self.mode in (Mode.OMNI, Mode.RVO) and self.current_velocities is None:
            self.init_env(env)
        if self.mode in (Mode.DIFF, Mode.NH) and self.current_wheels is None:
            self.init_env(env)

        robot_list = env.robot_list

        positions = np.array(
            [self._extract_vec2(r, "state") for r in robot_list],
            dtype=np.float64,
        )
        goals = np.array(
            [
                self._extract_vec2(r, "goal") if r.goal is not None
                else self._extract_vec2(r, "state")
                for r in robot_list
            ],
            dtype=np.float64,
        )
        radii = np.array(
            [self._extract_radius(r) + self.safety_margin for r in robot_list],
            dtype=np.float64,
        )

        # --- Arrival check -------------------------------------------
        if self.mode in (Mode.OMNI, Mode.RVO):
            all_arrived = True
            for i in range(len(robot_list)):
                if np.linalg.norm(positions[i] - goals[i]) < self.arrival_threshold:
                    goals[i] = positions[i].copy()
                else:
                    all_arrived = False
            goal_eff = goals

        elif self.mode == Mode.DIFF:
            thetas = np.array(
                [self._extract_theta(r) for r in robot_list],
                dtype=np.float64,
            )
            D_scale = getattr(self.planner, "D_scale", 1.0)
            D = D_scale * radii
            c, s = np.cos(thetas), np.sin(thetas)

            eff_pos = positions + D[:, None] * np.stack([c, s], axis=1)
            goal_eff = goals - D[:, None] * np.stack([c, s], axis=1)

            all_arrived = True
            for i in range(len(robot_list)):
                if np.linalg.norm(eff_pos[i] - goal_eff[i]) < self.arrival_threshold:
                    goal_eff[i] = eff_pos[i].copy()
                else:
                    all_arrived = False

        else:  # Mode.NH
            thetas = np.array(
                [self._extract_theta(r) for r in robot_list],
                dtype=np.float64,
            )
            eff_pos = positions
            goal_eff = goals.copy()

            all_arrived = True
            for i in range(len(robot_list)):
                if np.linalg.norm(eff_pos[i] - goal_eff[i]) < self.arrival_threshold:
                    goal_eff[i] = eff_pos[i].copy()
                else:
                    all_arrived = False

        # --- Noisy inter-agent perception (communication) -------------
        n_robots = len(robot_list)
        view_pos = view_vel = None
        if n_robots > 0 and self.perception is not None and self.perception.enabled:
            if self.mode in (Mode.OMNI, Mode.RVO):
                true_velocities = np.array(
                    [self._extract_world_velocity(r) for r in robot_list],
                    dtype=np.float64,
                )
            else:
                v_lin = np.array(
                    [
                        float(getattr(r, "linear_velocity", 0.0) or 0.0)
                        for r in robot_list
                    ],
                    dtype=np.float64,
                )
                true_velocities = np.stack(
                    [v_lin * np.cos(thetas), v_lin * np.sin(thetas)],
                    axis=1,
                )
            view_pos, view_vel = self.perception.observe_per_observer(
                positions, true_velocities, n_robots
            )

        # --- Dispatch by mode ---------------------------------------
        if self.mode in (Mode.OMNI, Mode.RVO):
            if view_pos is None:
                new_velocities = self.planner.compute_velocities(
                    positions=positions,
                    velocities=self.current_velocities,
                    goals=goals,
                    radii=radii,
                    static_pos=self.static_pos,
                    static_radii=self.static_radii,
                    static_lines=self.static_lines,
                )
            else:
                new_velocities = np.zeros_like(self.current_velocities)
                for i in range(n_robots):
                    vel_i = view_vel[i].copy()
                    vel_i[i] = self.current_velocities[i]
                    res_i = self.planner.compute_velocities(
                        positions=view_pos[i],
                        velocities=vel_i,
                        goals=goals,
                        radii=radii,
                        static_pos=self.static_pos,
                        static_radii=self.static_radii,
                        static_lines=self.static_lines,
                    )
                    new_velocities[i] = res_i[i]
            self.current_velocities = new_velocities.copy()
            actions = []
            for robot, velocity in zip(robot_list, new_velocities):
                cmd = self._world_velocity_to_command(robot, velocity)
                vmin = getattr(robot, "vel_min", None)
                vmax = getattr(robot, "vel_max", None)
                # Robô diff num time misto (cenário 1): vel_min/vel_max são limites de
                # [v, w], não de [frente, lateral]; o MixedKinematicsAdapter faz a conversão
                # e o clip. Aqui só recorta quando a cinemática é a nativa do método.
                native = str(getattr(robot, "kinematics", "omni")).lower() == "omni"
                if self.clip_commands and native and vmin is not None and vmax is not None:
                    vmin_arr = np.asarray(vmin, dtype=np.float64).reshape(-1)[:2]
                    vmax_arr = np.asarray(vmax, dtype=np.float64).reshape(-1)[:2]
                    if vmin_arr.size == 2 and vmax_arr.size == 2:
                        cmd = np.clip(cmd, vmin_arr, vmax_arr)
                actions.append(cmd.reshape(2, 1))
            return actions, all_arrived

        else:
            if view_pos is None:
                wheel_cmds = self.planner.compute_wheel_velocities(
                    positions=positions,
                    thetas=thetas,
                    wheel_velocities=self.current_wheels,
                    goals=goal_eff,
                    radii=radii,
                    static_pos=self.static_pos,
                    static_radii=self.static_radii,
                    static_lines=self.static_lines,
                )
            else:
                wheel_cmds = np.zeros_like(self.current_wheels)
                cos_th, sin_th = np.cos(thetas), np.sin(thetas)
                for i in range(n_robots):
                    wheels_i = self.current_wheels.copy()
                    for j in range(n_robots):
                        if j != i:
                            v_proj = float(
                                view_vel[i, j, 0] * cos_th[j]
                                + view_vel[i, j, 1] * sin_th[j]
                            )
                            wheels_i[j] = [v_proj, v_proj]
                    res_i = self.planner.compute_wheel_velocities(
                        positions=view_pos[i],
                        thetas=thetas,
                        wheel_velocities=wheels_i,
                        goals=goal_eff,
                        radii=radii,
                        static_pos=self.static_pos,
                        static_radii=self.static_radii,
                        static_lines=self.static_lines,
                    )
                    wheel_cmds[i] = res_i[i]

            L = getattr(self.planner, "wheel_base", None)
            if L is None:
                L = 2.0 * radii

            if not self._read_back_wheels(robot_list, L):
                self.current_wheels = wheel_cmds.copy()

            v_l = wheel_cmds[:, 0]
            v_r = wheel_cmds[:, 1]
            v = 0.5 * (v_l + v_r)
            omega = (v_r - v_l) / L

            actions = []
            for robot, vi, wi in zip(robot_list, v, omega):
                if (
                    not self.clip_commands
                    or str(getattr(robot, "kinematics", "diff")).lower() != "diff"
                ):
                    # Robô omni num time misto: [v, w] sem recorte pelos limites
                    # [frente, lateral]; o MixedKinematicsAdapter emula o rumo.
                    actions.append(np.array([[float(vi)], [float(wi)]], dtype=np.float64))
                    continue
                vmin = np.asarray(
                    getattr(robot, "vel_min", [-np.inf, -np.inf]), dtype=np.float64
                ).reshape(-1)
                vmax = np.asarray(
                    getattr(robot, "vel_max", [np.inf, np.inf]), dtype=np.float64
                ).reshape(-1)
                vi_clipped = (
                    float(np.clip(vi, vmin[0], vmax[0]))
                    if vmin.size >= 1 and vmax.size >= 1
                    else float(vi)
                )
                wi_clipped = (
                    float(np.clip(wi, vmin[1], vmax[1]))
                    if vmin.size >= 2 and vmax.size >= 2
                    else float(wi)
                )
                actions.append(np.array([[vi_clipped], [wi_clipped]], dtype=np.float64))
            return actions, all_arrived