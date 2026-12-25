import argparse
import math
import random
import sys
from pathlib import Path

ENVIRONMENTS_DIR = Path(__file__).resolve().parents[1] / "environments" / "teste"

COLORS = [
    "g", "b", "r", "c", "m", "y", "orange", "purple", "black", "pink",
    "brown", "gray", "olive", "cyan", "darkblue", "darkgreen", "crimson",
    "gold", "violet", "indigo", "teal", "lime", "coral", "khaki", "magenta",
    "navy", "salmon", "turquoise", "plum", "maroon", "orchid", "tan",
    "sienna", "skyblue", "chocolate", "peru", "darkred", "darkcyan",
    "lawngreen", "deeppink",
]


def _robot_types(robot_type, num_robots):
    if isinstance(robot_type, str):
        types = [robot_type.lower()] * num_robots
    else:
        types = [item.lower() for item in robot_type]
        if not types:
            raise ValueError("robot_type cannot be an empty sequence.")
        if len(types) == 1:
            types *= num_robots
        elif len(types) != num_robots:
            types = (types * math.ceil(num_robots / len(types)))[:num_robots]

    invalid_types = sorted(set(types) - {"omni", "diff"})
    if invalid_types:
        raise ValueError(f"Unsupported robot type(s): {', '.join(invalid_types)}.")
    return types


def _robot_radii(robot_radius, num_robots):
    if isinstance(robot_radius, (int, float)):
        radii = [float(robot_radius)] * num_robots
    else:
        radii = [float(radius) for radius in robot_radius]
        if not radii:
            raise ValueError("robot_radius cannot be an empty sequence.")
        if len(radii) == 1:
            radii *= num_robots
        elif len(radii) != num_robots:
            radii = (radii * math.ceil(num_robots / len(radii)))[:num_robots]
    if any(radius <= 0 for radius in radii):
        raise ValueError("Every robot radius must be positive.")
    return radii


def _world_dimensions(world_size, num_robots, robot_radius, layout):
    if world_size is not None:
        if isinstance(world_size, (list, tuple)):
            if len(world_size) != 2:
                raise ValueError("world_size must be a number or a (width, height) pair.")
            width, height = map(float, world_size)
        else:
            width = height = float(world_size)
    elif layout == "circular":
        width = height = None
    else:
        side = max(20, math.ceil(math.sqrt(num_robots) * (2 * robot_radius + 1.5) * 2.5))
        width = height = float(side)

    if width is not None and (width <= 0 or height <= 0):
        raise ValueError("World width and height must be positive.")
    return width, height


def _sample_point(rng, width, height, margin, accepted, min_distance, attempts=5000):
    if width <= 2 * margin or height <= 2 * margin:
        raise ValueError("World dimensions are too small for the requested object size.")
    for _ in range(attempts):
        point = (
            rng.uniform(margin, width - margin),
            rng.uniform(margin, height - margin),
        )
        if all(math.dist(point, other) >= min_distance for other in accepted):
            return point
    raise ValueError(
        "Could not place all robots/obstacles with the requested spacing. "
        "Increase world_size or reduce the requested counts."
    )


def _robot_positions(num_robots, layout, width, height, radius, robot_radius, rng, min_distance):
    cx, cy = width / 2.0, height / 2.0
    if layout == "circular":
        if radius is None:
            required_radius = (
                min_distance / (2.0 * math.sin(math.pi / num_robots))
                if num_robots > 1
                else 0.0
            )
            available_radius = min(width, height) / 2.0 - robot_radius - 1.0
            radius = min(max(8.0, required_radius), available_radius)
            if radius < required_radius:
                raise ValueError(
                    "world_size is too small to place the requested robots on a circle."
                )
        elif radius <= 0 or radius + robot_radius >= min(width, height) / 2.0:
            raise ValueError("radius must leave room for robots inside the world.")

        starts = []
        goals = []
        for index in range(num_robots):
            angle = 2.0 * math.pi * index / num_robots
            starts.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
            goals.append((cx - radius * math.cos(angle), cy - radius * math.sin(angle)))
        return starts, goals

    starts = []
    goals = []
    margin = robot_radius + 1.0
    for _ in range(num_robots):
        starts.append(_sample_point(rng, width, height, margin, starts, min_distance))
        goals.append(
            _sample_point(
                rng,
                width,
                height,
                margin,
                goals + [starts[-1]],
                min_distance,
            )
        )
    return starts, goals


def _polygon_obstacle(vertices, color="k"):
    lines = [
        "  - kinematics: {name: static}",
        "    shape:",
        "      name: polygon",
        "      vertices:",
    ]
    lines.extend(f"        - [{x:.3f}, {y:.3f}]" for x, y in vertices)
    lines.append(f"    color: '{color}'")
    return lines


def _rectangle_vertices(x1, y1, x2, y2):
    return [(x1, y1), (x1, y2), (x2, y2), (x2, y1)]


def _static_obstacles(
    count, structure, shape, width, height, robot_radius, rng, occupied
):
    if count == 0:
        return []

    obstacles = []
    placed = list(occupied)
    size = max(0.4, robot_radius * 1.5)
    if structure == "narrow":
        if count < 4:
            raise ValueError("The narrow-passage structure requires at least 4 obstacles.")
        cx, cy = width / 2.0, height / 2.0
        gap_x, gap_y = width * 0.12, height * 0.12
        thickness = max(0.35, robot_radius * 2.0)
        boxes = [
            (cx - thickness / 2, cy + gap_y / 2, cx + thickness / 2, height),
            (cx - thickness / 2, 0, cx + thickness / 2, cy - gap_y / 2),
            (0, cy - thickness / 2, cx - gap_x / 2, cy + thickness / 2),
            (cx + gap_x / 2, cy - thickness / 2, width, cy + thickness / 2),
        ]
        obstacles.extend(_polygon_obstacle(_rectangle_vertices(*box)) for box in boxes)
        count -= 4

    grid_points = []
    if structure == "dense":
        columns = max(2, math.ceil(math.sqrt(count)))
        rows = max(2, math.ceil(count / columns))
        for row in range(rows):
            for column in range(columns):
                grid_points.append(
                    (
                        width * (column + 1) / (columns + 1),
                        height * (row + 1) / (rows + 1),
                    )
                )
        rng.shuffle(grid_points)

    for _ in range(count):
        if grid_points:
            candidates = grid_points
            point = None
            for candidate in candidates:
                if (
                    size + 0.5 <= candidate[0] <= width - size - 0.5
                    and size + 0.5 <= candidate[1] <= height - size - 0.5
                    and candidate not in placed
                    and all(
                    math.dist(candidate, other) >= size + robot_radius + 0.25
                    for other in placed
                    )
                ):
                    point = candidate
                    break
            if point is None:
                point = _sample_point(
                    rng, width, height, size + 0.5, placed, size + robot_radius + 0.25
                )
        else:
            point = _sample_point(
                rng,
                width,
                height,
                size + 0.5,
                placed,
                size + robot_radius + 0.25,
            )
        placed.append(point)

        if shape == "square":
            vertices = _rectangle_vertices(
                point[0] - size,
                point[1] - size,
                point[0] + size,
                point[1] + size,
            )
            obstacles.append(_polygon_obstacle(vertices))
        else:
            obstacles.append(
                [
                    "  - kinematics: {name: static}",
                    f"    shape: {{name: circle, radius: {size:.3f}}}",
                    f"    state: [{point[0]:.3f}, {point[1]:.3f}, 0.0]",
                    "    color: 'k'",
                ]
            )
    return obstacles


def generate_env_yaml(
    num_robots=40,
    output_path=None,
    robot_type="omni",
    robot_radius=0.3,
    v_max=0.5,
    w_max=3.14,
    world_size=None,
    radius=None,
    min_clearance_factor=1.5,
    show_trajectory=True,
    show_goal=True,
    show_arrow=True,
    layout="circular",
    num_obstacles=None,
    obstacle_mode=None,
    obstacle_structure=None,
    obstacle_shape="circle",
    seed=0,
    name_suffix=None,
):
    """Write an IR-Sim YAML scenario; layout, object count, and robot types are configurable."""
    if num_robots < 1:
        raise ValueError("num_robots must be at least 1.")
    if min_clearance_factor < 0:
        raise ValueError("min_clearance_factor cannot be negative.")
    if layout not in {"circular", "random", "dense", "narrow"}:
        raise ValueError("layout must be circular, random, dense, or narrow.")
    if obstacle_shape not in {"circle", "square"}:
        raise ValueError("obstacle_shape must be circle or square.")

    robot_types = _robot_types(robot_type, num_robots)
    robot_radii = _robot_radii(robot_radius, num_robots)
    max_robot_radius = max(robot_radii)
    if num_obstacles is None:
        num_obstacles = (
            4
            if layout == "narrow"
            else 10
            if obstacle_mode in {"static", "dynamic", "mixed"}
            else 0
        )
    if num_obstacles < 0:
        raise ValueError("num_obstacles cannot be negative.")
    if obstacle_structure is None:
        obstacle_structure = "narrow" if layout == "narrow" else "dense" if layout == "dense" else "random"
    if obstacle_structure not in {"random", "dense", "narrow"}:
        raise ValueError("obstacle_structure must be random, dense, or narrow.")
    if obstacle_mode is None:
        obstacle_mode = "static" if num_obstacles else "none"
    if obstacle_mode not in {"none", "static", "dynamic", "mixed"}:
        raise ValueError("obstacle_mode must be none, static, dynamic, or mixed.")
    if obstacle_mode == "none" and num_obstacles:
        raise ValueError("Set obstacle_mode to static, dynamic, or mixed when obstacles are requested.")
    if layout == "narrow" and obstacle_mode in {"dynamic", "mixed"}:
        raise ValueError("The narrow-passage structure supports static obstacles only.")

    width, height = _world_dimensions(
        world_size, num_robots, max_robot_radius, layout
    )
    min_center_dist = (2.0 + min_clearance_factor) * max_robot_radius
    if width is None:
        required_radius = (
            min_center_dist / (2.0 * math.sin(math.pi / num_robots))
            if num_robots > 1
            else 8.0
        )
        radius = max(8.0, required_radius) if radius is None else radius
        if radius <= 0:
            raise ValueError("radius must be positive.")
        width = height = float(max(20, math.ceil(radius * 2.0 + 4.0)))
    else:
        width, height = float(width), float(height)

    rng = random.Random(seed)
    starts, goals = _robot_positions(
        num_robots,
        layout,
        width,
        height,
        radius,
        max_robot_radius,
        rng,
        min_center_dist,
    )

    if obstacle_mode == "mixed":
        static_count = (num_obstacles + 1) // 2
        dynamic_count = num_obstacles // 2
    elif obstacle_mode == "dynamic":
        static_count, dynamic_count = 0, num_obstacles
    elif obstacle_mode == "static":
        static_count, dynamic_count = num_obstacles, 0
    else:
        static_count, dynamic_count = 0, 0

    static_objects = _static_obstacles(
        static_count,
        obstacle_structure,
        obstacle_shape,
        width,
        height,
        max_robot_radius,
        rng,
        starts + goals,
    )
    object_category = (
        "mixed"
        if static_count and dynamic_count
        else "static"
        if static_count
        else "dynamic"
        if dynamic_count
        else "none"
    )

    lines = [
        "world:",
        f"  height: {height:g}",
        f"  width: {width:g}",
        "  step_time: 0.1",
        "  sample_time: 0.1",
        "  offset: [0, 0]",
        "  step_mode: 'internal'",
        "  control_mode: 'manual'",
        "  collision_mode: 'stop'",
        "",
        "robot:",
    ]

    for index, robot_kinematics in enumerate(robot_types):
        current_robot_radius = robot_radii[index]
        x_start, y_start = starts[index]
        x_goal, y_goal = goals[index]
        theta = (
            0.0
            if robot_kinematics == "omni"
            else math.atan2(y_goal - y_start, x_goal - x_start)
        )
        vel_max = [v_max, v_max] if robot_kinematics == "omni" else [v_max, w_max]
        vel_min = [-v_max, -v_max] if robot_kinematics == "omni" else [0.0, -w_max]
        lines.extend(
            [
                f"  - kinematics: {{name: {robot_kinematics}}}",
                f"    shape: {{name: circle, radius: {current_robot_radius:g}}}",
                f"    state: [{x_start:.4f}, {y_start:.4f}, {theta:.4f}]",
                f"    goal: [{x_goal:.4f}, {y_goal:.4f}, {theta:.4f}]",
                f"    vel_max: [{vel_max[0]:g}, {vel_max[1]:g}]",
                f"    vel_min: [{vel_min[0]:g}, {vel_min[1]:g}]",
                f"    color: '{COLORS[index % len(COLORS)]}'",
                "    plot:",
                f"      show_trajectory: {str(show_trajectory).lower()}",
                f"      show_goal: {str(show_goal).lower()}",
                f"      show_arrow: {str(show_arrow).lower()}",
                "",
            ]
        )

    if static_objects or dynamic_count:
        lines.append("obstacle:")
        for obstacle in static_objects:
            lines.extend(obstacle)
            lines.append("")
        if dynamic_count:
            lines.extend(
                [
                    f"  - number: {dynamic_count}",
                    "    kinematics: {name: omni}",
                    "    behavior: {name: rvo}",
                    "    distribution: {name: random, "
                    f"range_low: [{max_robot_radius:g}, {max_robot_radius:g}, -3.14], "
                    f"range_high: [{width - max_robot_radius:g}, {height - max_robot_radius:g}, 3.14]" + "}",
                    "    vel_max: [1.0, 1.0]",
                    "    vel_min: [-1.0, -1.0]",
                    "    shape:",
                    f"      - {{name: circle, radius: {max(0.1, max_robot_radius / 2):g}}}",
                    "    color: 'g'",
                ]
            )

    same_kinematics = len(set(robot_types)) == 1
    robot_group = "homo" if same_kinematics else "heter"
    kinematics_category = (
        "holonomic"
        if set(robot_types) == {"omni"}
        else "non_holonomic"
        if set(robot_types) == {"diff"}
        else "mixed"
    )
    if output_path is None:
        suffix = f"_{name_suffix}" if name_suffix else ""
        if obstacle_shape == "square" and not name_suffix:
            suffix = "_square"
        file_name = f"{robot_group}_env_{num_robots}{suffix}.yaml"
        output_path = (
            ENVIRONMENTS_DIR
            / robot_group
            / layout
            / kinematics_category
            / "objects"
            / object_category
            / file_name
        )

    out_file = Path(output_path).expanduser()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(
        f"Generated: {out_file} | Layout: {layout} | Robots: {num_robots} "
        f"| Obstacles: {static_count + dynamic_count} ({object_category})"
    )
    return out_file


def _main():
    if len(sys.argv) == 1:
        robot_counts = [2, 10, 20, 40, 50, 100, 200, 400, 1000]
        for robot_type in ("omni", "diff"):
            for count in robot_counts:
                generate_env_yaml(
                    num_robots=count,
                    robot_type=robot_type,
                    show_trajectory=robot_type == "diff",
                )
        return

    parser = argparse.ArgumentParser(description="Generate a configurable IR-Sim environment YAML.")
    parser.add_argument("--num-robots", type=int, default=10)
    parser.add_argument("--num-obstacles", type=int)
    parser.add_argument("--layout", choices=["circular", "random", "dense", "narrow"], default="circular")
    parser.add_argument("--obstacle-mode", choices=["none", "static", "dynamic", "mixed"])
    parser.add_argument("--obstacle-structure", choices=["random", "dense", "narrow"])
    parser.add_argument("--obstacle-shape", choices=["circle", "square"], default="circle")
    parser.add_argument("--robot-type", choices=["omni", "diff"], default="omni")
    parser.add_argument("--robot-types", nargs="+", choices=["omni", "diff"])
    parser.add_argument("--robot-radius", type=float, default=0.3)
    parser.add_argument("--robot-radii", nargs="+", type=float)
    parser.add_argument("--world-size", type=float, nargs="+")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output")
    parser.add_argument("--name-suffix")
    args = parser.parse_args()

    world_size = args.world_size
    if world_size is not None:
        if len(world_size) not in {1, 2}:
            parser.error("--world-size accepts one value or width and height.")
        world_size = world_size[0] if len(world_size) == 1 else tuple(world_size)
    generate_env_yaml(
        num_robots=args.num_robots,
        num_obstacles=args.num_obstacles,
        layout=args.layout,
        obstacle_mode=args.obstacle_mode,
        obstacle_structure=args.obstacle_structure,
        obstacle_shape=args.obstacle_shape,
        robot_type=args.robot_types or args.robot_type,
        robot_radius=args.robot_radii or args.robot_radius,
        world_size=world_size,
        seed=args.seed,
        output_path=args.output,
        name_suffix=args.name_suffix,
    )


if __name__ == "__main__":
    _main()
