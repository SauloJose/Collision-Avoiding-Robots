import math
from pathlib import Path

ENVIRONMENTS_DIR = Path(__file__).resolve().parents[1] / "environments"

def generate_env_yaml(
    num_robots=40,
    output_path=None,
    robot_type="omni",  # Options: "omni", "diff", etc.
    robot_radius=0.3,
    v_max=1.5,
    w_max=3.14,
    world_size=None,
    radius=None,
    min_clearance_factor=1.5,  # 1.5R clearance between robots at spawn
    show_trajectory=True,      # Draw the trajectory when True
    show_goal=True,            # Show the goal point when True
    show_arrow=True,           # Show the heading arrow when True
):
    """
    Generate IR-Sim-compatible YAML files with a dynamically calculated radius,
    support for different kinematic models, and fine-grained plot controls.
    """
    robot_type_clean = robot_type.lower()
    kinematics_category = "holonomic" if robot_type_clean == "omni" else "non_holonomic"
    if output_path is None:
        output_path = (
            ENVIRONMENTS_DIR
            / "circular"
            / "homo"
            / kinematics_category
            / "objects"
            / "none"
            / f"homo_env_{num_robots}.yaml"
        )

    min_center_dist = (2.0 + min_clearance_factor) * robot_radius

    # 1. Automatically calculate the circle radius
    if radius is None:
        if num_robots > 1:
            calc_radius = min_center_dist / (2.0 * math.sin(math.pi / num_robots))
        else:
            calc_radius = 5.0
        radius = round(max(8.0, calc_radius), 2)

    # 2. Automatically calculate the world size
    if world_size is None:
        margin = 4.0
        world_size = math.ceil((radius * 2.0) + margin)
        world_size = max(20, world_size)

    cx = world_size / 2.0
    cy = world_size / 2.0

    # Configure kinematic limits
    if robot_type_clean == "omni":
        vel_max = [v_max, v_max]
        vel_min = [-v_max, -v_max]
    else:  # "diff" and other non-holonomic models
        vel_max = [v_max, w_max]
        vel_min = [0.0, -w_max]

    colors = [
        "g", "b", "r", "c", "m", "y", "orange", "purple", "black", "pink",
        "brown", "gray", "olive", "cyan", "darkblue", "darkgreen", "crimson",
        "gold", "violet", "indigo", "teal", "lime", "coral", "khaki", "magenta",
        "navy", "salmon", "turquoise", "plum", "maroon", "orchid", "tan",
        "sienna", "skyblue", "chocolate", "peru", "darkred", "darkcyan",
        "lawngreen", "deeppink"
    ]

    lines = []
    lines.append("world:")
    lines.append(f"  height: {world_size}")
    lines.append(f"  width: {world_size}")
    lines.append("  step_time: 0.1")
    lines.append("  sample_time: 0.1")
    lines.append("  offset: [0, 0]")
    lines.append("  step_mode: 'internal'")
    lines.append("  control_mode: 'manual'")
    lines.append("  collision_mode: 'stop'\n")
    lines.append("robot:")

    for i in range(num_robots):
        angle = 2 * math.pi * i / num_robots

        x_start = round(cx + radius * math.cos(angle), 4)
        y_start = round(cy + radius * math.sin(angle), 4)
        x_goal = round(cx - radius * math.cos(angle), 4)
        y_goal = round(cy - radius * math.sin(angle), 4)

        # Differential-drive robots face the goal; omnidirectional robots keep 0.0
        theta = 0.0 if robot_type_clean == "omni" else round(math.atan2(y_goal - y_start, x_goal - x_start), 4)
        color = colors[i % len(colors)]

        lines.append(f"  - kinematics: {{name: {robot_type_clean}}}")
        lines.append(f"    shape: {{name: circle, radius: {robot_radius}}}")
        lines.append(f"    state: [{x_start}, {y_start}, {theta}]")
        lines.append(f"    goal: [{x_goal}, {y_goal}, {theta}]")
        lines.append(f"    vel_max: [{vel_max[0]}, {vel_max[1]}]")
        lines.append(f"    vel_min: [{vel_min[0]}, {vel_min[1]}]")
        lines.append(f"    color: '{color}'")
        lines.append("    plot:")
        lines.append(f"      show_trajectory: {str(show_trajectory).lower()}")
        lines.append(f"      show_goal: {str(show_goal).lower()}")
        lines.append(f"      show_arrow: {str(show_arrow).lower()}")

        if i < num_robots - 1:
            lines.append("")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines), encoding="utf-8")

    print(
        f"Generated: {output_path} | Type: {robot_type_clean} "
        f"| Trajectory: {show_trajectory} | Goal: {show_goal}"
    )


if __name__ == "__main__":
    n_robots = [2, 10, 20, 40, 50, 100, 200, 400, 1000]

    for i in n_robots:
        generate_env_yaml(
            num_robots=i,
            robot_type="omni",         # Switch to "diff" when needed
            robot_radius=0.3,
            min_clearance_factor=1.5,
            show_trajectory=False,     # Whether to draw the trajectory (True/False)
            show_goal=True,            # Whether to draw the goal only (True/False)
            show_arrow=True,           # Whether to draw the heading arrow (True/False)
        )
    for i in n_robots:
        generate_env_yaml(
            num_robots=i,
            robot_type="diff",
            robot_radius=0.3,
            min_clearance_factor=1.5,
            show_trajectory=True,
            show_goal=True,
            show_arrow=True,
        )