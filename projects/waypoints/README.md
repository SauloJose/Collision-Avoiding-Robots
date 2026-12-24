# Waypoints: AVOCADO Following a Sequence of Goals

> **Test project of [HeDCA-Bench](../../README.md).** It shows a team going through sequences of goals; it does not produce results of the benchmark.

Each robot goes through six waypoints, in order, with AVOCADO avoiding the other robots and the
obstacles. The planner and its parameters are the ones of the benchmark, and it receives one goal
at a time: how the robots move on to the next one is in [`docs/waypoints.md`](../../docs/waypoints.md).

## Run

From the repository root, with the [installation](../../README.md#installation) done:

```powershell
python projects\waypoints\entry.py
python projects\waypoints\entry.py --seed 3          # other moving obstacles
python projects\waypoints\entry.py --no-render       # only the messages
python projects\waypoints\entry.py --path projects\waypoints\env\<name>.yaml
```

- **Window:** the dashed line is the route of a robot, `r3.2` is the second waypoint of `r3`, the
  thin solid line is the path it traveled, and `G-r3` marks its current goal. Green robots are
  omnidirectional and blue ones are differential. Magenta obstacles avoid the robots; red ones do not.
- **Terminal:** a line each time a robot reaches a waypoint, with the time.
- The episode ends when every robot is at its sixth waypoint. A robot that collides stops for
  good (IR-Sim), so an episode with a collision runs until `--max-steps`.

## Scenarios

| File | Contents |
|---|---|
| [`env/WP_env6.yaml`](env/WP_env6.yaml) | The warehouse `env6` of scenario 6, with the same robots, starts, and shelves. The sixth waypoint of each robot is its goal in `env6`; the other five take it along the aisles. Twelve moving obstacles of its own, from 0.4 to 0.8 m/s: circles, rectangles, triangles, and hexagons. Six avoid the robots (magenta) and six do not (red) |

The region of each moving obstacle stays away from every waypoint: an obstacle that stops after a
collision would otherwise sit on one, and the robot could never reach it.

To add one, save a YAML in `env/`. The goals of one robot need **three levels**,
`goal: [[[x, y, theta], [x, y, theta]]]`; with two, IR-Sim keeps only the first goal, without a
warning. The theta of a goal is not used by AVOCADO.

To watch another method, change its name and `command_kinematics` at the end of `entry.py`: `"omni"`
for the holonomic methods and `"diff"` for the others (HPSTN and the learned ones included).

AVOCADO commands omnidirectional robots. The differential ones of `env6` receive the
[onboard converter](../../src/bench/README.md#mixed-kinematics-scenario-1) of the benchmark.
