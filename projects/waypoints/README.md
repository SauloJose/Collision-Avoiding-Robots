# Waypoints: a Team Following a Sequence of Goals

> **Test project of [HeDCA-Bench](../../README.md).** It shows a team going through sequences of goals; it does not produce results of the benchmark.

Each robot goes through six waypoints, in order, while a method of the benchmark, with the same
parameters, avoids the other robots and the obstacles. The method receives one goal at a time: how the
robots move on to the next one is in [`docs/waypoints.md`](../../docs/waypoints.md).

The method is the first argument of `planner_main`, at the end of `entry.py`: to watch another one,
change this name (`"avocado"`, `"dwa"`, `"hpstn"`, or any other YAML of `conf/methods/`). The team mixes
omnidirectional and differential robots, so any method drives it, through the
[onboard converter](../../src/bench/README.md#mixed-kinematics) of the benchmark.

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
warning. The theta of a goal is not used.
