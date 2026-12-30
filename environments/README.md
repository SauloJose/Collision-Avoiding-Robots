# Environment catalog

IR-Sim YAML environments are split into the scenarios of [HeDCA-Bench](../README.md) and the
test scenarios, used by the test projects of `projects/`:

```text
environments/
├── benchmark/
│   ├── cenario0/ ... cenario6/   # scenarios of HeDCA-Bench; the ones that run: conf/scenarios.yaml
│   ├── worlds/                   # worlds shared by HPSTN and projects/basic_proj
│   ├── images.py                 # renders every scenario to results/cenarios/
│   └── test.py                   # previews one YAML and saves a screenshot
└── teste/
    ├── homo/<layout>/<kinematics>/objects/<type>/
    └── heter/<layout>/<kinematics>/objects/<type>/
```

## HeDCA-Bench scenarios

Each family of scenarios changes one factor and keeps the others fixed; the factor of each one
is in the [root README](../README.md#what-hedca-bench-isolates).

### Naming

`[NO_][H_|NH_|C_|COR_]env<N>[_low|_medium|_high]`, `[NO_]{H,NH}_R<n>_env0` in
scenario 0, or `<LAYOUT>_env6_medium` for the warehouse layouts of scenario 6. The file name
without the extension is the name used by the benchmark.

| Part | Meaning |
|---|---|
| `H_`, `NH_` | Every robot is omnidirectional (holonomic) / differential (non-holonomic) |
| `C_` | Circular robots only, with mixed kinematics (scenario 1) |
| `COR_` | Corridor with mixed kinematics and geometries (scenario 1) |
| no prefix | Original version of the scenario |
| `NO_` | Same robots without the obstacles; in scenario 2, only without the moving ones |
| `R<n>` | Number of robots (scenario 0) |
| `AISLE_`, `DOCK_`, `PICK_`, `BLOCK_` | Warehouse layout (scenario 6): narrow aisles, cross-docking, pick stations, pallet field |
| `_low`, `_medium`, `_high` | Noise level (scenario 5; the warehouse layouts of scenario 6 are all `_medium`) |

### Contents

| Scenario | World (m) | Robots | Layout |
|---|---|---|---|
| 0 | 12 × 12 | 6, 8, 10, or 14 circles (0.2 m), one kinematics | Antipodal circle, with or without 13 static obstacles |
| 1 | 12 × 12 | 14 (see below) | Antipodal circle, with or without the same 13 obstacles |
| 1 (`COR_`) | 8 × 8 | 8 (see below) | Corridor of scenario 3: four lanes, head-on |
| 2 | 22 × 22 | 6 circles (0.2 m) | Closed cross: two equal corridors (22 × 5 m), 1.5 m from the outer robots to the side walls. The robots go from one end of a corridor to the other (20 m), 1 m away from the end walls. With or without four moving obstacles (up to 0.5 m/s) placed at random in the center: two avoid the robots, two ignore them (`target_roles: obstacle`) |
| 3 | 8 × 8 | 8 circles (0.2 m) | Corridor between two walls: four lanes, head-on |
| 4 | 12 × 12 | 10 circles (0.2 m), with LiDAR | Narrow passage of HPSTN, with the dimensions of its authors: two groups swap sides through a 2 m door, in an arena of 10 m. `H_G_env4` and `NH_G_env4`: the same, with 5 circles and 5 rectangles (0.65 × 0.4 m) of the same kinematics |
| 5 | 12 × 12 | 10 circles (0.2 m) | Antipodal circle with the same 13 obstacles, clean and with three noise levels |
| 6 | 20 × 20 | 8, mixed kinematics and geometries | Warehouse: six shelves, four boxes, and ten moving obstacles (up to 0.5 m/s), each placed at random in its own free region. Five avoid the robots and five ignore them |
| 6 (`_medium` layouts) | 20 × 20 | The same 8, with a noisy LiDAR | Four more warehouses, with medium noise and 12 to 14 moving obstacles (see below) |

The 13 obstacles are nine circles and four squares. Scenarios 2 to 5 have an `H_` and an
`NH_` version of each layout. The ones a run executes are listed in
[`conf/scenarios.yaml`](../conf/scenarios.yaml). Two YAMLs are outside it, and run only with
`--scenarios`: `SO_env2` (crossroads without any obstacle, differential) and `NH_S_env3` (two
groups of five differential robots swap sides as in scenario 4, without walls).

Limits: omnidirectional robots use `vel_min: [-1.5, -1.5]` and `vel_max: [1.5, 1.5]`
(forward, lateral); differential robots use `vel_min: [0, -1.5]` and
`vel_max: [1.5, 1.5]` (linear, angular), so they cannot reverse. The goals of `env6`,
`AISLE_env6_medium`, and `PICK_env6_medium` are a permutation of their starts.

### Scenario 1: heterogeneity

The same 14 starts and goals are used in every file; only the robots change. Each file
has a `NO_` version without obstacles.

| Scenario | Kinematics | Geometry | Question |
|---|---|---|---|
| `H_env1` | 14 omni | 7 circles, 7 rectangles | Same kinematics, different geometries (holonomic) |
| `NH_env1` | 14 diff | 7 circles, 7 rectangles | Same kinematics, different geometries (non-holonomic) |
| `C_env1` | 7 omni, 7 diff | 14 circles | Same geometry, different kinematics |
| `env1` | 7 omni, 7 diff | 7 circles, 7 rectangles | Both different |
| `COR_env1` | 4 omni, 4 diff | 4 circles, 4 rectangles | Both different, in a corridor: in each lane, the two robots differ in both |

Circles have a radius of 0.2 m and rectangles are 0.65 × 0.4 m. In every scenario, green robots are
omnidirectional and blue ones are differential (a test enforces it). `C_env1`, `env1`, `COR_env1`, their
`NO_` versions, and the five YAMLs of scenario 6 mix kinematics: the benchmark runs **every** method on them
through the [onboard converter](../src/bench/README.md#mixed-kinematics).

The starts are the ones of the YAML only with `--start-jitter 0`: by default, the benchmark
displaces each of them by at most 5 cm, drawn from the episode seed.

### Noise levels (scenario 5)

The `_low`, `_medium`, and `_high` YAMLs add a `lidar2d` sensor with noise
(`std` / `angle_std`): 0.01 / 0.005, 0.05 / 0.02, and 0.15 / 0.05. IR-Sim 2.11 applies only
`std`, to the range of each beam; `angle_std` has no effect. The suffix also sets the
communication noise and the localization error of the benchmark: see
[Error modeling](../src/bench/README.md#error-modeling).

### Scenario 6: warehouse layouts

Besides `env6`, scenario 6 has four warehouse layouts. They change the layout and the amount of
moving traffic, and keep the rest:

- The team of `env6`: r0 to r7 have its kinematics and shapes, in the same order (four omni and
  four diff; four circles and four rectangles).
- Medium noise, always (`_medium`): the `lidar2d` of `NH_env5_medium` on every robot, and the
  medium communication noise and localization error of the benchmark. There are no `_low` or `_high` versions.
- The moving obstacles of `env6` (red circles of 0.15 m at up to 0.5 m/s, going back and forth), each
  drawn inside its own free region. The regions do not overlap, do not touch the static
  obstacles, and keep away from the starts and goals; many of
  them cross the path of a robot. The ones that avoid the robots use `rvo`, with a
  `neighbor_threshold` that leaves the racks out: IR-Sim sees a rack as the circle around it, which
  would block the aisles. The ones that ignore the robots use `dash`: straight to the goal and back.
- **The straight line from each start to its goal is free** (at least 0.52 m between the
  robot and the static obstacles along it). In `env6`, six of the eight lines cross a shelf;
  the methods do not plan a global path, so there part of the failures measures the layout and
  not the avoidance (a [sequence of goals](../docs/waypoints.md) can give them a route).
  The starts face the goal.

| Scenario | Layout | Robots | Moving obstacles | Question |
|---|---|---|---|---|
| `AISLE_env6_medium` | Ten racks (6.0 × 1.2 m) leave four aisles of 2.4 m along x, crossed by a main aisle of 3.0 m | Three pairs swap ends head-on in three aisles; one pair swaps ends along the main aisle, across them. In each pair, the two robots differ in kinematics and geometry | 14: in the aisles of the robots, six people at the outer ends ignore them and six AGVs next to the main aisle avoid them; two more AGVs in the main aisle avoid them | Head-on encounters in narrow aisles with people who do not give way |
| `DOCK_env6_medium` | Cross-docking: five staging rows of pallets leave four lanes of 3.0 m between the inbound and the outbound docks, cut by two cross aisles of 2.4 m | One-way lanes in alternating directions, two robots abreast in each one: the robots never meet head-on | 14: six forklifts along the cross aisles, across the lanes, ignore the robots; in the lanes, six AGVs avoid them and two forklifts ignore them | Crossing traffic that does not cooperate |
| `PICK_env6_medium` | Goods-to-person: a conveyor line at y = 10, with two openings of 2.0 m, between the pick stations and the storage | At each opening, two pairs swap places: four robots, two in each direction | 12: six operators cross the flow (below and above each opening, and in front of the stations) and ignore the robots; six AGVs (four on two transfer aisles, two in front of the storage) avoid them | A shared bottleneck in both directions |
| `BLOCK_env6_medium` | Block stacking: a 5 × 5 grid of pallet stacks (1.6 m, pitch 3.6 m) leaves streets of 2.0 m and 16 crossings | Four robots cross along x and four along y, one per street, in alternating directions | 12: they cover the 16 crossings; six people ignore the robots, six AGVs avoid them | Many crossings among small static obstacles |

Each layout gets seeds of its own (the `_medium` suffix is removed, as in scenario 5, but there is no
clean version to pair with). The description of each layout is also at the top of its YAML.

### Previews

```bash
python environments/benchmark/images.py
python environments/benchmark/test.py --environment environments/benchmark/cenario1/C_env1.yaml
```

The first command saves one PNG per YAML in `results/cenarios/cenario<N>/` without
opening windows. The second opens the scenario and saves a screenshot in
`output_dir/print_scenarios/`.

### Add a scenario

1. Save its YAML in `benchmark/cenario<N>/`. The file name, without `.yaml`, is the name of the
   scenario in the results. To isolate one factor, copy a scenario that exists and change only
   that factor: `H_G_env4` is `H_env4` with another `shape` in the odd robots, and nothing else.
2. Add the name under `N:` in [`conf/scenarios.yaml`](../conf/scenarios.yaml), at the position
   where it should run. A new environment is a new folder `cenario<N>/` and a new key `N:`, which
   `--environment N` then accepts.
3. Run `python -m unittest tests.test_benchmark`. It checks the robots of every YAML of
   `cenario*/` (names, colors, limits, overlaps, and the form of a
   [sequence of goals](#sequences-of-goals-waypoints)) and that some method runs each scenario
   of the list.

One robot of a scenario is an entry of the list `robot`:

```yaml
robot:
  - kinematics: {name: omni}          # omni: holonomic; diff: differential
    name: r0                          # r0, r1, ... in the order of the list
    shape: {name: circle, radius: 0.2}   # or {name: rectangle, length: 0.65, width: 0.4}
    state: [3.47, 1.6179, 1.0472]     # start: x (m), y (m), and heading (rad)
    goal: [8.53, 10.3821, 0.0]        # the heading of the goal is not used
    vel_max: [1.5, 1.5]               # omni: forward and lateral (m/s); diff: v (m/s) and w (rad/s)
    vel_min: [-1.5, -1.5]             # diff: [0, -1.5], without reverse
    color: 'g'                        # omni: 'g'; diff: 'b'
    plot: {show_goal: true, show_arrow: true, goal_color: 'y', show_text: true, show_goal_text: true}
```

No code changes. The kinematics of the robots choose the methods: only omnidirectional robots,
the holonomic methods; only differential ones, the non-holonomic and DRL methods; both, every
method, through the onboard converter. The seeds come from the name, so the results do not
depend on the order of the list. `_low`, `_medium`, and `_high` use the seeds of the scenario
without the suffix, and `_G_env` the ones of `_env` (`H_G_env4` those of `H_env4`), so each
variant is paired with its base; any other name gets seeds of its own. The `_low`, `_medium`, and
`_high` suffixes also set the communication noise and the localization error.

To leave a scenario out of the default run, comment out its line: `--scenarios <name>` still
runs it.

### Sequences of goals (waypoints)

A robot can go through several goals in order: write them as a list of goals **inside another
list** (three levels), because IR-Sim reads `goal` as one goal per object of the entry:

```yaml
    goal: [[[2.0, 1.25, 0.0], [18.0, 1.25, 0.0], [18.0, 2.0, 0.0]]]   # three goals; the last one ends
```

With two levels (`[[...], [...]]`), IR-Sim keeps only the first goal, without a warning; the
test of step 3 refuses that form. The robot moves on to the next goal within `--goal-tolerance`
of the current one, and the episode ends when every robot reaches its last goal. A scenario with
waypoints is a new scenario, with a name of its own. How it works and what it changes:
[`docs/waypoints.md`](../docs/waypoints.md). No scenario of the benchmark uses waypoints yet.

## Shared worlds

`benchmark/worlds/` contains the worlds used by HPSTN and by the preview in
`projects/basic_proj/entry.py`: `world`, `world_c`, `world_r`, `world_co`, `world_ro`, and
`world_do`. Their robots have the limits of the training of HPSTN, 1.5 m/s and 1.5 rad/s: the policy reads
from `world.yaml` the speed that an action of 1 means, so changing `vel_max` there changes its commands.

## Test scenarios

Test scenarios are grouped first by robot homogeneity: `homo_env_*.yaml` files belong
under `teste/homo/`, and heterogeneous `heter_env_*.yaml` files belong under
`teste/heter/`. Within each group, keep the layout, kinematics, and object categories:

- Layouts include `circular`, `random`, `dense`, `narrow`, `linear`, and
  `custom`.
- Kinematics are `holonomic`, `non_holonomic`, or `mixed`.
- Object categories are `none`, `static`, `dynamic`, or `mixed`.

For example:

```text
teste/homo/circular/holonomic/objects/none/homo_env_10.yaml
teste/heter/random/mixed/objects/static/heter_env_10.yaml
```

`utils/gerador_yaml.py` writes new test scenarios into this hierarchy. It
supports circular, random, dense, and narrow layouts; static, dynamic, and
mixed obstacles; circles and squares; and homogeneous or mixed robot teams.
Robot types and radii can each be specified as one value or as a repeated
sequence. Placement spacing is based on the largest robot radius.

Examples (run from the repository root):

```bash
python utils/gerador_yaml.py --layout circular --num-robots 10 --num-obstacles 10 --obstacle-mode static --obstacle-shape square
python utils/gerador_yaml.py --layout random --num-robots 20 --seed 7
python utils/gerador_yaml.py --layout dense --num-robots 10 --num-obstacles 20 --obstacle-mode static
python utils/gerador_yaml.py --layout random --num-robots 10 --num-obstacles 12 --obstacle-mode dynamic
python utils/gerador_yaml.py --layout narrow --num-robots 10
python utils/gerador_yaml.py --layout random --num-robots 10 --robot-types omni diff --num-obstacles 8 --obstacle-mode static
python utils/gerador_yaml.py --layout random --num-robots 10 --robot-types omni diff --robot-radii 0.18 0.3 0.45 --num-obstacles 8 --obstacle-mode static
```

`--world-size` accepts a square side length or separate width and height, for
example `--world-size 30 20`. Random layouts use `--seed` for reproducible
coordinates. Pass `--output` to select an explicit YAML path or
`--name-suffix` to distinguish generated variants. Running the script without
arguments retains the original circular batch generation.

`_wide`, `_small`, and `_alternate` suffixes distinguish existing layouts with
the same format and robot count but different world dimensions or trajectories.
The entrypoints select these YAMLs with `--teste` or `--congested` (plus `--num-robots`,
`--env-format`, `--robot-group`, `--kinematics`, `--object-type`, and `--wide`) or with
`--path`.
