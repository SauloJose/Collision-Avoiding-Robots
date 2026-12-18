# Environment catalog

IR-Sim YAML environments are split into the scenarios of [HeDCA-Bench](../README.md) and the
test scenarios, used by the test projects of `projects/`:

```text
environments/
├── benchmark/
│   ├── cenario0/ ... cenario6/   # scenarios of HeDCA-Bench, run by src/bench/benchmark.py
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

`[NO_][H_|NH_|C_|COR_]env<N>[_low|_medium|_high]`, or `[NO_]{H,NH}_R<n>_env0` in
scenario 0. The file name without the extension is the name used by the benchmark.

| Part | Meaning |
|---|---|
| `H_`, `NH_` | Every robot is omnidirectional (holonomic) / differential (non-holonomic) |
| `C_` | Circular robots only, with mixed kinematics (scenario 1) |
| `COR_` | Corridor with mixed kinematics and geometries (scenario 1) |
| no prefix | Original version of the scenario |
| `NO_` | Same robots without the obstacles; in scenario 2, only without the moving ones |
| `R<n>` | Number of robots (scenario 0) |
| `_low`, `_medium`, `_high` | Noise level (scenario 5) |

### Contents

| Scenario | World (m) | Robots | Layout |
|---|---|---|---|
| 0 | 12 × 12 | 6, 8, 10, or 14 circles (0.2 m), one kinematics | Antipodal circle, with or without 13 static obstacles |
| 1 | 12 × 12 | 14 (see below) | Antipodal circle, with or without the same 13 obstacles |
| 1 (`COR_`) | 8 × 8 | 8 (see below) | Corridor of scenario 3: four lanes, head-on |
| 2 | 22 × 22 | 6 circles (0.2 m) | Closed cross: two equal corridors (22 × 5 m), 1.5 m from the outer robots to the side walls. The robots go from one end of a corridor to the other (20 m), 1 m away from the end walls. With or without four moving obstacles placed at random in the center: two avoid the robots, two ignore them (`target_roles: obstacle`) |
| 3 | 8 × 8 | 8 circles (0.2 m) | Corridor between two walls: four lanes, head-on |
| 4 | 12 × 12 | 10 circles (0.2 m), with LiDAR | Narrow passage of HPSTN, with the dimensions of its authors: two groups swap sides through a 2 m door, in an arena of 10 m. `H_G_env4` and `NH_G_env4`: the same, with 5 circles and 5 rectangles (0.65 × 0.4 m) of the same kinematics |
| 5 | 12 × 12 | 10 circles (0.2 m) | Antipodal circle with the same 13 obstacles, clean and with three noise levels |
| 6 | 20 × 20 | 8, mixed kinematics and geometries | Warehouse: six shelves, four boxes, and five moving obstacles, each placed at random in its own free region. Two avoid the robots (left and right columns); three ignore them (`target_roles: obstacle`: top aisle, center, and bottom aisle) |

The 13 obstacles are nine circles and four squares. Scenarios 2 to 5 have an `H_` and an
`NH_` version of each layout. Two YAMLs are outside the default lists of the benchmark:
`SO_env2` (crossroads without any obstacle, differential) and `NH_S_env3` (two groups of
five differential robots swap sides as in scenario 4, without walls).

Limits: omnidirectional robots use `vel_min: [-1.5, -1.5]` and `vel_max: [1.5, 1.5]`
(forward, lateral); differential robots use `vel_min: [0, -1.5]` and
`vel_max: [1.5, 1.5]` (linear, angular), so they cannot reverse. The goals of scenario 6
are a permutation of its starts.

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
`NO_` versions, and `env6` mix kinematics: the benchmark runs **every** method on them
through the [onboard converter](../src/bench/README.md#mixed-kinematics-scenario-1).

The starts are the ones of the YAML only with `--start-jitter 0`: by default, the benchmark
displaces each of them by at most 5 cm, drawn from the episode seed.

### Noise levels (scenario 5)

The `_low`, `_medium`, and `_high` YAMLs add a `lidar2d` sensor with noise
(`std` / `angle_std`): 0.01 / 0.005, 0.05 / 0.02, and 0.15 / 0.05. IR-Sim 2.11 applies only
`std`, to the range of each beam; `angle_std` has no effect. The suffix also sets the
communication noise of the benchmark: see
[Error Modeling](../src/bench/README.md#error-modeling-sensors-and-communication).

### Previews

```powershell
python environments\benchmark\images.py
python environments\benchmark\test.py --environment environments\benchmark\cenario1\C_env1.yaml
```

The first command saves one PNG per YAML in `results/cenarios/cenario<N>/` without
opening windows. The second opens the scenario and saves a screenshot in
`output_dir/print_scenarios/`.

## Shared worlds

`benchmark/worlds/` contains the worlds used by HPSTN and by the preview in
`projects/basic_proj/entry.py`: `world`, `world_c`, `world_r`, `world_co`, `world_ro`, and
`world_do`.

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

```powershell
python utils\gerador_yaml.py --layout circular --num-robots 10 --num-obstacles 10 --obstacle-mode static --obstacle-shape square
python utils\gerador_yaml.py --layout random --num-robots 20 --seed 7
python utils\gerador_yaml.py --layout dense --num-robots 10 --num-obstacles 20 --obstacle-mode static
python utils\gerador_yaml.py --layout random --num-robots 10 --num-obstacles 12 --obstacle-mode dynamic
python utils\gerador_yaml.py --layout narrow --num-robots 10
python utils\gerador_yaml.py --layout random --num-robots 10 --robot-types omni diff --num-obstacles 8 --obstacle-mode static
python utils\gerador_yaml.py --layout random --num-robots 10 --robot-types omni diff --robot-radii 0.18 0.3 0.45 --num-obstacles 8 --obstacle-mode static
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
