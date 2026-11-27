# Robot Navigation and Collision Avoidance Experiments with IR-Sim

This repository contains implementations and experiments with navigation and collision-avoidance methods for mobile robots in 2D environments, integrated with the [IR-Sim](https://github.com/hanruihua/ir_sim) simulator. The research goal is to compare how these methods guide robots toward their goals while avoiding other robots and static or moving obstacles—including under sensor and inter-agent communication noise.

The scenarios are shared independently of the algorithms: each planner can use the same reusable YAML environment. This makes it easier to compare methods under consistent conditions and to change a scenario once for multiple experiments. The experiments include homogeneous and heterogeneous robot groups, holonomic and non-holonomic motion, different layouts and obstacle configurations, and controlled uncertainty levels.

This work is authored by Saulo José and developed in collaboration with the Federal University of Campina Grande (UFCG). The repository separates:

- reusable planner implementations, adapters, and benchmark tooling in `src/`
- simulation entrypoints and experiment-specific settings in `projects/`
- reusable IR-Sim YAML scenarios in `environments/`
- environment-generation utilities in `utils/`

## Overview

The code implements and evaluates the following navigation and collision-avoidance methods:

- `VO` (Velocity Obstacles)
- `RVO` (Reciprocal Velocity Obstacles)
- `ORCA` (Optimal Reciprocal Collision Avoidance)
- `S-ORCA` (version for differential-drive robots with effective transformations)
- `NH-ORCA` (non-holonomic variant based on tracking error and feasible region)
- `AVOCADO` (compiled velocity-obstacle planner for omnidirectional teams)
- `DWA` (Dynamic Window Approach)
- `RL-RVO` (reinforcement-learned reciprocal velocity obstacles)
- `HPSTN` (hierarchical policy with temporal/spatial observations combining LiDAR and neighbor states)
- `RL-RAW` (end-to-end reinforcement learning policy operating directly on raw 2D LiDAR scan histories)

The main ORCA core is in `src/orca.py`, with the `PyORCA` class. IR-Sim integration is handled by the project entrypoints and supporting modules, including `src/adapter.py` for ORCA-based planners, `src/avocado.py` for AVOCADO, `src/dwa.py` for DWA, and `src/bench/` for automated multi-scenario benchmarking and noise injection.

## Project structure

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── adapter.py          # adapter between IR-Sim and ORCA-family planners
│   ├── avocado.py          # compiled AVOCADO planner bindings
│   ├── gymnasium_env.py    # Gymnasium wrapper around IR-Sim YAML environments
│   ├── gymnasium_runner.py # shared Gymnasium episode lifecycle
│   ├── orca.py             # ORCA core / PyORCA
│   ├── rvo.py              # RVO implementation
│   ├── vo.py               # VO implementation
│   ├── sorca.py            # S-ORCA extension
│   ├── nhorca.py           # NH-ORCA extension
│   ├── dwa.py              # Dynamic Window Approach controller and IR-Sim adapter
│   ├── bench/
│   │   ├── benchmark.py    # CLI benchmark runner and JSON/CSV report exporter
│   │   ├── controllers.py  # unified controller adapters for all registered methods
│   │   ├── metrics.py      # per-episode and aggregate navigation/safety metrics
│   │   └── perception.py   # inter-agent position/velocity noise model
│   ├── nn/
│   │   ├── hpstn/          # reusable HPSTN policy, observation adapter, and trainer
│   │   ├── rlrvo/          # reusable RL-RVO policy, observations, and runner
│   │   └── rlraw/          # reusable RL-RAW LiDAR observation adapter and policy
│   └── ...
├── projects/
│   ├── basic_proj/         # visual inspection of generated environments
│   ├── AVOCADO/            # AVOCADO omnidirectional planner project
│   ├── DD_AVOCADO/         # reserved scaffold
│   ├── DWA/
│   ├── Heter_CA/           # reserved scaffold
│   ├── VO_proj/
│   ├── RVO_proj/
│   ├── ORCA_proj/
│   ├── S-ORCA_proj/
│   ├── NH-ORCA_proj/
│   ├── RL_RVO_proj/
│   ├── HPSTN_proj/
│   ├── V-RVO/              # reserved scaffold
│   ├── BENCHMARK/          # benchmark CLI entrypoint
│   └── test/
├── environments/
│   ├── benchmark/
│   │   ├── cenario0/ ... cenario6/
│   │   └── worlds/
│   └── teste/
│       ├── homo/<layout>/
│       └── heter/<layout>/
├── utils/
│   └── gerador_yaml.py
└── ...
```

## Project guides

The project guides below describe implemented algorithms or identify reserved scaffolds. Guides for implemented projects explain the entrypoint's capabilities, selected scenario, and how to run or configure it:

For the reusable pattern to add an IR-Sim simulation or an RL project, see [`projects/README.md`](projects/README.md). It documents the adapter contracts, Gymnasium method signatures, training/inference entrypoints, and how to add compatible YAML scenarios.

| Project | Method or purpose | Guide |
| --- | --- | --- |
| `basic_proj` | Preview IR-Sim layouts without a navigation controller | [README](projects/basic_proj/README.md) |
| `AVOCADO` | Compiled AVOCADO planner for omnidirectional teams | [README](projects/AVOCADO/README.md) |
| `DD_AVOCADO` | Reserved scaffold; no runnable entrypoint yet | [README](projects/DD_AVOCADO/README.md) |
| `DWA` | Dynamic Window Approach | [README](projects/DWA/README.md) |
| `Heter_CA` | Reserved scaffold; no runnable entrypoint yet | [README](projects/Heter_CA/README.md) |
| `VO_proj` | Velocity Obstacles | [README](projects/VO_proj/README.md) |
| `RVO_proj` | Reciprocal Velocity Obstacles | [README](projects/RVO_proj/README.md) |
| `ORCA_proj` | Optimal Reciprocal Collision Avoidance | [README](projects/ORCA_proj/README.md) |
| `S-ORCA_proj` | Differential-drive S-ORCA | [README](projects/S-ORCA_proj/README.md) |
| `NH-ORCA_proj` | Non-holonomic NH-ORCA | [README](projects/NH-ORCA_proj/README.md) |
| `HPSTN_proj` | Trained HPSTN policy and PPO training | [README](src/nn/hpstn/README.md) |
| `RL_RVO_proj` | Pretrained RL-RVO policy runner | [RL-RVO guide](src/nn/rlrvo/README.md) |
| `V-RVO` | Reserved scaffold; no runnable entrypoint yet | [README](projects/V-RVO/README.md) |
| `BENCHMARK` | Multi-method benchmark runner, metrics, and noise evaluation | [Runner guide](src/bench/README.md) |
| `test` | ORCA/IR-Sim world-inspection utility | [README](projects/test/README.md) |

## Reusable policy architecture

New planners and learned policies should live in reusable modules under `src/` and expose a class that owns the method's configuration and inference logic. Keep `projects/<project>/entry.py` as the thin executable layer: parse experiment options, select a shared YAML world, construct the environment and policy, run the simulation, and close resources. For new Gymnasium-based projects, use `IRSimGymEnv` from `src/gymnasium_env.py`; add a specialized environment wrapper only when the policy needs a different observation or action contract. See [`projects/README.md`](projects/README.md) for the policy class and entrypoint pattern, and [`src/README.md`](src/README.md) for the reusable modules.

## Preview generated environments

`projects/basic_proj/entry.py` opens one of the reusable `environments/benchmark/worlds/*.yaml` scenarios in IR-Sim without a controller. From the repository root, list the available previews and choose one:

```powershell
python projects\basic_proj\entry.py --list
python projects\basic_proj\entry.py
python projects\basic_proj\entry.py --scenario world-co
```

Available choices are `world`, `world-r`, `world-c`, `world-ro`, and `world-co`; the default is `world-ro` (random robot placement with obstacles). Use `--steps` to set the maximum rendered simulation steps. These previews show the initial layouts only; no controller or paper trajectory is run.

## Current implementations

### VO

The module `src/vo.py` performs a search over sampled velocities around the preferred velocity and chooses the option that minimizes collision risk with neighboring agents and obstacles.

### RVO

`src/rvo.py` implements reciprocal collision avoidance by selecting a feasible velocity based on neighboring agents and the robot's goal vector.

### ORCA

`src/orca.py` contains the main ORCA implementation, including:

* ORCA constraint computation
* 2D LP optimization solving
* use of `cKDTree` for neighbor search
* support for static and dynamic obstacles
* integration with NumPy, SciPy, and `numba`

### S-ORCA and NH-ORCA

The modules `src/sorca.py` and `src/nhorca.py` extend the base ORCA logic for differential-drive and non-holonomic robots. The design keeps a separate interface from the holonomic core to support specific experimental variants.

### AVOCADO

`src/avocado.py` provides Python bindings (`PyAVOCADO`) for a compiled multi-agent navigation planner designed for omnidirectional robot teams, supporting static polygons, static circles, and moving circular obstacles.

### RL-RVO

`src/nn/rlrvo/` contains the reusable pretrained RL-RVO policy (reinforcement-learned reciprocal velocity obstacles), its observations, and its runner. `projects/RL_RVO_proj/` runs the pretrained checkpoint in IR-Sim; there is no trainer for it.

### RL-RAW

`src/nn/rlraw/` implements a pretrained deep reinforcement learning policy (`RLRAWPolicy`) and observation adapter (`RLRAWObservationAdapter`) that map temporal stacks of 2D LiDAR range scans directly to differential-drive velocity commands without relying on inter-agent state communication.

## Benchmarking and noise evaluation

The repository includes an automated benchmark suite (`src/bench/benchmark.py`, also accessible via `projects/BENCHMARK/entry.py`) that evaluates all registered methods across standardized scenarios (`cenario0` through `cenario6`) and exports summary tables, per-scenario CSVs (`*_resumo.csv`), per-episode CSVs (`*_completo.csv`), and full JSON logs under `output_dir/BENCHMARK/`.

### Running benchmarks

Run a single method or multiple methods sequentially from the repository root:

```powershell
# Run HPSTN across its default differential scenarios (including noisy variants)
python -m src.bench.benchmark --method hpstn --episodes 50 --device cuda

# Compare multiple classical and DRL methods on environment 5
python -m src.bench.benchmark --many-methods orca rvo vo avocado --cenario 5 --episodes 30
python -m src.bench.benchmark --many-methods sorca nhorca dwa hpstn rlraw --cenario 5 --episodes 30
```

### How the benchmark uses the scenarios

Each scenario is a YAML in `environments/benchmark/cenario<N>/`, and its name is the file name without the extension (e.g. `NH_R8_env0` → `cenario0/NH_R8_env0.yaml`). For every selected scenario, the benchmark runs `--episodes` episodes with seeds derived from the scenario name (reproducible and independent of the order of the list). At each step the method computes the commands, the simulator advances, and `MetricCollector` records success, collisions, clearance, arrival time, speed, and freezing from the true state.

**Scenario choice depends on the method type.** Holonomic methods (`VO`, `RVO`, `ORCA`, `AVOCADO`) use the `H_` (omni-only) scenarios; non-holonomic and DRL methods (`S-ORCA`, `NH-ORCA`, `DWA`, `HPSTN`, `RL-RVO`, `RL-RAW`) use the `NH_` (differential-only) ones.

| Command | Scenarios executed |
| --- | --- |
| `--method <m>` | Default list for the method's type (e.g. `H_*`/`NH_*`, `H1_env1`/`NH1_env1`, `cenario0`, `cenario2`–`5`) |
| `--cenario N [N ...]` | Only the scenarios of environment N, already filtered for the method's type (`--cenario 0` accepts the same rule) |
| `--scenarios name ...` | Exactly the listed names or YAML paths, **without** checking the type of the method |

**Scenario 0 — circular, varying the number of robots.** Robots are equally spaced on a circle with antipodal goals, all circles (radius 0.2) with a single kinematics per scenario, with 6, 8, 10, or 14 robots. With obstacles, it uses the same 13 static obstacles as `env1`.

| | Omni (holonomic) | Differential (non-holonomic) |
| --- | --- | --- |
| Without obstacles | `NO_H_R{6,8,10,14}_env0` | `NO_NH_R{6,8,10,14}_env0` |
| With obstacles | `H_R{6,8,10,14}_env0` | `NH_R{6,8,10,14}_env0` |

**Scenario 1 — fixed 10 robots with obstacles, testing heterogeneity.** The layout is the same in all files; only the robot types change (and `NO_E1_env1` removes the obstacles).

| Scenario | Robots |
| --- | --- |
| `env1` | Original: mixed geometries (circle/rectangle) **and** mixed kinematics (omni/diff) |
| `H1_env1` | All omni, mixed geometries |
| `NH1_env1` | All differential, mixed geometries |
| `E1_env1` | All circles, mixed kinematics (omni/diff) |
| `NO_E1_env1` | Same as `E1_env1`, without obstacles (compares mixed kinematics with and without obstacles) |

`env1`, `E1_env1`, and `NO_E1_env1` are not in the default type lists; run them with `--cenario 1` or `--scenarios`.

**Kinematics adapter (scenario 1 only).** When a scenario of environment 1 mixes omni and differential robots in the same YAML (`env1`, `E1_env1`, `NO_E1_env1`), the benchmark adapts the method's command to each robot: a holonomic method's velocity vector becomes `[v, ω]` for differential robots (turn toward the desired velocity, advance when aligned), and a differential/DRL method's `[v, ω]` becomes an omni velocity along an emulated heading for omni robots. Robots already using the method's native kinematics are untouched, and no adaptation is applied outside these scenarios. Use `--mixed-adapter off` to send the raw commands (the output name receives the suffix `_semadapt`); adapted scenarios are flagged with `kinematic_adapter: true` in the JSON.

```powershell
# Circular scenario 0 (with and without obstacles), omni methods
python -m src.bench.benchmark --method orca --cenario 0 --episodes 10

# Scenario 1 with the 4 heterogeneity types, differential method
python -m src.bench.benchmark --method dwa --cenario 1 --episodes 10

# Any specific scenarios
python -m src.bench.benchmark --method dwa --scenarios NH_R14_env0 env1 --episodes 10
```

### Sensor and communication error modeling

To evaluate controller robustness under realistic perception uncertainty without distorting ground-truth safety metrics, `MetricCollector` (`src/bench/metrics.py`) always computes collisions, clearances, and goal arrivals from the true simulator state, while controllers receive perturbed observations from two independent sources:

1. **Sensor-level noise (LiDAR):** Scenarios with `_low`, `_medium`, or `_high` suffixes configure range and angular noise directly on IR-Sim's `Lidar2D` sensor in the scenario YAML. This affects `RL-RAW` (purely LiDAR-based) and the obstacle-detection branch of `HPSTN`.
2. **Agent-level noise (Communication — `src/bench/perception.py`):** `PerceptionNoise` injects independent Gaussian noise $\mathcal{N}(0, \text{pos\_std}^2)$ per axis into perceived positions of neighboring robots (and dynamic obstacles for `VO`/`AVOCADO`) and estimates perceived velocities via finite differences smoothed by an exponential moving average (`vel_alpha`, default `0.3`). The observing robot's own pose/velocity and static obstacles remain exact.
* **Integrated methods:** `orca`, `rvo`, `sorca`, `nhorca`, `vo`, `avocado`, and `hpstn` (hybrid: receives **both** LiDAR noise for obstacles and communication noise for neighboring robots).
* **Default noise levels by scenario suffix:** `low = 0.02 m`, `medium = 0.05 m`, `high = 0.10 m` (scenarios without a suffix default to `0.0 m`).

You can control noise injection directly from the CLI across any scenario:

```powershell
# Apply custom position noise (0.05 m std) to any scenario (e.g., scenario 3)
python -m src.bench.benchmark --many-methods sorca nhorca --cenario 3 --perception-pos-std 0.05

# Test HPSTN with LiDAR noise only (disable communication noise)
python -m src.bench.benchmark --method hpstn --scenarios NH_env5_high --perception off

# Test HPSTN with communication noise only (clean LiDAR scenario + custom pos_std)
python -m src.bench.benchmark --method hpstn --scenarios NH_env5 --perception-pos-std 0.10
```

See [`src/bench/README.md`](src/bench/README.md) for detailed method capabilities, constraints, and error-model documentation.

## Environment setup

It is recommended to use a Python virtual environment and install the project dependencies:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Once configured correctly, the simulations can be executed from the repository root or inside each project directory.

## Running the simulations

The execution scripts are located inside each project folder. Environment YAML files are centralized in `environments/` and resolved from the repository path, so simulations can be started from the repository root or from a project folder.

### Basic example

```powershell
cd projects/basic_proj
python basic.py
```

### VO

```powershell
cd projects/VO_proj
python entry.py
```

### RVO

```powershell
cd projects/RVO_proj
python entry.py
```

### ORCA

```powershell
cd projects/ORCA_proj
python entry.py
```

### S-ORCA

```powershell
cd projects/S-ORCA_proj
python entry.py
```

### NH-ORCA

```powershell
cd projects/NH-ORCA_proj
python entry.py
```

### AVOCADO

```powershell
cd projects/AVOCADO
python entry.py
```

AVOCADO is the compiled planner for omnidirectional teams (`src/avocado.py`); see the [AVOCADO guide](projects/AVOCADO/README.md).

### RL-RVO

```powershell
cd projects/RL_RVO_proj
python entry.py
```

RL-RVO runs the pretrained policy from `src/nn/rlrvo/`; see the [RL-RVO guide](src/nn/rlrvo/README.md).

### DWA

```powershell
cd projects/DWA
python entry.py
```

DWA controller logic is in `src/dwa.py`; `projects/DWA/entry.py` selects and loads the environment with IR-Sim, then runs the controller through the simulator API. The current DWA environment is a 40-by-30 linear arena with one differential-drive robot, 12 static obstacles, and 3 dynamic obstacles. The static obstacles include differently sized circles and polygons placed along the route. IR-Sim plots the robot's executed trajectory, while the DWA's selected prediction is overlaid as a red dashed line (`SHOW_PREDICTED_TRAJECTORY`).

The entrypoints commonly define parameters such as `DT`, `V_MAX`, `A_MAX`, `T_H`, `D_MAX`, `MAX_NEIGHBORS`, `BASE_BIAS`, `SAFETY_MARGIN`, `ARRIVAL_THRESHOLD`, and `MAX_STEPS` directly in the file.

## Testing with Gymnasium

The planners do not need to be rewritten as Gymnasium agents. Gymnasium defines a common environment interface; existing planners can continue choosing actions while a wrapper exposes each IR-Sim scenario through `reset()` and `step()`. This repository provides that reusable wrapper in `src/gymnasium_env.py`. Conventional planners use `entry.py` to execute and visualize their final solution directly in IR-Sim; `entryGym.py` is reserved for RL training projects.

Install all project dependencies, including Gymnasium and the PyTorch runtime, from the unified requirements file:

```powershell
pip install -r requirements.txt
```

The wrapper uses a dictionary observation with:

* `robots`: each robot's position, heading, goal, current velocity, and radius
* `obstacles`: each obstacle's position, velocity, and bounding radius

The continuous action is a NumPy array with shape `(number_of_robots, 2)`. For holonomic robots its columns are `vx, vy`; for differential-drive robots they are linear and angular velocity. `step()` returns the Gymnasium five-tuple `(observation, reward, terminated, truncated, info)`. Reward encourages progress toward goals, rewards arrival, and penalizes detected collisions. Reset accepts a seed for reproducible randomized scenario initialization.

The `entry.py` files run or visualize the final planner/policy directly in IR-Sim. `entryGym.py` is for training; HPSTN currently has a PPO trainer. RL-RVO and RL-RAW currently run pretrained checkpoints and do not provide trainers. Classical planners such as VO, RVO, ORCA, NH-ORCA, S-ORCA, AVOCADO, and DWA use `IRSimGymEnv` for their shared simulation lifecycle and do not need training entrypoints.

The reusable general-purpose Gymnasium adapter is [`src/gymnasium_env.py`](src/gymnasium_env.py) (`IRSimGymEnv`), which exposes IR-Sim robot/obstacle observations and native actions. It can be instantiated directly by future RL or VO-based algorithms; project-specific wrappers such as `HPSTNObservationAdapter` and `RLRAWObservationAdapter` adapt its observations without duplicating simulation. Pass `reward_function=...` to `IRSimGymEnv` to supply an algorithm-specific reward callback; the default progress/success/collision reward remains available.

Train HPSTN from the repository root with:

```powershell
python projects\HPSTN_proj\entryGym.py --world environments\teste\homo\circular\non_holonomic\objects\none\homo_env_2.yaml --total-steps 1200000
```

RL training entrypoints use Gymnasium to interact with IR-Sim; inference and visualization entrypoints use the same simulator interface. See the [HPSTN guide](src/nn/hpstn/README.md) for training options and how to open a resulting checkpoint in IR-Sim.

## YAML scenario structure

The scenarios in `environments/` describe 2D worlds with robots, goals, obstacles, and visualization options. Benchmark scenario YAMLs are grouped in `environments/benchmark/cenario0/` through `cenario6/` (including `_low`, `_medium`, and `_high` sensor-noise variants); see [How the benchmark uses the scenarios](#how-the-benchmark-uses-the-scenarios) for the naming of scenarios 0 and 1. Reusable paper worlds remain in `environments/benchmark/worlds/`. Test environments use:

```text
environments/teste/<homo|heter>/<format>/<holonomic|non_holonomic|mixed>/objects/<none|static|dynamic|mixed>/
```

Formats describe the layout, for example `circular`, `square`, `narrow`, `cross`, `linear`, or `custom`. Object categories indicate whether the environment has no obstacles, static obstacles, dynamic obstacles, or both (`mixed`). The directory and filename use `homo` for homogeneous robots and `heter` for heterogeneous robots; for example, `homo_env_10.yaml`.

This organization separates scenario properties into four independent choices:

1. **Layout** (`<format>`): the geometry or arrangement of the world, such as `circular` or `linear`.
2. **Robot group** (`homo` or `heter`): whether the robots share the same configuration or have different configurations.
3. **Kinematics** (`holonomic` or `non_holonomic`): the motion model used by the robots.
4. **Objects** (`none`, `static`, `dynamic`, or `mixed`): which obstacles are present.

The resulting YAML files are planner-independent. For example, a circular homogeneous holonomic environment can be reused by ORCA and RVO; a circular homogeneous non-holonomic environment can be reused by S-ORCA and NH-ORCA. Environment filenames describe the robot group and scenario size rather than the planner. Suffixes such as `_wide`, `_small`, and `_alternate` distinguish layouts or trajectories that share a format and robot count, while `_low`, `_medium`, and `_high` designate noise levels in benchmark scenarios.

### Selecting an environment

Project entrypoints define the environment selection as separate variables and construct the path to the central YAML catalog. For example, the DWA entrypoint uses:

```python
ENVIRONMENT_FORMAT = "linear"
ROBOT_GROUP = "homo"
ROBOT_KINEMATICS = "non_holonomic"
OBJECT_TYPE = "mixed"
NUM_ROBOTS = 1
ENVIRONMENT_FILE = f"{ROBOT_GROUP}_env_{NUM_ROBOTS}.yaml"
```

To choose another scenario, set these values to match its directory and filename under `environments/teste/`; no project-local copy of the YAML is needed. The available combinations and naming conventions are also described in [environments/README.md](./environments/README.md).

A typical YAML structure is:

```yaml
world:
  width: 20
  height: 20
  step_time: 0.1
  sample_time: 0.1
  control_mode: manual
  collision_mode: stop

robot:
- kinematics: {name: omni}
    shape: {name: circle, radius: 0.3}
    state: [2.0, 2.0, 0.0]
    goal: [18.0, 18.0, 0.0]
    vel_max: [0.5, 0.5]
    vel_min: [-0.5, -0.5]
    color: 'blue'
```

Bulk generation of environments can be performed with the utility:

```powershell
python utils/gerador_yaml.py
```

This script generates circular YAML files for both `omni` and `diff` robots under `environments/teste/homo/circular/`, grouping them under `holonomic` and `non_holonomic`, respectively.

## Direct use of the `PyORCA` core

In addition to running with IR-Sim, the planner core can be used directly in Python:

```python
import numpy as np
from src.orca import PyORCA

planner = PyORCA(dt=0.1, v_max=0.5, a_max=20.5, t_h=1.5)

velocities = planner.compute_velocities(
    positions=np.array([[1.0, 1.0], [3.0, 3.0]]),
    velocities=np.zeros((2, 2)),
    goals=np.array([[9.0, 9.0], [1.0, 1.0]]),
    radii=np.array([0.3, 0.3]),
)

print(velocities)
```

The adapter in `src/adapter.py` encapsulates the logic needed to transform IR-Sim states into inputs compatible with this core (including per-observer perception noise when enabled).

## Current state observations

* The project is an experimental and research-oriented codebase.
* The main focus is to compare avoidance architectures and multi-robot behavior under ideal and noisy perception conditions.
* The ORCA core, its extension variants, compiled planners, and DRL policies are active and integrated into the simulation and benchmark pipelines.
* The first run may take longer due to the JIT compilation of `numba`.
* Parameters, seeds, and noise settings are automatically recorded in the benchmark JSON outputs to enable reproducible comparisons.

## Main references

The links below point to the original project/software repositories where available and to the primary research sources. Some algorithms, such as the non-holonomic extensions and DWA, are cited through their original paper or authors' project page rather than an official GitHub implementation.

| Method/component | Original repository or software | Primary paper/project source |
| --- | --- | --- |
| IR-Sim | [Official IR-Sim repository](https://github.com/hanruihua/ir-sim) | [IR-Sim project](https://github.com/hanruihua/ir-sim) |
| HPSTN | [Original HPSTN repository](https://github.com/ZCBao/hpstn/) | [HPSTN source](https://github.com/ZCBao/hpstn/) |
| ORCA / RVO2 | [Official RVO2 repository](https://github.com/snape/RVO2) | [ORCA authors' project and publications](https://gamma.cs.unc.edu/ORCA/) |
| S-ORCA | [RVO2 upstream software](https://github.com/snape/RVO2); [related third-party non-holonomic implementation](https://github.com/dongfangliu/NH-ORCA-python) | [Original S-ORCA paper and project page](https://gamma.cs.unc.edu/ORCA-DD/) |
| NH-ORCA | [RVO2 upstream software](https://github.com/snape/RVO2); [related third-party NH-ORCA implementation](https://github.com/dongfangliu/NH-ORCA-python) | [Original NH-ORCA paper](https://doi.org/10.1007/978-3-642-32723-0_15) |
| DWA | [PythonRobotics reference implementation](https://github.com/AtsushiSakai/PythonRobotics/tree/master/PathPlanning/DynamicWindowApproach) | [Fox, Burgard, and Thrun, 1997](https://doi.org/10.1109/100.580977) |
| VO | — | [Fiorini and Shiller, “Motion Planning in Dynamic Environments Using Velocity Obstacles,” 1998](https://doi.org/10.1177/027836499801700706) |
| RVO | [RVO2 official repository](https://github.com/snape/RVO2) | [van den Berg et al., “Reciprocal Velocity Obstacles for Real-Time Multi-Agent Navigation,” 2008](https://doi.org/10.1109/ROBOT.2008.4543489) |
| AVOCADO | [Official AVOCADO repository](https://github.com/dmartinezbaselga/AVOCADO) | [Martinez-Baselga et al., “AVOCADO: Adaptive Optimal Collision Avoidance Driven by Opinion,” IEEE Transactions on Robotics, 2025](https://doi.org/10.1109/TRO.2025.3552350) ([arXiv:2407.00507](https://arxiv.org/abs/2407.00507)) |
| RL-RVO | [Official RL-RVO repository](https://github.com/hanruihua/rl_rvo_nav) | [Han et al., “Reinforcement Learned Distributed Multi-Robot Navigation With Reciprocal Velocity Obstacle Shaped Rewards,” IEEE RA-L, 2022](https://doi.org/10.1109/LRA.2022.3161699) ([arXiv:2203.10229](https://arxiv.org/abs/2203.10229)) |
| Gymnasium | [Farama Gymnasium repository](https://github.com/Farama-Foundation/Gymnasium) | [Gymnasium documentation](https://gymnasium.farama.org/) |

The S-ORCA and NH-ORCA rows link to RVO2 as the upstream ORCA software, not as an implementation of those non-holonomic extensions. The linked NH-ORCA-python repository is a third-party implementation, not an official repository from the cited paper's authors. The PythonRobotics DWA example is a reference implementation and is not claimed to be the original authors' repository. The algorithms in this repository are implemented independently unless stated otherwise.

## Note

This repository is structured as an academic experimentation environment and not as a finalized public library for industrial use.

---

Author: Saulo José

Institution: Federal University of Campina Grande (UFCG)