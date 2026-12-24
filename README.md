# HeDCA-Bench: Heterogeneous Decentralized Collision Avoidance Benchmark

**Isolating the Factors That Break Decentralized Collision Avoidance in Heterogeneous Robot Fleets**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![IR-Sim 2.11](https://img.shields.io/badge/IR--Sim-2.11-2E7D32)](https://github.com/hanruihua/ir-sim)
[![Gymnasium 1.4](https://img.shields.io/badge/Gymnasium-1.4-0081A5)](https://gymnasium.farama.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![NumPy 2.4](https://img.shields.io/badge/NumPy-2.4-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Numba 0.67](https://img.shields.io/badge/Numba-0.67-00A3E0?logo=numba&logoColor=white)](https://numba.pydata.org/)
[![Shapely 2.1](https://img.shields.io/badge/Shapely-2.1-4B8BBE)](https://shapely.readthedocs.io/)
[![Matplotlib 3.11](https://img.shields.io/badge/Matplotlib-3.11-11557C)](https://matplotlib.org/)
[![PyYAML 6.0](https://img.shields.io/badge/PyYAML-6.0-CB171E?logo=yaml&logoColor=white)](https://pyyaml.org/)
[![C++](https://img.shields.io/badge/C%2B%2B-AVOCADO%20library-00599C?logo=cplusplus&logoColor=white)](https://github.com/dmartinezbaselga/AVOCADO)
[![Cython 3](https://img.shields.io/badge/Cython-3-FFD43B)](https://cython.org/)
[![CMake](https://img.shields.io/badge/CMake-build-064F8C?logo=cmake&logoColor=white)](https://cmake.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Version 1.0.0](https://img.shields.io/badge/version-1.0.0-blue)](pyproject.toml)

HeDCA-Bench compares decentralized multi-robot collision-avoidance methods in fleets whose robots differ in shape and in kinematics. It runs on the [IR-Sim](https://github.com/hanruihua/ir-sim) simulator. In a decentralized method there is no central planner: each robot computes its own command from its own state and from what it perceives around it, through communication with its neighbors, its LiDAR, or both. Twelve methods, from velocity obstacles to deep reinforcement learning, run on the same scenarios, with the same episodes and the same metrics.

A real fleet mixes robots of different footprints and drive types, shares the space with objects that do not cooperate, crosses narrow passages, and perceives its surroundings with errors. When a method fails in such a fleet, several of these causes act at once, and the failure alone does not tell which one broke the method. HeDCA-Bench separates them: each family of scenarios changes one factor and keeps the others fixed, so a change in the results can be attributed to that factor. The last scenario combines all of them.

This work is authored by Saulo José and developed in collaboration with the Federal University of Campina Grande (UFCG). To install it, see [Installation](#installation).

## What HeDCA-Bench isolates

| Scenario | Factor | How it is isolated |
| --- | --- | --- |
| 0 | Number of robots | 6, 8, 10, and 14 identical robots on the same antipodal circle, with and without 13 static obstacles |
| 1 | Heterogeneity of the fleet | On the circle, every file has the same 14 starts and goals and only the robots change: geometry (circles and rectangles), kinematics (omnidirectional and differential), or both. `COR_env1` mixes both in the corridor of scenario 3 |
| 2 | Moving obstacles that do not communicate | The same crossroads with and without four moving obstacles: two avoid the robots, two ignore them |
| 3 | Confined space | Head-on traffic in the four lanes of a corridor between two walls |
| 4 | Bottleneck | Two groups swap sides through a 2 m door, the narrow passage of the HPSTN authors; the `_G_` versions mix circles and rectangles |
| 5 | Perception error | The same circle and obstacles, clean and with low, medium, and high noise on the LiDAR, on the communication, and on the robot's own position |
| 6 | All of them | A warehouse with mixed kinematics and geometries, shelves, boxes, and ten moving obstacles; four more warehouse layouts (narrow aisles, cross-docking, pick stations, pallet field) add medium noise and 12 to 14 moving obstacles |

The `NO_` versions remove the obstacles (in scenario 2, only the moving ones), so the interaction between robots is measured apart from the obstacles. Each method runs the versions of its own kinematics (`H_` for omnidirectional robots, `NH_` for differential ones), and the scenarios with mixed kinematics are run by every method. The contents of each YAML are in [`environments/README.md`](environments/README.md).

## How the comparison is kept fair

- **The methods follow their authors.** Each one uses the equations of its paper, the official code when there is one, and the authors' parameter values. Nothing is tuned to raise a success rate: the benchmark exists to find where each method breaks. The exception is the neighborhood, the horizons, and the angular deviation of `orca`, `avocado`, and `ddavocado`, [calibrated](src/bench/README.md#calibrated-values-orca-avocado-and-ddavocado) for circular scenarios; [`conf/README.md`](conf/README.md) compares every value with the authors' one.
- **Every method sees the same episodes.** The seeds are derived from the scenario name, and the starts are displaced by at most 5 cm, equally for every method.
- **The metrics come from the true state.** Noise changes only what the controllers perceive; success, collisions, clearance, arrival time, speed, and freezing are measured on the true state of the simulator.
- **Mixed fleets need no special case.** A method plans in one kinematics, and the [onboard converter](#mixed-kinematics-the-onboard-converter) turns its commands into the ones of each robot, as the low-level controller of a real robot would.
- **Every run is recorded.** The parameters, the seeds, and the noise settings of a run are saved in the JSON of its results, and the CSVs and the report record its configuration file and main settings.

## Methods

HeDCA-Bench implements and evaluates the following navigation and collision-avoidance methods:

- `VO` (Velocity Obstacles)
- `RVO` (Reciprocal Velocity Obstacles)
- `ORCA` (Optimal Reciprocal Collision Avoidance)
- `S-ORCA` (ORCA-DD: ORCA for differential-drive robots through an effective center)
- `NH-ORCA` (ORCA for non-holonomic robots, based on a bounded tracking error)
- `AVOCADO` (velocity-obstacle planner that adapts to the cooperation of the neighbors, with the authors' compiled library)
- `DD-AVOCADO` (AVOCADO for differential-drive robots, over the same library)
- `DWA` (Dynamic Window Approach)
- `Heter-CA` (reactive method for robots of different sizes and limits, with communication and LiDAR)
- `RL-RVO` (reinforcement-learned reciprocal velocity obstacles)
- `HPSTN` (Hierarchical Perception Spatio-Temporal Network: a learned policy that combines LiDAR and the states of the neighbors)
- `Hybrid-RL` (reinforcement learning policy over raw 2D LiDAR scans, inside a hybrid control with a PID and a safe policy)

Each method is registered by one YAML, so adding one does not change the code of HeDCA-Bench ([how to add a method](conf/methods/README.md#add-a-method)). The sources, the values, and the few choices the authors leave open are in [`src/bench/README.md`](src/bench/README.md#method-details), and `src/test_methods.py` checks them.

The nine geometric planners share one adapter: `src/scene.py` reads the IR-Sim world and `src/adapter.py` calls the planner and returns commands. `src/onboard_converter.py` drives teams that mix omnidirectional and differential robots, and `src/bench/` is HeDCA-Bench itself: it runs the methods on the scenarios, injects the noise, and measures the metrics.

## Project structure

The repository separates:

- the methods, the adapters, and HeDCA-Bench itself (`src/bench/`) in `src/`
- the **test projects** in `projects/`: each one runs a single method in IR-Sim so that its code can be checked and watched ([Test projects](#test-projects)); `projects/BENCHMARK/` is the command line of HeDCA-Bench
- the IR-Sim YAML scenarios in `environments/`
- environment-generation utilities in `utils/`
- third-party code in `extras/`

```text
.
├── README.md
├── LICENSE                  # MIT, for the code of this repository
├── THIRD_PARTY_NOTICES.md   # licenses of the third-party code and weights
├── LICENSES/                # full text of the Apache License 2.0 (ports of RVO2 and RVO)
├── pyproject.toml           # package metadata and dependencies (pip install -e .)
├── setup.py                 # for tools that still call setup.py
├── requirements.txt         # exact versions of the experiments, AVOCADO, and the project
├── conf/                    # default values of the methods, next to the authors'
│   ├── methods/             # one YAML per method: files, kinematics, and calibrated values
│   └── scenarios.yaml       # the scenarios of a run, by environment
├── src/
│   ├── scene.py             # reads circles, polygons, and moving obstacles from IR-Sim
│   ├── adapter.py           # adapter between IR-Sim and the geometric planners
│   ├── onboard_converter.py # one method driving a team with omni and diff robots
│   ├── planner_entry.py     # command line shared by the planner entrypoints
│   ├── gymnasium_env.py     # Gymnasium wrapper around IR-Sim YAML environments
│   ├── gymnasium_runner.py  # shared Gymnasium episode lifecycle
│   ├── world_utils.py       # scenario options shared by the entrypoints
│   ├── vo.py                # VO (Fiorini and Shiller)
│   ├── rvo.py               # RVO, port of the authors' RVO Library
│   ├── orca.py              # ORCA, port of the authors' RVO2 library
│   ├── sorca.py             # S-ORCA (ORCA-DD)
│   ├── nhorca.py            # NH-ORCA
│   ├── avocado.py           # AVOCADO, over the authors' compiled library
│   ├── ddavocado.py         # DD-AVOCADO, over avocado.py and the controller of nhorca.py
│   ├── dwa.py               # Dynamic Window Approach
│   ├── heterca.py           # Heter-CA
│   ├── lidar.py             # LiDAR over the true geometry (Heter-CA and Hybrid-RL)
│   ├── test_methods.py      # checks each method against its authors
│   ├── bench/               # HeDCA-Bench
│   │   ├── benchmark.py     # CLI benchmark runner and JSON/CSV report exporter
│   │   ├── config_file.py   # reads the options of the CLI from a YAML (--config)
│   │   ├── methods.py       # reads the methods of conf/methods
│   │   ├── check_methods.py # lists the registered methods and tests each one
│   │   ├── controllers.py   # runs a planner or a policy in the benchmark
│   │   ├── metrics.py       # per-episode and aggregate navigation/safety metrics
│   │   ├── eta.py           # remaining time of a run
│   │   ├── perception.py    # inter-agent position/velocity noise and localization error
│   │   └── labels.py        # robot and goal labels in the benchmark scenarios
│   └── nn/
│       ├── hpstn/           # HPSTN policy, observation adapter, and trainer
│       ├── rlrvo/           # RL-RVO policy, observations, and runner
│       └── hybridrl/        # Hybrid-RL: network, hybrid control, and LiDAR observation
├── projects/                # test projects: run and watch one method at a time
│   ├── basic_proj/          # visual inspection of generated environments
│   ├── AVOCADO/             # AVOCADO omnidirectional planner project
│   ├── DD_AVOCADO/          # AVOCADO for differential-drive robots
│   ├── DWA/
│   ├── Heter_CA/            # heterogeneous robots with communication and LiDAR
│   ├── VO_proj/
│   ├── RVO_proj/
│   ├── ORCA_proj/
│   ├── S-ORCA_proj/
│   ├── NH_ORCA_proj/
│   ├── RL_RVO_proj/
│   ├── HPSTN_proj/
│   └── BENCHMARK/           # not a test project: the command line of HeDCA-Bench
│       └── configs/         # options of the benchmark in YAML; default.yaml (all of them) is read by default
├── environments/
│   ├── benchmark/           # scenarios of HeDCA-Bench
│   │   ├── cenario0/ ... cenario6/
│   │   └── worlds/
│   └── teste/
│       ├── homo/<layout>/
│       └── heter/<layout>/
├── utils/
│   └── gerador_yaml.py
├── extras/
│   ├── AVOCADO/             # git submodule: AVOCADO library of its authors (C++ and Cython)
│   ├── pyavocado/           # builds the Python module avocado from that submodule
│   └── HybridRL/            # git submodule: network and weights used by Hybrid-RL
├── docs/                    # Gymnasium and IR-Sim concepts, parameters of the methods
└── output_dir/              # benchmark results (generated, not versioned)
```

## Test projects

The folders of `projects/` are for testing the code. Each one runs a single method in IR-Sim, with a window by default, so you can check that its implementation works and watch how it behaves on a scenario, with the same planner and parameters as the benchmark. They do not produce the results of HeDCA-Bench: those come from [`projects/BENCHMARK`](projects/BENCHMARK/README.md) (see [Running HeDCA-Bench](#running-hedca-bench)), which runs the methods with fixed seeds and records the metrics. `basic_proj` only previews worlds, without any controller, and Hybrid-RL has no test project: it runs only in the benchmark (`--method hybridrl`).

The guides below explain each project: what it runs, its default scenario, and how to run or configure it. For the pattern to add a test project or an RL method, see [`projects/README.md`](projects/README.md). It documents the adapter contracts, Gymnasium method signatures, training/inference entrypoints, and how to add compatible YAML scenarios.

| Project | What it tests | Guide |
| --- | --- | --- |
| `basic_proj` | Preview IR-Sim layouts without a navigation controller | [README](projects/basic_proj/README.md) |
| `AVOCADO` | Compiled AVOCADO planner for omnidirectional teams | [README](projects/AVOCADO/README.md) |
| `waypoints` | AVOCADO following six waypoints per robot in the warehouse of scenario 6 | [README](projects/waypoints/README.md) |
| `DD_AVOCADO` | AVOCADO for differential-drive robots | [README](projects/DD_AVOCADO/README.md) |
| `DWA` | Dynamic Window Approach | [README](projects/DWA/README.md) |
| `Heter_CA` | Reactive avoidance for heterogeneous differential-drive robots | [README](projects/Heter_CA/README.md) |
| `VO_proj` | Velocity Obstacles | [README](projects/VO_proj/README.md) |
| `RVO_proj` | Reciprocal Velocity Obstacles | [README](projects/RVO_proj/README.md) |
| `ORCA_proj` | Optimal Reciprocal Collision Avoidance | [README](projects/ORCA_proj/README.md) |
| `S-ORCA_proj` | Differential-drive S-ORCA | [README](projects/S-ORCA_proj/README.md) |
| `NH_ORCA_proj` | Non-holonomic NH-ORCA | [README](projects/NH_ORCA_proj/README.md) |
| `HPSTN_proj` | Trained HPSTN policy and PPO training | [README](src/nn/hpstn/README.md) |
| `RL_RVO_proj` | Pretrained RL-RVO policy runner | [RL-RVO guide](src/nn/rlrvo/README.md) |
| `BENCHMARK` | Not a test project: the command line of HeDCA-Bench (every method, metrics, and noise evaluation) | [Usage](projects/BENCHMARK/README.md), [methods, scenarios, and metrics](src/bench/README.md) |

## Reusable policy architecture

New planners and learned policies should live in reusable modules under `src/` and expose a class that owns the method's configuration and inference logic. Keep `projects/<project>/entry.py` as the thin executable layer: parse experiment options, select a shared YAML world, construct the environment and policy, run the simulation, and close resources. For new Gymnasium-based projects, use `IRSimGymEnv` from `src/gymnasium_env.py`; add a specialized environment wrapper only when the policy needs a different observation or action contract. See [`projects/README.md`](projects/README.md) for the policy class and entrypoint pattern, and [`src/README.md`](src/README.md) for the reusable modules.

## Preview generated environments

`projects/basic_proj/entry.py` opens one of the reusable `environments/benchmark/worlds/*.yaml` scenarios in IR-Sim without a controller. From the repository root, list the available previews and choose one:

```powershell
python projects\basic_proj\entry.py --list
python projects\basic_proj\entry.py
python projects\basic_proj\entry.py --scenario world-co
```

Available choices are `world`, `world-r`, `world-c`, `world-ro`, `world-co`, and `world-do`; the default is `world-ro` (random robot placement with obstacles). Use `--steps` to set the maximum rendered simulation steps. These previews show the initial layouts only; no controller or paper trajectory is run.

## Current implementations

### VO

`src/vo.py`: reachable velocities minus the velocity obstacles of everything around the robot, with the MV (maximum velocity) or TG (to goal) heuristic of Fiorini and Shiller.

### RVO

`src/rvo.py`: each robot, independently, picks the sampled velocity with the lowest penalty (time to collision plus distance to the preferred velocity), as in the paper and in the authors' RVO Library 1.1.1.

### ORCA

`src/orca.py`: Numba port of the authors' RVO2 library, with polygonal obstacles as hard constraints and the 2-D and 3-D linear programs. It is compared with the original C++ in the tests.

### S-ORCA and NH-ORCA

`src/sorca.py` and `src/nhorca.py` extend the ORCA of this repository to differential-drive robots: the first moves the controlled point ahead of the axle, the second restricts ORCA to the velocities the robot can follow with a bounded error.

### AVOCADO

`src/avocado.py` (`PyAVOCADO`) drives the authors' compiled library with the settings of their own scripts. The sources are the git submodule `extras/AVOCADO`, unmodified, and `extras/pyavocado` compiles them.

### DD-AVOCADO

`src/ddavocado.py` (`PyDDAVOCADO`) extends `PyAVOCADO`: the library updates the opinions and gives the half-planes, and the linear program is solved with the velocities that a differential robot can follow as a hard constraint. The authors published no code for it.

### DWA

`src/dwa.py`: dynamic window, admissible velocities on circular arcs, and the objective function of Fox, Burgard, and Thrun, which reproduces the experiments of the paper.

### Heter-CA

`src/heterca.py`: communication to predict which robots cross the path, LiDAR (`src/lidar.py`) for the obstacles, and proportional laws with the turn-right rule, written from the article. The authors published no code for it.

### RL-RVO

`src/nn/rlrvo/` contains the pretrained policy of the authors, a port of their observations, and a runner. `projects/RL_RVO_proj/` runs the checkpoint in IR-Sim; there is no trainer for it.

### Hybrid-RL

`src/nn/hybridrl/` implements the hybrid control of Fan, Long, Liu, and Pan (2020). The network drives the robot from three consecutive LiDAR scans, the goal, and the current velocity, without any communication between robots; a PID drives it in open space and when the goal is nearer than every reading, and a conservative version of the network, when something is too near. The authors published neither code nor weights: the network is the one of a third-party implementation of their previous paper, loaded from `extras/HybridRL`. The law of the PID is ours ([values and differences](conf/README.md#hybrid-rl)).

## Running HeDCA-Bench

HeDCA-Bench is run by `src/bench/benchmark.py`, also accessible via `projects/BENCHMARK/entry.py`. It evaluates the registered methods on the scenarios `cenario0` through `cenario6` and exports per-scenario CSVs (`*_summary_<date>_<time>.csv`), per-episode CSVs (`*_episodes_<date>_<time>.csv`), and full JSON logs under `output_dir/BENCHMARK/<method>/`. The report of the last run (summary tables and details per scenario) is in `projects/BENCHMARK/results/benchmark_data.txt`, or in the file of `--report`.

| Document | Contents |
| --- | --- |
| [`projects/BENCHMARK/README.md`](projects/BENCHMARK/README.md) | Commands, options, output files, and use from Python |
| [`conf/README.md`](conf/README.md) | Default values of every method next to the authors' values, the reasons for the choices, and the known limitations |
| [`src/bench/README.md`](src/bench/README.md) | Sources and parameters of each method, scenario selection, mixed kinematics, error models, and metrics |
| [`environments/README.md`](environments/README.md) | Naming and contents of every scenario |

### Commands

Run a single method or multiple methods sequentially from the repository root:

```powershell
# Run HPSTN across its default scenarios (including noisy variants)
python -m src.bench.benchmark --method hpstn --episodes 50 --device cuda

# Circular scenario 0 (with and without obstacles), holonomic method
python -m src.bench.benchmark --method orca --environment 0

# Scenario 1 (heterogeneity), several methods of both types
python -m src.bench.benchmark --many-methods orca avocado nhorca dwa hpstn --environment 1

# Any specific scenarios
python -m src.bench.benchmark --method dwa --scenarios NH_R14_env0 C_env1 --output output_dir\BENCHMARK\dwa\partial.json

# Another step time, in ms: 20 Hz instead of the 10 Hz of the YAMLs (1000 steps keep the 50 s horizon)
python -m src.bench.benchmark --method orca --environment 0 --steptime 50 --max-steps 1000

# Another configuration file (a name of projects/BENCHMARK/configs/ or a path); typed options replace the file's
python projects\BENCHMARK\entry.py --config D:\runs\my_run.yaml --episodes 1
```

Every run of HeDCA-Bench reads its options from a YAML, as the parameter files of ROS 2: [`projects/BENCHMARK/configs/default.yaml`](projects/BENCHMARK/configs/default.yaml), or the file of `--config`. `default.yaml` has every option of the benchmark (methods, scenarios, episodes, tolerances, noise levels of the communication and of the LiDAR, output folder, report file) with its default, so editing it changes the plain run; options typed on the command line replace the ones of the file. The summary table, the report, the JSON, and the CSVs record the path of the file and the main settings of the run. The rules are in [Configuration files](projects/BENCHMARK/README.md#configuration-files).

### How HeDCA-Bench uses the scenarios

Each scenario is a YAML in `environments/benchmark/cenario<N>/`, and its name is the file name without the extension (e.g. `NH_R8_env0` → `cenario0/NH_R8_env0.yaml`). The ones a run executes are listed, by environment, in [`conf/scenarios.yaml`](conf/scenarios.yaml): a new scenario is its YAML and one line in that file, without changing the code ([how](environments/README.md#add-a-scenario)). For every selected scenario, the benchmark runs `--episodes` episodes with seeds derived from the scenario name (reproducible and independent of the order of the list). In each episode the starts are displaced by at most 5 cm, drawn from the seed and equal for every method (`--start-jitter`); otherwise a deterministic method would repeat the same episode. At each step the method computes the commands, the simulator advances, and `MetricCollector` records success, collisions, clearance, arrival time, speed, and freezing from the true state. A robot can also receive a sequence of goals (waypoints): it follows them in order, and the episode ends when every robot reaches its last goal ([how](docs/waypoints.md)).

**Scenario choice depends on the method type.** Holonomic methods (`VO`, `RVO`, `ORCA`, `AVOCADO`) use the `H_` (omni-only) scenarios; non-holonomic and DRL methods (`S-ORCA`, `NH-ORCA`, `DD-AVOCADO`, `DWA`, `Heter-CA`, `HPSTN`, `RL-RVO`, `Hybrid-RL`) use the `NH_` (differential-only) ones. The mixed scenarios of environment 1 and the five warehouses of environment 6 are run by all of them. The type of each scenario comes from the kinematics of its robots, in its YAML.

| Command | Scenarios executed |
| --- | --- |
| `--method <m>` | The scenarios of `conf/scenarios.yaml` for the method's type: 26, in environments 0 to 6 |
| `--environment N [N ...]` | Only the scenarios listed under N, already filtered for the method's type |
| `--scenarios name ...` | Exactly the listed names or YAML paths, **without** checking the type of the method |

**Scenario 0 — circular, varying the number of robots.** Robots are equally spaced on a circle with antipodal goals, all circles (radius 0.2) with a single kinematics per scenario, with 6, 8, 10, or 14 robots. With obstacles, it uses the same 13 static obstacles as `env1`.

| | Omni (holonomic) | Differential (non-holonomic) |
| --- | --- | --- |
| Without obstacles | `NO_H_R{6,8,10,14}_env0` | `NO_NH_R{6,8,10,14}_env0` |
| With obstacles | `H_R{6,8,10,14}_env0` | `NH_R{6,8,10,14}_env0` |

**Scenario 1 — heterogeneity.** 14 robots on a circle, always with the same starts and goals; only the robots change. Each scenario below also has a `NO_` version, without the obstacles.

| Scenario | Robots |
| --- | --- |
| `H_env1` | All omni, mixed geometries (circle/rectangle) |
| `NH_env1` | All differential, mixed geometries |
| `C_env1` | All circles, mixed kinematics (omni/diff) |
| `env1` | Mixed geometries **and** mixed kinematics |
| `COR_env1` | Corridor of scenario 3 with 8 robots, mixed geometries **and** mixed kinematics |

### Mixed kinematics: the onboard converter

A method plans in a single kinematics, so `C_env1`, `env1`, `COR_env1`, their `NO_` versions, and the warehouses of environment 6 need a conversion for half of the robots. It is done **inside the robot**, as the low-level controller of a real one would do, by `src/onboard_converter.py`:

```text
method --[command in the method's kinematics]--> converter --[robot command]--> IR-Sim
```

* **Holonomic method, differential robot:** the requested velocity is imposed on a point 0.1 m ahead of the axle (`v = forward`, `w = lateral / 0.1`). If `[v, w]` exceeds the limits, both are reduced by the same factor, which preserves the direction; if the robot would have to reverse and cannot, it turns in place. The center deviates at most 0.1 m from the requested path, and the planners see the robot enlarged by that amount.
* **Non-holonomic or DRL method, omni robot:** the robot moves forward with `v` while its heading is integrated with `w`, reproducing exactly the motion of a differential robot.

To the method the team looks homogeneous, so every method runs on the mixed scenarios without options or special cases, and the other scenarios are not affected. In the JSON, these scenarios have `kinematic_adapter: true` and `adapter_saturation_rate`, the fraction of converted commands that had to be reduced to fit the real robot. See [`src/bench/README.md`](src/bench/README.md#mixed-kinematics-scenario-1) for the properties and for how to read these results.

### Sensor and communication error modeling

To evaluate controller robustness under perception uncertainty without distorting the safety metrics, `MetricCollector` always uses the true simulator state, while the controllers may receive perturbed observations from three independent sources:

1. **Sensor-level noise (LiDAR):** the `_low`, `_medium`, and `_high` YAMLs of scenario 5 configure range noise on IR-Sim's `Lidar2D` sensor. It affects `HPSTN` (obstacles), `Heter-CA`, and `Hybrid-RL`.
2. **Agent-level noise (communication — `src/bench/perception.py`):** `PerceptionNoise` adds independent Gaussian noise $\mathcal{N}(0, \sigma^2)$, with $\sigma$ = `pos_std`, per axis to the perceived positions of the other robots and of the moving obstacles, and estimates their velocities via finite differences smoothed by an exponential moving average (`vel_alpha`, default `0.3`). The static obstacles remain exact in the map. Default levels: `low = 0.02 m`, `medium = 0.05 m`, `high = 0.10 m`. It affects every method but `Hybrid-RL`, which does not communicate.
3. **Localization error (`src/bench/perception.py`):** the position each robot has of itself also receives independent Gaussian noise per axis at every step, with $\sigma$ = `localization_std` (`low = 0.02 m`, `medium = 0.05 m`, `high = 0.10 m`), so the robot misplaces itself in relation to its goal, to the map, and to the others. Its heading and velocity remain exact, and its LiDAR keeps measuring from where it really is. It affects every method.

```powershell
# Custom position noise (0.05 m std) on any scenario
python -m src.bench.benchmark --method avocado --environment 3 --perception-pos-std 0.05

# HPSTN with LiDAR noise only (no communication noise, no localization error)
python -m src.bench.benchmark --method hpstn --scenarios NH_env5_high --perception off

# HPSTN with communication noise only (clean LiDAR scenario + custom pos_std)
python -m src.bench.benchmark --method hpstn --scenarios NH_env5 --perception-pos-std 0.10

# Localization error only (clean scenario), or the noisy scenarios without it
python -m src.bench.benchmark --method orca --scenarios H_env5 --localization-std 0.05
python -m src.bench.benchmark --method orca --environment 5 --localization-std-levels 0 0 0
```

## Installation

Python 3.11 or newer is required; the experiments used 3.11.9, the only version tested. AVOCADO's
library is compiled during the installation, so a C++ compiler is needed too: on Windows, the
"Desktop development with C++" workload of the
[Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/); on Linux,
`g++` (the `build-essential` package); on macOS, the Xcode command line tools. pip downloads CMake
and Cython by itself.

```bash
git clone --recurse-submodules https://github.com/SauloJose/Collision-Avoiding-Robots.git
cd Collision-Avoiding-Robots
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` in PowerShell, `source .venv/bin/activate`
in Linux and macOS) and, from the root of the repository, install everything:

```bash
pip install -r requirements.txt
```

This installs the exact versions of the experiments, AVOCADO's library (`extras/pyavocado`), and the
project itself in editable mode, as described by `pyproject.toml` and `setup.py`. The installation
must be editable (`-e`): the code reads `conf/`, `environments/`, and the checkpoints from the
folder of the clone.

| Situation | What to do |
|---|---|
| No C++ compiler | `pip install -e .` installs everything except AVOCADO. Every method runs except `avocado` and `ddavocado`; `pip install ./extras/pyavocado` adds them later. |
| Cloned without `--recurse-submodules` | `git submodule update --init` downloads `extras/AVOCADO` (the sources of AVOCADO) and `extras/HybridRL` (the third-party network and weights that `hybridrl` needs). |
| GPU | First install PyTorch 2.15.0 for your CUDA version ([pytorch.org](https://pytorch.org/get-started/locally/)), then `requirements.txt`, which keeps it. The DRL methods use it with `--device cuda`. |

To check the installation, run a few steps of every method (or of the ones you name):

```bash
python -m src.bench.check_methods
```

## Running a test project

Each test project of `projects/` runs one method by itself, to check and watch its code; the results of HeDCA-Bench come from [Running HeDCA-Bench](#running-hedca-bench). Environment YAML files are centralized in `environments/` and resolved from the repository path, so the test projects can be started from the repository root or from their own folder.

The VO, RVO, ORCA, S-ORCA, NH-ORCA, AVOCADO, DD-AVOCADO, DWA, Heter-CA, and HPSTN entrypoints share the same scenario options: `--world`, `--benchmark`, `--path`, and `--teste`/`--congested` (with `--num-robots`, `--env-format`, `--kinematics`, ...). Add `--no-render` to run without a window and `--help` to see every option. The planners run with the same parameters as in the benchmark.

### Preview of a world

```powershell
cd projects/basic_proj
python entry.py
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
cd projects/NH_ORCA_proj
python entry.py
```

### AVOCADO

```powershell
cd projects/AVOCADO
python entry.py
```

AVOCADO is the compiled planner for omnidirectional teams (`src/avocado.py`); see the [AVOCADO guide](projects/AVOCADO/README.md).

### DD-AVOCADO

```powershell
cd projects/DD_AVOCADO
python entry.py
```

### Heter-CA

```powershell
cd projects/Heter_CA
python entry.py
```

### HPSTN

```powershell
cd projects/HPSTN_proj
python entry.py
```

HPSTN runs a pretrained or trained checkpoint; see the [HPSTN guide](src/nn/hpstn/README.md).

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

The planner is in `src/dwa.py` and runs for each robot of the team. The default scenario is `NH_env4`. The circular trajectory chosen by the first moving robot is drawn as a red dashed line.

## Testing with Gymnasium

The planners do not need to be rewritten as Gymnasium agents. Gymnasium defines a common environment interface; existing planners can continue choosing actions while a wrapper exposes each IR-Sim scenario through `reset()` and `step()`. This repository provides that reusable wrapper in `src/gymnasium_env.py`. Conventional planners use `entry.py` to execute and visualize their final solution directly in IR-Sim; `entryGym.py` is reserved for RL training projects.

Gymnasium and PyTorch are installed with the project ([Installation](#installation)).

The wrapper uses a dictionary observation with:

* `robots`: each robot's position, heading, goal, current velocity, and radius
* `obstacles`: each obstacle's position, velocity, and bounding radius

The continuous action is a NumPy array with shape `(number_of_robots, 2)`. For holonomic robots its columns are the forward and lateral velocity in the body frame; for differential-drive robots they are linear and angular velocity. With `command_kinematics`, a YAML that mixes both can be driven in a single one. `step()` returns the Gymnasium five-tuple `(observation, reward, terminated, truncated, info)`. Reward encourages progress toward goals, rewards arrival, and penalizes detected collisions. Reset accepts a seed for reproducible randomized scenario initialization.

The `entry.py` files run or visualize the final planner/policy directly in IR-Sim. `entryGym.py` is for training; HPSTN currently has a PPO trainer. RL-RVO and Hybrid-RL currently run pretrained checkpoints and do not provide trainers. Classical planners such as VO, RVO, ORCA, NH-ORCA, S-ORCA, AVOCADO, DD-AVOCADO, DWA, and Heter-CA use `IRSimGymEnv` for their shared simulation lifecycle and do not need training entrypoints.

The reusable general-purpose Gymnasium adapter is [`src/gymnasium_env.py`](src/gymnasium_env.py) (`IRSimGymEnv`), which exposes IR-Sim robot/obstacle observations and native actions. It can be instantiated directly by future RL or VO-based algorithms; project-specific wrappers such as `HPSTNObservationAdapter` and `HybridRLObservationAdapter` adapt its observations without duplicating simulation. Pass `reward_function=...` to `IRSimGymEnv` to supply an algorithm-specific reward callback; the default progress/success/collision reward remains available.

Train HPSTN from the repository root with:

```powershell
python projects\HPSTN_proj\entryGym.py --path environments\teste\homo\circular\non_holonomic\objects\none\homo_env_2.yaml --total-steps 1200000
```

RL training entrypoints use Gymnasium to interact with IR-Sim; inference and visualization entrypoints use the same simulator interface. See the [HPSTN guide](src/nn/hpstn/README.md) for training options and how to open a resulting checkpoint in IR-Sim.

## YAML scenario structure

The scenarios in `environments/` describe 2D worlds with robots, goals, obstacles, and visualization options. Benchmark scenario YAMLs are grouped in `environments/benchmark/cenario0/` through `cenario6/` (including `_low`, `_medium`, and `_high` sensor-noise variants); see [environments/README.md](./environments/README.md) for their naming and contents. Reusable paper worlds remain in `environments/benchmark/worlds/`. Test environments use:

```text
environments/teste/<homo|heter>/<format>/<holonomic|non_holonomic|mixed>/objects/<none|static|dynamic|mixed>/
```

Formats describe the layout: `circular`, `random`, `dense`, `narrow`, `linear`, or `custom`. Object categories indicate whether the environment has no obstacles, static obstacles, dynamic obstacles, or both (`mixed`). The directory and filename use `homo` for homogeneous robots and `heter` for heterogeneous robots; for example, `homo_env_10.yaml`.

This organization separates scenario properties into four independent choices:

1. **Layout** (`<format>`): the geometry or arrangement of the world, such as `circular` or `linear`.
2. **Robot group** (`homo` or `heter`): whether the robots share the same configuration or have different configurations.
3. **Kinematics** (`holonomic` or `non_holonomic`): the motion model used by the robots.
4. **Objects** (`none`, `static`, `dynamic`, or `mixed`): which obstacles are present.

The resulting YAML files are planner-independent. For example, a circular homogeneous holonomic environment can be reused by ORCA and RVO; a circular homogeneous non-holonomic environment can be reused by S-ORCA and NH-ORCA. Environment filenames describe the robot group and scenario size rather than the planner. Suffixes such as `_wide`, `_small`, and `_alternate` distinguish layouts or trajectories that share a format and robot count, while `_low`, `_medium`, and `_high` designate noise levels in benchmark scenarios.

### Selecting an environment

The entrypoints select the YAML through command-line options (`--world`, `--benchmark`, `--path`, or `--teste` with the choices above); no project-local copy of the YAML is needed. The available combinations and naming conventions are also described in [environments/README.md](./environments/README.md).

A typical YAML structure is:

```yaml
world:
  width: 12
  height: 12
  offset: [0, 0]
  step_time: 0.1
  control_mode: manual

robot:
  - kinematics: {name: omni}
    name: r0
    shape: {name: circle, radius: 0.2}
    state: [3.47, 1.6179, 1.0472]
    goal: [8.53, 10.3821, 0.0]
    vel_max: [1.5, 1.5]
    vel_min: [-1.5, -1.5]
    color: 'g'
```

This is the first robot of `cenario0/NO_H_R6_env0.yaml`. In the benchmark scenarios, omnidirectional
robots are green (`'g'`) and differential ones are blue.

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

planner = PyORCA(dt=0.1, v_max=0.5)  # horizons and neighbors: the values of the RVO2 examples

velocities = planner.compute_velocities(
    positions=np.array([[1.0, 1.0], [3.0, 3.0]]),
    velocities=np.zeros((2, 2)),
    goals=np.array([[9.0, 9.0], [1.0, 1.0]]),
    radii=np.array([0.3, 0.3]),
)

print(velocities)
```

`PyRVO`, `PyVO`, and `PyAVOCADO` have the same interface. Obstacles are passed as an `Obstacles` tuple (`src/scene.py`); the adapter in `src/adapter.py` builds it from IR-Sim.

## Current state observations

* The project is an experimental and research-oriented codebase.
* The main focus is to compare avoidance architectures and multi-robot behavior under ideal and noisy perception conditions.
* The ORCA core, its extension variants, compiled planners, and DRL policies are active and integrated into the simulation and benchmark pipelines.
* The first run may take longer due to the JIT compilation of `numba`.
* Parameters, seeds, and noise settings are automatically recorded in the benchmark JSON outputs to enable reproducible comparisons.
* This is HeDCA-Bench 1.0.0 (`pyproject.toml`). Compare only results produced by the same version of the methods.

## Main references

The links below point to the original project/software repositories where available and to the primary research sources. Some algorithms, such as the non-holonomic extensions and DWA, are cited through their original paper or authors' project page rather than an official GitHub implementation.

| Method/component | Original repository or software | Primary paper/project source |
| --- | --- | --- |
| IR-Sim | [Official IR-Sim repository](https://github.com/hanruihua/ir-sim) | [IR-Sim project](https://github.com/hanruihua/ir-sim) |
| HPSTN | [Official HPSTN repository](https://github.com/ZCBao/hpstn/) | [Zhou et al., “Hierarchical Perception Spatio-Temporal Network for Distributed Multi-Robot Collision Avoidance,” IEEE Transactions on Automation Science and Engineering, 2026](https://doi.org/10.1109/TASE.2026.3702740) |
| ORCA / RVO2 | [Official RVO2 repository](https://github.com/snape/RVO2) | [ORCA authors' project and publications](https://gamma.cs.unc.edu/ORCA/) |
| S-ORCA | [RVO2 upstream software](https://github.com/snape/RVO2); [related third-party non-holonomic implementation](https://github.com/dongfangliu/NH-ORCA-python) | [Original S-ORCA paper and project page](https://gamma.cs.unc.edu/ORCA-DD/) |
| NH-ORCA | [RVO2 upstream software](https://github.com/snape/RVO2); [related third-party NH-ORCA implementation](https://github.com/dongfangliu/NH-ORCA-python) | [Original NH-ORCA paper](https://doi.org/10.1007/978-3-642-32723-0_15) |
| DWA | [PythonRobotics reference implementation](https://github.com/AtsushiSakai/PythonRobotics/tree/master/PathPlanning/DynamicWindowApproach) | [Fox, Burgard, and Thrun, 1997](https://doi.org/10.1109/100.580977) ([PDF](https://www.ri.cmu.edu/pub_files/pub1/fox_dieter_1997_1/fox_dieter_1997_1.pdf)) |
| VO | — | [Fiorini and Shiller, “Motion Planning in Dynamic Environments Using Velocity Obstacles,” 1998](https://doi.org/10.1177/027836499801700706) |
| RVO | [RVO Library 1.1.1](https://gamma.cs.unc.edu/RVO2/downloads/) | [van den Berg et al., “Reciprocal Velocity Obstacles for Real-Time Multi-Agent Navigation,” 2008](https://doi.org/10.1109/ROBOT.2008.4543489) ([PDF](https://gamma-web.iacs.umd.edu/RVO/icra2008.pdf)) |
| AVOCADO | [Official AVOCADO repository](https://github.com/dmartinezbaselga/AVOCADO) | [Martinez-Baselga et al., “AVOCADO: Adaptive Optimal Collision Avoidance Driven by Opinion,” IEEE Transactions on Robotics, 2025](https://doi.org/10.1109/TRO.2025.3552350) ([arXiv:2407.00507](https://arxiv.org/abs/2407.00507)) |
| DD-AVOCADO | No code published; built over the [official AVOCADO repository](https://github.com/dmartinezbaselga/AVOCADO) | [Martinez-Baselga et al., “Adaptive Optimal Collision Avoidance of Dynamic Agents for Differential-Drive Robots,” Robotics, 2026](https://doi.org/10.3390/robotics15040072) |
| Heter-CA | No code published | [Chen et al., “Towards Efficient Distributed Collision Avoidance for Heterogeneous Mobile Robots,” IEEE Transactions on Mobile Computing, 2024](https://doi.org/10.1109/TMC.2023.3279906) |
| RL-RVO | [Official RL-RVO repository](https://github.com/hanruihua/rl_rvo_nav) | [Han et al., “Reinforcement Learned Distributed Multi-Robot Navigation With Reciprocal Velocity Obstacle Shaped Rewards,” IEEE RA-L, 2022](https://doi.org/10.1109/LRA.2022.3161699) ([arXiv:2203.10229](https://arxiv.org/abs/2203.10229)) |
| Hybrid-RL | No code published; network and weights of [rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance), a third-party implementation (Tianyu Liu) of Long et al., “Towards Optimally Decentralized Multi-Robot Collision Avoidance via Deep Reinforcement Learning,” IEEE ICRA, 2018 ([arXiv:1709.10082](https://arxiv.org/abs/1709.10082)) | Fan, Long, Liu, and Pan, “Distributed Multi-Robot Collision Avoidance via Deep Reinforcement Learning for Navigation in Complex Scenarios,” The International Journal of Robotics Research, vol. 39, no. 7, pp. 856–892, 2020 ([DOI](https://doi.org/10.1177/0278364920916531), preprint [arXiv:1808.03841](https://arxiv.org/abs/1808.03841)) |
| Gymnasium | [Farama Gymnasium repository](https://github.com/Farama-Foundation/Gymnasium) | [Gymnasium documentation](https://gymnasium.farama.org/) |

The S-ORCA and NH-ORCA rows link to RVO2 as the upstream ORCA software, not as an implementation of those non-holonomic extensions. The linked NH-ORCA-python repository is a third-party implementation, not an official repository from the cited paper's authors. The PythonRobotics DWA example is a reference implementation and is not claimed to be the original authors' repository. `src/orca.py` and `src/rvo.py` are ports of the authors' libraries (Apache License 2.0); AVOCADO and the half-planes of DD-AVOCADO run the authors' library, and HPSTN and RL-RVO the authors' networks and weights. Hybrid-RL runs the network and weights of a third-party implementation. The other algorithms are implemented from their papers.

## Note

HeDCA-Bench is structured as an academic experimentation environment and not as a finalized public library for industrial use.

## License

The code of HeDCA-Bench is under the [MIT License](LICENSE). The third-party code and weights it includes (HPSTN, RL-RVO, and the ports of RVO2 and of the RVO Library) keep the licenses of their authors, and so do the submodules, AVOCADO and rl-collision-avoidance, which are downloaded from their own repositories; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

HeDCA-Bench, version 1.0.0

Author: Saulo José

Institution: Federal University of Campina Grande (UFCG)