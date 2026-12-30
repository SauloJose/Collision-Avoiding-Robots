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

## HeDCA-Bench in motion

<p align="center">
  <img src="docs/results/gifs/avocado_S2_H_env2.gif" alt="AVOCADO navigating a crossroads with moving obstacles" width="32%">
  <img src="docs/results/gifs/avocado_S4_H_env4.gif" alt="AVOCADO navigating a narrow passage" width="32%">
  <img src="docs/results/gifs/hpstn_S0_NH_R10_env0.gif" alt="HPSTN controlling ten differential-drive robots" width="32%">
</p>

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

## A few scenarios

Representative cases of the benchmark, each driven by one of its methods (ORCA, HPSTN, or AVOCADO); the warehouse is shown at its start. Each scenario also has additional variations.

<table>
  <tr>
    <td align="center"><img src="docs/results/gifs/orca_S0_H_R14_env0.gif" alt="ORCA driving fourteen robots across a circle with static obstacles" width="300"><br><strong>Robot population</strong></td>
    <td align="center"><img src="docs/results/gifs/hpstn_S1_env1.gif" alt="HPSTN driving robots with different shapes and kinematics" width="300"><br><strong>Heterogeneous fleet</strong></td>
    <td align="center"><img src="docs/results/gifs/avocado_S2_H_env2.gif" alt="AVOCADO crossing a crossroads with moving obstacles" width="300"><br><strong>Moving obstacles</strong></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/results/gifs/avocado_S4_H_env4.gif" alt="AVOCADO taking two groups through a narrow bottleneck" width="300"><br><strong>Bottleneck</strong></td>
    <td align="center"><img src="docs/results/gifs/hpstn_S5_NH_env5_high.gif" alt="HPSTN with high perception noise" width="300"><br><strong>Perception noise</strong></td>
    <td align="center"><img src="docs/results/scenario6/env6.png" alt="Warehouse scenario combining the factors of the benchmark" width="300"><br><strong>Combined warehouse</strong></td>
  </tr>
</table>

The other four layouts of the combined warehouse, still under development:

<table>
  <tr>
    <td align="center"><img src="docs/results/scenario6/AISLE_env6_medium.png" alt="Warehouse with narrow aisles" width="220"><br><strong>Narrow aisles</strong></td>
    <td align="center"><img src="docs/results/scenario6/DOCK_env6_medium.png" alt="Cross-docking warehouse with one-way lanes" width="220"><br><strong>Cross-docking</strong></td>
    <td align="center"><img src="docs/results/scenario6/PICK_env6_medium.png" alt="Warehouse with pick stations" width="220"><br><strong>Pick stations</strong></td>
    <td align="center"><img src="docs/results/scenario6/BLOCK_env6_medium.png" alt="Pallet field with crossing streets" width="220"><br><strong>Pallet field</strong></td>
  </tr>
</table>

## How the comparison is kept fair

- **The methods follow their authors.** Each one uses the equations of its paper, the official code when there is one, and the authors' parameter values. Nothing is tuned to raise a success rate: the benchmark exists to find where each method breaks. The exception is the neighborhood, the horizons, and the angular deviation of `orca`, `avocado`, and `ddavocado`, [calibrated](docs/methods.md#calibrated-values) for circular scenarios. [`docs/methods.md`](docs/methods.md) compares every value with the authors' one.
- **The methods only decide.** The noise, the conversion of commands, the limits of the robots, and the metrics belong to the benchmark and to the simulator, equal for all of them.
- **Every method sees the same episodes.** The seeds are derived from the scenario name, and the starts are displaced by at most 5 cm, equally for every method.
- **The metrics come from the true state.** Noise changes only what the controllers perceive (the LiDAR, the state of the others, and the robot's own position); success, collisions, clearance, arrival time, speed, and freezing are measured on the true state of the simulator.
- **Mixed fleets need no special case.** A method plans in one kinematics, and an [onboard converter](src/bench/README.md#mixed-kinematics) turns its commands into the ones of each robot, as the low-level controller of a real robot would.
- **Every run is recorded.** The parameters, the seeds, and the noise settings of a run are saved in the JSON of its results, and the CSVs and the report record its configuration file and main settings.

## Methods

| Method | `--method` | Plans for | Description |
| --- | --- | --- | --- |
| [VO](docs/methods.md#vo) | `vo` | omni | Velocity Obstacles |
| [RVO](docs/methods.md#rvo) | `rvo` | omni | Reciprocal Velocity Obstacles, port of the authors' RVO Library |
| [ORCA](docs/methods.md#orca) | `orca` | omni | Optimal Reciprocal Collision Avoidance, port of the authors' RVO2 library |
| [AVOCADO](docs/methods.md#avocado) | `avocado` | omni | Velocity-obstacle planner that adapts to the cooperation of the neighbors, with the authors' compiled library |
| [S-ORCA](docs/methods.md#s-orca) | `sorca` | diff | ORCA-DD: ORCA for differential-drive robots through an effective center |
| [NH-ORCA](docs/methods.md#nh-orca) | `nhorca` | diff | ORCA for non-holonomic robots, with a bounded tracking error |
| [DD-AVOCADO](docs/methods.md#dd-avocado) | `ddavocado` | diff | AVOCADO for differential-drive robots, over the same library |
| [DWA](docs/methods.md#dwa) | `dwa` | diff | Dynamic Window Approach |
| [Heter-CA](docs/methods.md#heter-ca) | `heterca` | diff | Reactive method for robots of different sizes and limits, with communication and LiDAR |
| [RL-RVO](docs/methods.md#rl-rvo) | `rlrvo` | diff | Reinforcement-learned reciprocal velocity obstacles, with the authors' weights |
| [HPSTN](docs/methods.md#hpstn) | `hpstn` | diff | Hierarchical Perception Spatio-Temporal Network, over LiDAR and the states of the neighbors, with the authors' weights |
| [Hybrid-RL](docs/methods.md#hybrid-rl) | `hybridrl` | diff | Reinforcement learning over raw LiDAR scans, inside a hybrid control with a PID and a safe policy |

"Plans for" is the kinematics of the commands of the method: omnidirectional (holonomic) or differential. Each method is registered by one YAML, so adding one does not change the code of HeDCA-Bench ([how to add a method](conf/methods/README.md#add-a-method)). The sources, the values, and the few choices the authors leave open are in [`docs/methods.md`](docs/methods.md), and `tests/test_methods.py` checks them.

## Installation

HeDCA-Bench runs on Windows and on Linux, with Python 3.11 or newer. The experiments used Python
3.11.9 on Windows 11; the tests also pass on Ubuntu 26.04, with Python 3.11 and 3.14.

**1. The system.** AVOCADO's library is compiled during the installation, so a C++ compiler is needed
(pip downloads CMake and Cython by itself).

| System | What to install |
|---|---|
| Windows | [Python](https://www.python.org/downloads/), [Git](https://git-scm.com/), and the "Desktop development with C++" workload of the [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) |
| Linux (Debian, Ubuntu) | `sudo apt install git build-essential python3-venv python3-tk`. The last one is for the window of the simulator (`--render` and the test projects); without it, everything else runs. |

macOS needs the Xcode command line tools, and was not tested.

**2. The code**, with its submodules:

```bash
git clone --recurse-submodules https://github.com/SauloJose/Collision-Avoiding-Robots.git
cd Collision-Avoiding-Robots
```

**3. A virtual environment.** On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

On Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # without an NVIDIA GPU
```

The last line installs the CPU build of PyTorch, the one of the experiments. Without it, pip installs
the CUDA build on Linux: about 3 GB to download, most of it NVIDIA libraries.

**4. The project**, from the root of the repository:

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
| Linux with a Python older than 3.11 | [uv](https://docs.astral.sh/uv/) creates the environment with its own Python, which already opens the window: `uv venv --seed --python 3.11 .venv`, in place of `python3 -m venv .venv`. |
| The same folder on Windows and on Linux (WSL) | One environment for each system, for example `.venv` and `.venv-linux`. |

To check the installation, run a few steps of every method (or of the ones you name):

```bash
python -m src.bench.check_methods
```

## Running HeDCA-Bench

From the root of the repository, with the same commands in PowerShell and in bash:

```bash
# The 30 default scenarios of a method (the first run is slower: Numba compiles the planners)
python -m src.bench.benchmark --method orca

# Several methods on the heterogeneous scenarios
python -m src.bench.benchmark --many-methods orca avocado nhorca dwa hpstn --environment 1

# Specific scenarios, with 50 episodes and a window
python -m src.bench.benchmark --method dwa --scenarios NH_R14_env0 C_env1 --episodes 50 --render

# A learned method on the GPU
python -m src.bench.benchmark --method hpstn --device cuda

# The options of a YAML; the ones typed on the command line replace them
python -m src.bench.benchmark --config ~/runs/my_run.yaml --episodes 1
```

`python projects/BENCHMARK/entry.py` is the same command line. Without `--config`, the options come from [`projects/BENCHMARK/configs/default.yaml`](projects/BENCHMARK/configs/default.yaml), which has all of them with their defaults.

- **Scenarios.** Without `--scenarios`, a method runs the ones of [`conf/scenarios.yaml`](conf/scenarios.yaml) whose robots have its kinematics, and the mixed ones. Each name is a YAML of `environments/benchmark/cenario<N>/`; `--environment N` keeps only the ones of environment N. A new scenario is its YAML and one line in that file ([how to add one](environments/README.md#add-a-scenario)).
- **Episodes.** Each scenario runs `--episodes` episodes (10 by default), with seeds derived from its name.
- **Results.** The JSON (every episode and robot) and the CSVs (one row per scenario and one per episode) go to `output_dir/BENCHMARK/<method>/`, and the report of the last run, to `projects/BENCHMARK/results/benchmark_data.txt`. `--output` and `--report` choose other files.

Every option is in [`projects/BENCHMARK/README.md`](projects/BENCHMARK/README.md), and the definition of each metric, in [`src/bench/README.md`](src/bench/README.md#metrics).

## Test projects

The folders of `projects/` run one method in one scenario, with a window, to check its code and watch how it behaves, with the same planner and parameters as the benchmark:

```bash
python projects/ORCA_proj/entry.py
python projects/ORCA_proj/entry.py --benchmark H_env3 --seed 3
```

They do not produce the results of HeDCA-Bench. The list of projects and their options are in [`projects/README.md`](projects/README.md).

## Project structure

```text
.
├── conf/                    # what runs: one YAML per method, and the list of scenarios
├── environments/
│   ├── benchmark/           # scenarios of HeDCA-Bench (cenario0/ to cenario6/) and shared worlds
│   └── teste/               # other worlds, for the test projects
├── src/
│   ├── vo.py, rvo.py, orca.py, sorca.py, nhorca.py, avocado.py, ddavocado.py, dwa.py, heterca.py
│   ├── nn/                  # learned methods: hpstn/, rlrvo/, hybridrl/
│   ├── scene.py             # reads the IR-Sim world
│   ├── adapter.py           # connects the geometric planners to IR-Sim
│   ├── onboard_converter.py # one method driving a team with omni and diff robots
│   ├── lidar.py             # LiDAR over the true geometry (Heter-CA and Hybrid-RL)
│   ├── gymnasium_env.py     # Gymnasium environment around an IR-Sim YAML
│   ├── gymnasium_runner.py, planner_entry.py, world_utils.py   # shared by the test projects
│   └── bench/               # HeDCA-Bench: runner, noise, metrics, and reports
├── projects/                # test projects, one per method
│   └── BENCHMARK/           # command line of HeDCA-Bench and its configuration files
├── tests/                   # unit tests
├── docs/                    # documentation
├── utils/gerador_yaml.py    # generates worlds for environments/teste/
├── extras/                  # third-party code: AVOCADO and rl-collision-avoidance (git submodules)
├── requirements.txt         # exact versions of the experiments
├── pyproject.toml, setup.py # package metadata and dependencies
├── LICENSE, LICENSES/, THIRD_PARTY_NOTICES.md
└── output_dir/              # results (generated, not versioned)
```

## Documentation

| Document | Contents |
| --- | --- |
| [`docs/documentacao.pdf`](docs/documentacao.pdf) | General documentation (PDF): architecture, theory, methods, benchmark, and results. It also describes HAP-ORCA and LDO, still in development and not in every branch |
| [`docs/methods.md`](docs/methods.md) | How each method works, its values next to the authors' ones, and its limitations |
| [`src/bench/README.md`](src/bench/README.md) | How the benchmark works: a run in the code, scenarios, mixed kinematics, errors, and metrics |
| [`projects/BENCHMARK/README.md`](projects/BENCHMARK/README.md) | Commands, options, configuration files, and output files |
| [`environments/README.md`](environments/README.md) | Names and contents of every scenario, and how to add one |
| [`docs/README.md`](docs/README.md) | The other guides: source modules, Gymnasium interface, waypoints, tests, and learned methods |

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

## License

The code of HeDCA-Bench is under the [MIT License](LICENSE). The third-party code and weights it includes (HPSTN, RL-RVO, and the ports of RVO2 and of the RVO Library) keep the licenses of their authors, and so do the submodules, AVOCADO and rl-collision-avoidance, which are downloaded from their own repositories; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

HeDCA-Bench, version 1.0.0

Author: Saulo José

Institution: Federal University of Campina Grande (UFCG)