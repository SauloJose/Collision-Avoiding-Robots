# Robot Navigation and Collision Avoidance Experiments with IR-Sim

This repository contains implementations and experiments with navigation and collision-avoidance methods for mobile robots in 2D environments, integrated with the [IR-Sim](https://github.com/hanruihua/ir_sim) simulator. The research goal is to compare how these methods guide robots toward their goals while avoiding other robots and static or moving obstacles.

The scenarios are shared independently of the algorithms: each planner can use the same reusable YAML environment. This makes it easier to compare methods under consistent conditions and to change a scenario once for multiple experiments. The experiments include homogeneous and heterogeneous robot groups, holonomic and non-holonomic motion, and different layouts and obstacle configurations.

This work is authored by Saulo José and developed in collaboration with the Federal University of Campina Grande (UFCG). The repository separates:

- reusable planner implementations and support code in `src/`
- simulation entrypoints and experiment-specific settings in `projects/`
- reusable IR-Sim YAML scenarios in `environments/`
- environment-generation utilities in `utils/`

## Overview

The code implements and tests the following methods:

- `VO` (Velocity Obstacles)
- `RVO` (Reciprocal Velocity Obstacles)
- `ORCA` (Optimal Reciprocal Collision Avoidance)
- `S-ORCA` (version for differential-drive robots with effective transformations)
- `NH-ORCA` (non-holonomic variant based on tracking error and feasible region)
- `DWA` (Dynamic Window Approach)

The main ORCA core is in `src/orca.py`, with the `PyORCA` class. IR-Sim integration is handled by the project entrypoints and supporting modules, including `src/adapter.py` for ORCA-based planners and `src/dwa.py` for DWA.

## Project structure

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── adapter.py      # adapter between IR-Sim and the planners
│   ├── gymnasium_env.py # Gymnasium wrapper around IR-Sim YAML environments
│   ├── gymnasium_runner.py
│   ├── orca.py         # ORCA core / PyORCA
│   ├── rvo.py          # RVO implementation
│   ├── vo.py           # VO implementation
│   ├── sorca.py        # S-ORCA extension
│   ├── nhorca.py       # NH-ORCA extension
│   ├── dwa.py          # Dynamic Window Approach controller and IR-Sim adapter
│   └── ...
├── projects/
│   ├── basic_proj/     # visual inspection of generated environments
│   ├── DWA/
│   ├── VO_proj/
│   ├── RVO_proj/
│   ├── ORCA_proj/
│   ├── S-ORCA_proj/
│   ├── NH-ORCA_proj/
│   ├── RLRVO_proj/
│   ├── HPSTN_proj/
│   └── test/
├── environments/
│   ├── circular/
│   │   └── homo/
│   │       ├── holonomic/
│   │       └── non_holonomic/
│   ├── linear/
│   └── custom/
├── utils/
│   └── gerador_yaml.py
├── requirements-gymnasium.txt
└── ...
```

## Preview generated environments

`projects/basic_proj/entry.py` opens one of the generated scenarios in IR-Sim without a controller. From the repository root, list the available previews and choose one:

```powershell
python projects\basic_proj\entry.py --list
python projects\basic_proj\entry.py --scenario narrow
python projects\basic_proj\entry.py --scenario heterogeneous --steps 2000
```

The `fig4-*` and `fig10-*` choices preview the eight isolated scenario reconstructions from the supplied paper figures. For example:

```powershell
python projects\basic_proj\entry.py --scenario fig4-c-circle-obstacles
python projects\basic_proj\entry.py --scenario fig10-d-narrow-passage
```

Other available previews include `circular-square`, `random-empty`, `random-static`, `random-dynamic`, `random-mixed`, `dense`, `narrow`, and `heterogeneous`. The default scenario is `random-static`; `--steps` sets the maximum rendered simulation steps. Figure 10's precomputed colored trajectories are not included because this preview does not run a controller.

## Current implementations

### VO

The module `src/vo.py` performs a search over sampled velocities around the preferred velocity and chooses the option that minimizes collision risk with neighboring agents and obstacles.

### RVO

`src/rvo.py` implements reciprocal collision avoidance by selecting a feasible velocity based on neighboring agents and the robot's goal vector.

### ORCA

`src/orca.py` contains the main ORCA implementation, including:

- ORCA constraint computation
- 2D LP optimization solving
- use of `cKDTree` for neighbor search
- support for static and dynamic obstacles
- integration with NumPy, SciPy, and `numba`

### S-ORCA and NH-ORCA

The modules `src/sorca.py` and `src/nhorca.py` extend the base ORCA logic for differential-drive and non-holonomic robots. The design keeps a separate interface from the holonomic core to support specific experimental variants.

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

### DWA

```powershell
cd projects/DWA
python entry.py
```

DWA controller logic is in `src/dwa.py`; `projects/DWA/entry.py` selects and loads the environment with IR-Sim, then runs the controller through the simulator API. The current DWA environment is a 40-by-30 linear arena with one differential-drive robot, 12 static obstacles, and 3 dynamic obstacles. The static obstacles include differently sized circles and polygons placed along the route. IR-Sim plots the robot's executed trajectory, while the DWA's selected prediction is overlaid as a red dashed line (`SHOW_PREDICTED_TRAJECTORY`).

The entrypoints commonly define parameters such as `DT`, `V_MAX`, `A_MAX`, `T_H`, `D_MAX`, `MAX_NEIGHBORS`, `BASE_BIAS`, `SAFETY_MARGIN`, `ARRIVAL_THRESHOLD`, and `MAX_STEPS` directly in the file.

## Testing with Gymnasium

The planners do not need to be rewritten as Gymnasium agents. Gymnasium defines a common environment interface; the existing planners can continue choosing actions while a wrapper exposes each IR-Sim scenario through `reset()` and `step()`. This repository provides that wrapper in `src/gymnasium_env.py`; the original IR-Sim entrypoints remain unchanged.

Install the optional dependency in addition to the project requirements:

```powershell
pip install -r requirements.txt
pip install -r requirements-gymnasium.txt
```

The wrapper uses a dictionary observation with:

- `robots`: each robot's position, heading, goal, current velocity, and radius
- `obstacles`: each obstacle's position, velocity, and bounding radius

The continuous action is a NumPy array with shape `(number_of_robots, 2)`. For holonomic robots its columns are `vx, vy`; for differential-drive robots they are linear and angular velocity. `step()` returns the Gymnasium five-tuple `(observation, reward, terminated, truncated, info)`. Reward encourages progress toward goals, rewards arrival, and penalizes detected collisions. Reset accepts a seed for reproducible randomized scenario initialization.

Each project folder has an `entryGym.py`. Run it from the repository root, for example:

```powershell
python projects/DWA/entryGym.py
python projects/ORCA_proj/entryGym.py
python projects/RVO_proj/entryGym.py
python projects/S-ORCA_proj/entryGym.py
python projects/NH-ORCA_proj/entryGym.py
python projects/VO_proj/entryGym.py
```

These entrypoints run the existing planner through Gymnasium's step interface; they do not train a reinforcement-learning policy. `basic_proj`, `test`, `HPSTN_proj`, and `RLRVO_proj` currently have no standalone planner implementation, so their `entryGym.py` scripts are interface smoke tests using zero actions. Replace that baseline with a policy once an implementation is available. To train an RL agent, define a learning objective and reward suited to the experiment, decide whether each robot is an agent or the whole robot group is one agent, and add a training loop (for example, Stable-Baselines3) separately.

## YAML scenario structure

The scenarios in `environments/` describe a 2D world with robots, goals, obstacles, and visualization options. The directory hierarchy is:

```text
environments/<format>/<heter|homo>/<holonomic|non_holonomic>/objects/<none|static|dynamic|mixed>/
```

Formats describe the layout, for example `circular`, `square`, `narrow`, `cross`, `linear`, or `custom`. Object categories indicate whether the environment has no obstacles, static obstacles, dynamic obstacles, or both (`mixed`). The directory and filename use `homo` for homogeneous robots and `heter` for heterogeneous robots; for example, `homo_env_10.yaml`.

This organization separates scenario properties into four independent choices:

1. **Layout** (`<format>`): the geometry or arrangement of the world, such as `circular` or `linear`.
2. **Robot group** (`homo` or `heter`): whether the robots share the same configuration or have different configurations.
3. **Kinematics** (`holonomic` or `non_holonomic`): the motion model used by the robots.
4. **Objects** (`none`, `static`, `dynamic`, or `mixed`): which obstacles are present.

The resulting YAML files are planner-independent. For example, a circular homogeneous holonomic environment can be reused by ORCA and RVO; a circular homogeneous non-holonomic environment can be reused by S-ORCA and NH-ORCA. Environment filenames describe the robot group and scenario size rather than the planner. Suffixes such as `_wide`, `_small`, and `_alternate` distinguish layouts or trajectories that share a format and robot count.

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

To choose another scenario, set these values to match its directory and filename under `environments/`; no project-local copy of the YAML is needed. The available combinations and naming conventions are also described in [environments/README.md](./environments/README.md).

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
    vel_max: [1.5, 1.5]
    vel_min: [-1.5, -1.5]
    color: 'blue'
```

Bulk generation of environments can be performed with the utility:

```powershell
python utils/gerador_yaml.py
```

This script generates circular YAML files for both `omni` and `diff` robots under `environments/circular/homo/`, grouping them under `holonomic` and `non_holonomic`, respectively.

## Direct use of the `PyORCA` core

In addition to running with IR-Sim, the planner core can be used directly in Python:

```python
import numpy as np
from src.orca import PyORCA

planner = PyORCA(dt=0.1, v_max=1.0, a_max=20.5, t_h=1.5)

velocities = planner.compute_velocities(
    positions=np.array([[1.0, 1.0], [3.0, 3.0]]),
    velocities=np.zeros((2, 2)),
    goals=np.array([[9.0, 9.0], [1.0, 1.0]]),
    radii=np.array([0.3, 0.3]),
)

print(velocities)
```

The adapter in `src/adapter.py` encapsulates the logic needed to transform IR-Sim states into inputs compatible with this core.

## Current state observations

- The project is an experimental and research-oriented codebase.
- The main focus is to compare avoidance architectures and multi-robot behavior.
- The ORCA core and its extension variants are active and integrated into the simulation pipeline.
- The first run may take longer due to the JIT compilation of `numba`.
- Parameters and scenarios should be recorded with each experiment to enable reproducible comparisons.

## Main references

- Fiorini, P.; Shiller, Z. Motion Planning in Dynamic Environments Using Velocity Obstacles. 1998.
- van den Berg, J. et al. Reciprocal n-Body Collision Avoidance. 2011.
- van den Berg, J. et al. Optimal Reciprocal Collision Avoidance. 2011/2013.
- Alonso-Mora, J. et al. Optimal Reciprocal Collision Avoidance for Multiple Non-Holonomic Robots. 2013.

## Note

This repository is structured as an academic experimentation environment and not as a finalized public library for industrial use.

---

Author: Saulo José  
Institution: Federal University of Campina Grande (UFCG)
