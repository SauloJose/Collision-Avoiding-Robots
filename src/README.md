# Source Modules

This directory contains the reusable navigation planners, simulator adapters,
and Gymnasium integration of [HeDCA-Bench](../README.md). They are used by the
benchmark itself, in [`bench/`](./bench/README.md), and by the test projects
of `projects/`, which run one method at a time to check its code. Planner
implementations are intended to keep their core calculations separate from
experiment configuration; scenario selection and simulation loops are usually
defined in `projects/`.

## Reusable policy convention

To run a new method in HeDCA-Bench, add its file here and one YAML in
[`conf/methods/`](../conf/methods/README.md#add-a-method); no other file has to change.

New methods belong in reusable modules under `src/` and should expose a class
that groups configuration and inference (for example `RLRVOPolicy` or
`HPSTNPolicy`). Keep `projects/<project>/entry.py` as a thin runner that
selects a scenario, constructs the policy and environment, runs the
`reset()`/`step()` loop, and closes the environment. For new Gymnasium-based
projects, use [`IRSimGymEnv`](./gymnasium_env.py) by default. Add a
policy-specific observation adapter only when the method requires custom
observations; convert policy actions to the shared native action space before
calling `step()`. See the [policy and entrypoint guide](../projects/README.md#add-a-reusable-planner-or-policy).

## Module Overview

| Module | Main public API | Purpose |
|---|---|---|
| [`vo.py`](./vo.py) | `PyVO` | Velocity Obstacles (Fiorini and Shiller). Reachable avoidance velocities with the MV or TG heuristic. |
| [`rvo.py`](./rvo.py) | `PyRVO` | Reciprocal Velocity Obstacles. Port of the authors' RVO Library 1.1.1. |
| [`orca.py`](./orca.py) | `PyORCA` | Optimal Reciprocal Collision Avoidance. Port of the authors' RVO2 library, with polygonal obstacles as hard constraints. |
| [`sorca.py`](./sorca.py) | `PySORCA` | ORCA-DD for differential-drive robots: ORCA on an effective center ahead of the axle. |
| [`nhorca.py`](./nhorca.py) | `PyNHORCA` | Non-holonomic ORCA: ORCA restricted to the velocities the robot follows with a bounded error. |
| [`avocado.py`](./avocado.py) | `PyAVOCADO` | The authors' compiled AVOCADO planner, by default with the settings of their scripts. |
| [`ddavocado.py`](./ddavocado.py) | `PyDDAVOCADO` | AVOCADO for differential-drive robots: the half-planes of the authors' library and the velocities the robot can follow. |
| [`dwa.py`](./dwa.py) | `PyDWA` | Dynamic Window Approach for differential-drive robots. |
| [`heterca.py`](./heterca.py) | `PyHeterCA` | Heter-CA: proportional laws with the turn-right rule, from communication and LiDAR. |
| [`lidar.py`](./lidar.py) | `WorldLidar` | 2D LiDAR over the true geometry of IR-Sim, with the noise of the YAML. Used by Heter-CA and Hybrid-RL. |
| [`scene.py`](./scene.py) | `read_obstacles`, `Obstacles` | Reads the IR-Sim world: static circles, polygons, and moving obstacles. |
| [`adapter.py`](./adapter.py) | `IRSimAdapter` | Calls a planner with the state of IR-Sim and converts the result into commands. |
| [`planner_entry.py`](./planner_entry.py) | `planner_main` | Command line shared by the `entry.py` of the planners. |
| [`onboard_converter.py`](./onboard_converter.py) | `install_onboard_converters`, `OnboardConverter` | Lets a single method drive a team that mixes omnidirectional and differential robots. |
| [`gymnasium_env.py`](./gymnasium_env.py) | `IRSimGymEnv` | Wraps an IR-Sim YAML scenario with Gymnasium's `reset`, `step`, `render`, and `close` interface. |
| [`gymnasium_runner.py`](./gymnasium_runner.py) | `run_gymnasium_policy` | Shares reset/step/render/close lifecycle for simulator-aware planner callbacks. |
| [`nn/rlrvo/`](./nn/rlrvo/README.md) | `RLRVOPolicy` | Reusable pretrained RL-RVO policy and observation pipeline. |
| [`nn/hpstn/`](./nn/hpstn/README.md) | `HPSTNPolicy` | Reusable HPSTN checkpoint policy, observation adapter, and PPO training. |
| [`nn/hybridrl/`](./nn/hybridrl/) | `HybridRLPolicy`, `HybridRLObservationAdapter` | Hybrid-RL: pretrained network over LiDAR scans cast on the true geometry, inside a hybrid control with a PID and a safe policy. Needs the third-party code and weights of [rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance) in `extras/HybridRL`. |
| [`bench/`](./bench/README.md) | `BenchmarkConfig`, `BenchmarkRunner` | HeDCA-Bench: benchmark runner, registry of methods (`methods.py`), controllers, metrics, and perception noise. |
| [`world_utils.py`](./world_utils.py) | `add_environment_arguments`, `selected_world_path` | Scenario options shared by the project entrypoints. |

## Planner APIs

Sources, parameter values, and the choices each implementation makes are in
[`bench/README.md`](./bench/README.md#method-details). Every planner has `reset(seed)`,
called at the start of an episode, and one of the two interfaces below.

### Holonomic planners: `PyVO`, `PyRVO`, `PyORCA`, `PyAVOCADO`

```python
import numpy as np

from src.orca import PyORCA

planner = PyORCA(dt=0.1, v_max=1.0)
velocities = planner.compute_velocities(
    positions=np.array([[1.0, 1.0], [3.0, 3.0]]),  # (N, 2)
    velocities=np.zeros((2, 2)),                    # (N, 2), world frame
    goals=np.array([[9.0, 9.0], [1.0, 1.0]]),      # (N, 2)
    radii=np.array([0.3, 0.3]),                     # (N,)
)
```

The result is an `(N, 2)` array of world-frame velocities. `compute_velocity(index, ...)`
decides for a single robot, with the same arguments. The optional last argument is an
`Obstacles` tuple (`src/scene.py`) with static circles, polygons in counter-clockwise
order (two vertices make a segment), and moving obstacles.

### Differential planners: `PySORCA`, `PyNHORCA`, `PyDDAVOCADO`, `PyDWA`, `PyHeterCA`

```python
from src.nhorca import PyNHORCA

planner = PyNHORCA(dt=0.1, v_max=1.5, w_max=1.5)
control = planner.compute_control(  # [v, w] of one robot
    0,                                              # robot index
    np.array([[1.0, 1.0], [3.0, 3.0]]),             # positions (N, 2)
    np.array([0.8, -2.3]),                          # headings (N,)
    np.zeros((2, 2)),                               # velocities (N, 2)
    np.zeros((2, 2)),                               # current commands [v, w] (N, 2)
    np.array([[9.0, 9.0], [1.0, 1.0]]),             # goals (N, 2)
    np.array([0.3, 0.3]),                           # radii (N,)
)
```

S-ORCA uses the current commands of all robots, DWA uses the ones of the robot itself, and
NH-ORCA uses the velocities: those are the holonomic velocities decided in the previous
step, which `PyNHORCA.current_velocities` keeps. DD-AVOCADO uses the measured velocities of
everyone, and Heter-CA the linear speed of the commands.

Two methods of the interface are optional. `compute_controls(...)`, without the index, decides
for the whole team in one call (DD-AVOCADO: a single simulator of the library). `sense(sim)` reads
the LiDAR of the planner (Heter-CA) and is called once per step, before the decisions.

## IR-Sim Adapter

`IRSimAdapter` connects any of those planners to IR-Sim and finds out its type from the
interface:

```python
from src.adapter import IRSimAdapter
from src.orca import PyORCA

adapter = IRSimAdapter(PyORCA())
adapter.reset(seed=7)                    # at the start of every episode
commands = adapter.act(irsim_environment)  # (N, 2)
irsim_environment.step(action=[c.reshape(2, 1) for c in commands])
```

- Commands are `[forward, lateral]` in the robot body frame or `[v, w]`, as the planner
  requested them: the environment is the one that clips.
- The static obstacles are read once per episode and the moving ones at every step.
- `radius_factor` (default `1.1`) enlarges the discs the planner sees, and a robot with an
  onboard converter is further enlarged by its tracking error.
- `perception` accepts a `PerceptionNoise` with the noisy view of each robot.

To get a planner exactly as the benchmark runs it, use
`create_controller(name, env, options)` from `src/bench/controllers.py`: the defaults of the
classes are the authors' values, and the YAMLs of `conf/methods/` replace some of them in ORCA,
AVOCADO, and DD-AVOCADO
([calibrated values](./bench/README.md#calibrated-values-orca-avocado-and-ddavocado)).

## Onboard Converter

A planner works in a single kinematics, but a YAML may mix omnidirectional and
differential robots. Pass `command_kinematics` to `IRSimGymEnv` to drive the
whole team with one method:

```python
env = IRSimGymEnv(
    "environments/benchmark/cenario1/C_env1.yaml",
    command_kinematics="omni",  # every robot accepts [forward, lateral]
)
```

Robots of the other kinematics get an onboard converter, installed as their
`robot.kf` every time the simulator is created. For the planner the team looks
homogeneous, so no other module needs a special case; the motion still follows
the kinematics and the limits of the YAML. The conversion laws, their properties,
and how to read the results are in
[`bench/README.md`](./bench/README.md#mixed-kinematics-scenario-1). Without
`command_kinematics` (the default), nothing changes.

Run its tests from the repository root with
`python -m unittest src.test_onboard_converter`, and the ones that compare each method
with its authors with `python -m unittest src.test_methods`.

## Gymnasium Integration

Gymnasium is installed with the project ([Installation](../README.md#installation)). Create an
`IRSimGymEnv` around a centralized YAML scenario:

```python
from pathlib import Path

from src.gymnasium_env import IRSimGymEnv

env = IRSimGymEnv(
    Path("environments/teste/homo/circular/holonomic/objects/none/homo_env_2.yaml"),
    render_mode=None,
    max_episode_steps=1500,
)
try:
    observation, info = env.reset(seed=123)
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
finally:
    env.close()
```

The observation is a dictionary with `robots` of shape `(N, 8)` and
`obstacles` of shape `(M, 5)`. The continuous action space has shape `(N, 2)`;
commands are `(forward, lateral)` in the body frame for holonomic robots and
`(v, omega)` for differential-drive robots. Its limits are read from the YAML. The
reward is
based on progress toward goals, success, and collision by default; pass a
`reward_function` callback to customize it. For the full
observation layout, reward and termination semantics, and benchmark guidance,
see [`docs/README.md`](../docs/README.md).

## Project Entrypoints

Project-specific parameters and scenario selection live under `projects/`.
These are test projects: their `entry.py` files run the final planner/policy
in IR-Sim, to check it and watch it on a scenario, while the results of the
benchmark come from [`bench/`](./bench/README.md).
`entryGym.py` is for reinforcement-learning training: HPSTN currently
provides a PPO trainer; RL-RVO and Hybrid-RL currently provide pretrained policies,
not trainers. Classical projects do not need Gymnasium training entrypoints.
Reusable YAML scenarios are stored under `environments/`, not copied into
planner source modules.

`IRSimGymEnv` in [`gymnasium_env.py`](./gymnasium_env.py) is the reusable
IR-Sim-to-Gymnasium adapter. It supplies a general robot/obstacle observation
dictionary and native IR-Sim action commands; projects can instantiate it
directly. Specialized observation adapters may transform those data to
preserve a policy's learned observation contract. HPSTN uses
`HPSTNObservationAdapter` with this shared environment.

For detailed examples of comparing planners, collecting episode metrics, and
building reproducible benchmarks, see [`docs/README.md`](../docs/README.md).

## Dependencies and Notes

- VO, RVO, ORCA, and DWA use NumPy; their core numerical searches also use Numba.
- S-ORCA and NH-ORCA build on the ORCA implementation, and DD-AVOCADO on the AVOCADO and the
  NH-ORCA ones.
- The IR-Sim adapter requires IR-Sim, and the entrypoints run the planners through
  `IRSimGymEnv`, so they also need Gymnasium.
- AVOCADO and DD-AVOCADO need the compiled library (`pip install ./extras/pyavocado`); the learned methods
  need PyTorch. Both are imported only when one of these methods runs.
- Planner APIs assume compatible state dimensions, robot kinematics, and
  action limits. Check the selected YAML and controller configuration before
  reusing a planner in another scenario.
