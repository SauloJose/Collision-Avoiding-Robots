# Source Modules

This directory contains the reusable navigation planners, simulator adapters,
and Gymnasium integration used by the project entrypoints. Planner
implementations are intended to keep their core calculations separate from
experiment configuration; scenario selection and simulation loops are usually
defined in `projects/`.

## Reusable policy convention

New methods belong in reusable modules under `src/` and should expose a class
that groups configuration and inference (for example `RLRVOPolicy` or
`HPSTNPolicy`). Keep `projects/<project>/entry.py` as a thin runner that
selects a scenario, constructs the policy and environment, runs the
`reset()`/`step()` loop, and closes the environment. For new Gymnasium-based
projects, use [`IRSimGymEnv`](./gymnasium_env.py) by default. Add a
project-specific Gymnasium wrapper only when the policy requires custom
observations or actions. See the [policy and entrypoint guide](../projects/README.md#add-a-reusable-planner-or-policy).

## Module Overview

| Module | Main public API | Purpose |
|---|---|---|
| [`orca.py`](./orca.py) | `PyORCA` | Holonomic Optimal Reciprocal Collision Avoidance. Computes new 2D robot velocities under velocity, acceleration, neighbor, and obstacle constraints. |
| [`rvo.py`](./rvo.py) | `PyRVO` | Reciprocal Velocity Obstacles. Samples candidate velocities and resolves multi-robot choices sequentially by goal-distance priority. |
| [`vo.py`](./vo.py) | `PyVO` | Velocity Obstacles. Selects a collision-avoiding velocity for one robot from sampled, dynamically reachable velocities. |
| [`sorca.py`](./sorca.py) | `PySORCA` | Differential-drive S-ORCA. Applies ORCA to a shifted effective robot center and maps the result to wheel velocities. |
| [`nhorca.py`](./nhorca.py) | `PyNHORCA` | Non-holonomic ORCA. Accounts for bounded tracking error, projects holonomic velocities into a trackable set, and returns wheel velocities. |
| [`dwa.py`](./dwa.py) | `DWA`, `Path` | Differential-drive Dynamic Window Approach. Samples reachable linear/angular velocity pairs, predicts trajectories, scores collision-free paths, and returns the selected command and prediction. |
| [`adapter.py`](./adapter.py) | `IRSimAdapter`, `Mode` | Converts IR-Sim robot and obstacle data into planner inputs and converts planner results back into IR-Sim actions. |
| [`gymnasium_env.py`](./gymnasium_env.py) | `IRSimGymEnv` | Wraps an IR-Sim YAML scenario with Gymnasium's `reset`, `step`, `render`, and `close` interface. |
| [`gymnasium_runner.py`](./gymnasium_runner.py) | `run_adapter_policy`, `run_interface_smoke_test` | Runs an existing `IRSimAdapter` policy using Gymnasium steps, or checks the Gymnasium interface with zero actions when a project has no planner. |
| [`nn/rlrvo/`](./nn/rlrvo/README.md) | `RLRVOPolicy` | Reusable pretrained RL-RVO policy and observation pipeline. |
| [`nn/hpstn/`](./nn/hpstn/README.md) | `HPSTNPolicy` | Reusable HPSTN checkpoint policy, specialized environment, and PPO training. |

## Planner APIs

### ORCA

`PyORCA.compute_velocities(...)` operates on batches of NumPy arrays:

```python
import numpy as np

from src.orca import PyORCA

planner = PyORCA(dt=0.1, v_max=1.0, a_max=20.5, t_h=1.5, d_max=6.0)
velocities = planner.compute_velocities(
    positions=np.array([[1.0, 1.0], [3.0, 3.0]]),  # (N, 2)
    velocities=np.zeros((2, 2)),                    # (N, 2)
    goals=np.array([[9.0, 9.0], [1.0, 1.0]]),      # (N, 2)
    radii=np.array([0.3, 0.3]),                     # (N,)
)
```

The result is an `(N, 2)` array of holonomic velocities. Optional
`static_pos`, `static_radii`, and `static_lines` inputs provide circular
obstacles and line-segment boundaries. ORCA's geometric and linear-program
helpers are compiled with Numba.

### RVO

`PyRVO.compute_velocities(...)` has a batch interface compatible with ORCA and
returns an `(N, 2)` array of holonomic velocities. Its single-agent primitive,
`select_velocity(...)`, accepts obstacle dictionaries with `pos`, `v`, and
`radius`, plus an optional `reciprocal` flag. The batch implementation gives
priority to the robot nearest its goal; robots already assigned a velocity are
treated as non-reciprocal obstacles for the remaining decisions.

### VO

`PyVO.select_velocity(...)` calculates a single robot's 2D velocity. Inputs
include the robot position, current velocity and radius, goal, and a list of
obstacle dictionaries (`pos`, `v`, and `radius`). `t_h` and `d_max` configure
the collision horizon and obstacle search range. Candidate velocities are
sampled within the acceleration and speed limits; the numerical search is
compiled with Numba.

### S-ORCA and NH-ORCA

`PySORCA` and `PyNHORCA` extend `PyORCA` and expose
`compute_wheel_velocities(...)`. Both accept batched positions, headings,
current left/right wheel velocities, goals, radii, and optional static
obstacles. They return an `(N, 2)` array of left/right wheel velocities.

- S-ORCA shifts each robot's effective center by `D_scale * radius` before
  applying ORCA and maps the resulting Cartesian velocity back to wheel
  commands. Its goals must be expressed in the effective frame when calling
  `compute_wheel_velocities` directly.
- NH-ORCA expands robot radii by a bounded tracking error `E`, projects ORCA
  velocities into an approximated trackable velocity polygon, and maps them
  to wheel commands. Its goals remain in the world frame.

`IRSimAdapter` handles the goal-frame conversion required by S-ORCA when used
through its `Mode.DIFF` mode.

### DWA

`DWA.step(env, robot_id=0)` reads a differential-drive robot and its obstacles
from an IR-Sim environment and returns:

```python
action, arrived, predicted_path = dwa.step(env)
```

`action` has shape `(2, 1)` and contains linear and angular velocity.
`predicted_path` is a `Path` with `x`, `y`, and `th` arrays plus the selected
`u_v` and `u_th` command; it is `None` if no feasible trajectory is found or
the goal has been reached. This integration currently supports the primary
robot only and requires `diff` kinematics. For simulator-independent
experiments, `calc_input(...)` accepts state, goal coordinates, obstacle data,
and an optional current velocity.

## IR-Sim Adapter

`IRSimAdapter` is the common bridge used by the ORCA-family planners and RVO:

```python
from src.adapter import IRSimAdapter, Mode
from src.orca import PyORCA

planner = PyORCA()
adapter = IRSimAdapter(planner=planner, mode=Mode.OMNI)
actions, all_arrived = adapter.step(irsim_environment)
irsim_environment.step(action=actions)
```

Available modes are:

- `Mode.OMNI`: holonomic `PyORCA`; actions are `(vx, vy)`.
- `Mode.RVO`: holonomic `PyRVO`; actions are `(vx, vy)`.
- `Mode.DIFF`: differential-drive `PySORCA`; actions are `(v, omega)`.
- `Mode.NH`: non-holonomic `PyNHORCA`; actions are `(v, omega)`.

The adapter reads the environment's robots and obstacles, caches static
obstacles, extracts polygon boundaries as line segments where available,
tracks velocity buffers, checks arrival, and formats actions for IR-Sim.
Select a mode that matches both the planner and the robot kinematics.

## Gymnasium Integration

Install the project dependencies, including Gymnasium:

```powershell
pip install -r requirements.txt
```

Create an `IRSimGymEnv` around a centralized YAML scenario:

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
commands are `(vx, vy)` for holonomic robots and `(v, omega)` for
differential-drive robots. Its limits are read from the YAML. The reward is
based on progress toward goals, success, and collision by default; pass a
`reward_function` callback to customize it. For the full
observation layout, reward and termination semantics, and benchmark guidance,
see [`docs/README.md`](../docs/README.md).

Use `run_adapter_policy(...)` from `gymnasium_runner.py` to run an existing
`IRSimAdapter` policy through the Gymnasium step loop.
`run_interface_smoke_test(...)` only checks the wrapper with zero actions; it
does not run or benchmark a planner.

## Project Entrypoints

Project-specific parameters and scenario selection live under `projects/`.
The `entry.py` files run the final planner/policy in IR-Sim.
`entryGym.py` is for reinforcement-learning training: HPSTN currently
provides a PPO trainer; RL-RVO currently provides a pretrained-policy runner,
not a trainer. Classical projects do not need Gymnasium training entrypoints.
Reusable YAML scenarios are stored under `environments/`, not copied into
planner source modules.

`IRSimGymEnv` in [`gymnasium_env.py`](./gymnasium_env.py) is the reusable
IR-Sim-to-Gymnasium adapter. It supplies a general robot/obstacle observation
dictionary and native IR-Sim action commands; RL and VO-based experiments can
instantiate it directly. Specialized adapters such as `HPSTNGymEnv` may
transform those data to preserve an existing policy's learned observation
contract.

For detailed examples of comparing planners, collecting episode metrics, and
building reproducible benchmarks, see [`docs/README.md`](../docs/README.md).

## Dependencies and Notes

- ORCA, RVO, and VO use NumPy; their core numerical searches also use Numba.
- ORCA additionally uses SciPy's `cKDTree` for neighbor queries.
- S-ORCA and NH-ORCA build on the ORCA implementation.
- The IR-Sim adapter requires IR-Sim.
- Gymnasium and `IRSimGymEnv` are optional when running the original
  IR-Sim-only entrypoints.
- Planner APIs assume compatible state dimensions, robot kinematics, and
  action limits. Check the selected YAML and controller configuration before
  reusing a planner in another scenario.
