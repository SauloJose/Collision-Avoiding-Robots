# Gymnasium and IR-Sim: Integration, Testing, and Benchmarking

This guide explains how to use the algorithms of [HeDCA-Bench](../README.md)
through the Gymnasium interface, test other planners, and compare their results. The
integration is implemented in `src/gymnasium_env.py`. The `entry.py` files
execute final solutions directly in IR-Sim; `entryGym.py` is reserved for
reinforcement-learning training projects. The IR-Sim runners remain available
and do not need to be replaced.

## What Is Gymnasium?

[Gymnasium](https://gymnasium.farama.org/) is a standardized Python API for
sequential decision-making environments. An agent observes the state, selects
an action, and receives the next observation, a reward, and termination
indicators. The main environment interface is:

```python
observation, info = env.reset(seed=123)
observation, reward, terminated, truncated, info = env.step(action)
env.close()
```

- `reset()` starts an episode and can accept a seed.
- `step(action)` applies an action and returns a five-element tuple.
- `terminated` indicates that the episode ended due to a task condition, such
  as success or collision.
- `truncated` indicates that the episode was stopped by an external limit, such
  as the maximum number of steps.
- `info` contains auxiliary information that does not need to be part of the
  agent's observation.

Gymnasium provides a common contract, observation/action spaces, wrappers, and
validation tools. It does not define the navigation algorithm, simulate
physics, or automatically train an agent.

## Gymnasium and IR-Sim Have Different Roles

| Component | Responsibility in this project |
|---|---|
| **IR-Sim** | Loads YAML files, represents the world, integrates robot and obstacle dynamics, checks collisions, and can render the simulation. |
| **Gymnasium** | Defines a consistent interface for resetting an episode, sending actions, receiving observations/rewards, and reporting termination. |
| **Planner** | Chooses navigation commands. VO, RVO, ORCA, AVOCADO, S-ORCA, NH-ORCA, DD-AVOCADO, DWA, and Heter-CA remain planners; they are not, by themselves, reinforcement-learning algorithms. |
| **`IRSimGymEnv` wrapper** | Translates between the Gymnasium `reset()`/`step()` API and the IR-Sim API. |

The integration is therefore a layer on top of the existing simulator:
Gymnasium does not replace IR-Sim or require its dynamics to be reimplemented.
The original `entry.py` entrypoints, such as `projects/ORCA_proj/entry.py`,
continue to run directly on IR-Sim and are the normal choice for visualizing
the final planner behavior. For RL projects, `entryGym.py` owns the training
loop and interacts with Gymnasium's `reset()`/`step()` interface. Projects
without RL do not need an `entryGym.py`.

## The Interface Available in This Repository

The wrapper is implemented in [`src/gymnasium_env.py`](../src/gymnasium_env.py).
Example:

```python
from pathlib import Path

from src.gymnasium_env import IRSimGymEnv

env = IRSimGymEnv(
    Path("environments/teste/homo/circular/holonomic/objects/none/homo_env_2.yaml"),
    render_mode=None,       # None disables the window for tests/benchmarks
    max_episode_steps=1500,
    arrival_threshold=0.2,
)

try:
    observation, info = env.reset(seed=123)
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
finally:
    env.close()
```

### Observation

The `observation_space` is a `gymnasium.spaces.Dict`:

- `observation["robots"]`: an `(n_robots, 8)` matrix containing position
  `(x, y)`, heading, goal `(goal_x, goal_y)`, current translational velocity
  `(vx, vy)` in world coordinates, and radius.
- `observation["obstacles"]`: an `(n_obstacles, 5)` matrix containing center
  `(x, y)`, translational velocity `(vx, vy)` in world coordinates, and
  bounding radius.

Polygons are represented by their centroid, velocity, and bounding radius;
their vertices are not included in the observation. If a planner needs the
exact polygon geometry, it can read the details from
`env.sim.get_obstacle_info_list()` or the observation space can be explicitly
extended.

### Action

The `action_space` is a continuous `Box` with shape `(n_robots, 2)`. Its bounds
come from each robot's `vel_min` and `vel_max` values in the YAML:

- holonomic robot: `(v_forward, v_lateral)` in the robot body frame;
- differential-drive robot: `(v, omega)`, linear and angular velocity.

IR-Sim's `omni` kinematics interprets its two native action components as
forward and lateral velocity in the robot body frame. Planners that calculate
world-frame velocities must convert them before calling `env.step()`. The
shared `IRSimAdapter` and the built-in benchmark controllers perform that
conversion.

If the YAML mixes both kinematics, pass `command_kinematics="omni"` or `"diff"` to
`IRSimGymEnv`: every robot then accepts commands in that kinematics, and the robots
of the other type receive an
[onboard converter](../src/bench/README.md#mixed-kinematics-scenario-1).

An action with values outside the limits, an incompatible shape, or non-finite
values is rejected. If a planner returns IR-Sim commands as a list of column
vectors, convert each command to the corresponding row of two values before
calling `env.step()`.

### Reward and Termination

By default, the reward encourages reducing the average distance to the goals,
adds a bonus when all robots arrive, and applies a penalty for collision.
`info` includes `is_success`, team-level `collision`, per-robot
`robot_collisions`, `goal_distances`, and `step`. Pass a
custom `reward_function` to `IRSimGymEnv` to use a method-specific objective:

```python
def custom_reward(previous_observation, action, observation,
                  terminated, truncated, info):
    progress = previous_observation["robots"][:, :2] - observation["robots"][:, :2]
    return float(progress[:, 0].mean())

env = IRSimGymEnv(environment_path, reward_function=custom_reward)
```

The callback receives previous and current generic observations, the action,
termination flags, and the step's `info`. It must return a finite scalar. The
default reward is an initial choice, not a universal cost function; it does
not measure trajectory quality, smoothness, or control effort.

An episode terminates when all robots are within `arrival_threshold` of their
goals or the simulator indicates that it is done. A robot with a sequence of
goals ([waypoints](waypoints.md)) moves on to the next one within
`arrival_threshold` of the current one, and counts only at its last goal;
`goal_distances` and the observations use the current goal. A collision only terminates it if the
environment was created with `stop_on_collision=True`; otherwise, the robots that
collided stay still and the others continue.
It is truncated when `max_episode_steps` is reached without another terminal
condition. `env.reset(seed=...)` restarts the scenario and passes the seed to
IR-Sim to reproduce randomness supported by the simulator.

## Installation and Validation

Install the project dependencies, including Gymnasium:

```powershell
pip install -r requirements.txt
```

The official checker can validate the basic contract for a scenario:

```python
from pathlib import Path
from gymnasium.utils.env_checker import check_env

from src.gymnasium_env import IRSimGymEnv

env = IRSimGymEnv(
    Path("environments/teste/homo/circular/holonomic/objects/none/homo_env_2.yaml"),
    max_episode_steps=100,
)
try:
    check_env(env, skip_render_check=True)
finally:
    env.close()
```

To run an example with visualization, launch an entrypoint from the repository
root:

```powershell
python projects\ORCA_proj\entry.py
python projects\DWA\entry.py
```

Use `render_mode=None` in automated tests and benchmarks to reduce rendering
cost and variability.

## How to Test Another Algorithm

An algorithm that already accepts IR-Sim can be kept as is. At each iteration,
the planner calculates its actions, and the wrapper applies them through
`step()`. For the planners of this repository, use `IRSimAdapter` with the shared
episode runner:

```python
from pathlib import Path

from src.adapter import IRSimAdapter
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy
from src.orca import PyORCA

env = IRSimGymEnv(
    Path("environments/teste/homo/circular/holonomic/objects/none/homo_env_2.yaml"),
    render_mode="human",
    max_episode_steps=1500,
)
adapter = IRSimAdapter(PyORCA(dt=0.1, v_max=0.5))
adapter.reset(seed=123)
run_gymnasium_policy(env, adapter.act, max_steps=1500, seed=123)
```

The runner sends every action through `env.step(action)` and owns reset,
termination, rendering, and closure. Existing adapters can still inspect the
IR-Sim object for richer data, such as obstacle vertices.

For a planner written directly against Gymnasium observations/actions, use the
observation to calculate the action and do not access `env.sim`:

```python
observation, info = env.reset(seed=123)
while True:
    action = my_planner(observation)  # shape (n_robots, 2)
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

Before reusing a YAML, check that its kinematics match the planner and that its
action limits are appropriate. For example, a differential-drive planner
cannot be applied directly to a scenario configured for holonomic commands
without a validated control conversion. The one available in this repository is
the onboard converter (`command_kinematics`), described above.

HPSTN's `entryGym.py` trains its PPO actor-critic using `IRSimGymEnv` with
`HPSTNObservationAdapter`, while `entry.py` runs a selected trained checkpoint.
RL-RVO and Hybrid-RL provide pretrained inference without a trainer. VO, RVO, ORCA,
AVOCADO, NH-ORCA, S-ORCA, DD-AVOCADO, DWA, and Heter-CA use the shared `IRSimGymEnv` lifecycle through their
project entrypoints and do not need training entrypoints.

## Creating a Benchmark

A useful benchmark should measure more than execution time. Compare each
planner under equivalent scenarios and conditions, and save the results for
each episode. Practical metrics include:

- **success rate**: proportion of episodes where `info["is_success"]` is true;
- **collision rate**: proportion where `info["collision"]` is true;
- **steps to goal**: mean or median over successful episodes only;
- **cumulative return**: sum of rewards during an episode;
- **planning time**: time measured around the planner call, separately from
  simulation time;
- **wall-clock time per episode**: total rollout duration;
- optionally, **trajectory length/smoothness** and **control effort**, computed
  from state and command histories.

Minimal benchmark example for an algorithm using `IRSimAdapter`:

```python
from pathlib import Path
from time import perf_counter

import numpy as np

from src.adapter import IRSimAdapter
from src.gymnasium_env import IRSimGymEnv
from src.orca import PyORCA

environment_path = Path(
    "environments/teste/homo/circular/holonomic/objects/none/homo_env_2.yaml"
)
seeds = [11, 22, 33, 44, 55]
rows = []

env = IRSimGymEnv(
    environment_path,
    render_mode=None,
    max_episode_steps=1500,
)
try:
    for seed in seeds:
        env.reset(seed=seed)
        adapter = IRSimAdapter(PyORCA(dt=0.1, v_max=0.5))
        adapter.reset(seed)
        planning_seconds = 0.0
        episode_return = 0.0
        steps = 0
        episode_start = perf_counter()

        for _ in range(env.max_episode_steps):
            planning_start = perf_counter()
            commands = adapter.act(env.sim)
            planning_seconds += perf_counter() - planning_start

            action = np.clip(commands, env.action_space.low, env.action_space.high)
            _, reward, terminated, truncated, info = env.step(action.astype(np.float32))
            episode_return += reward
            steps += 1
            if terminated or truncated:
                break

        rows.append(
            {
                "seed": seed,
                "success": info["is_success"],
                "collision": info["collision"],
                "steps": steps,
                "return": episode_return,
                "planning_seconds": planning_seconds,
                "wall_seconds": perf_counter() - episode_start,
            }
        )
finally:
    env.close()

for row in rows:
    print(row)

successful_steps = [row["steps"] for row in rows if row["success"]]
print("success rate:", np.mean([row["success"] for row in rows]))
print("collision rate:", np.mean([row["collision"] for row in rows]))
print(
    "mean steps on success:",
    float(np.mean(successful_steps)) if successful_steps else None,
)
```

For another algorithm, replace `PyORCA` with another planner: `IRSimAdapter` works with all
the geometric ones. The measured planning time should include only the algorithm's decision,
not rendering or simulator integration.

### Fair Comparison and Reproducible Results

1. **Use the same scenario** when planners share kinematics and action
   semantics. A holonomic YAML is not automatically comparable to a
   differential-drive planner.
2. **Fix the world parameters**: YAML, number of robots, obstacles, speed
   limits, `step_time`, arrival criterion, and maximum number of steps.
3. **Run multiple seeds**. Use the same seed list for every planner and report
   means and variability (for example, standard deviation or a confidence
   interval), not just the best episode.
4. **Disable rendering** and warm up implementations that use JIT compilation
   before timing. If necessary, report the initial compilation cost
   separately.
5. **Reset the adapter (or create a new one) for each episode**, as in the example,
   to prevent internal buffers from one rollout contaminating the next.
6. **Save raw results** to CSV or JSON with the planner, parameters, YAML path,
   seed, code version/commit, and per-episode metrics. Compute aggregates from
   these raw records.
7. **Report failures and collisions**, as well as speed. An algorithm that
   stops early due to collisions should not appear more efficient simply
   because it executes fewer steps.

The current wrapper is a foundation for evaluation and integration, not a
complete scientific benchmark: the reward is simple, polygon observations are
summarized as bounding circles, and planning time varies with hardware, JIT,
and system load. For research results, validate success/collision semantics
for each YAML, add task-specific metrics, and document the exact configuration.
The complete benchmark of this repository is HeDCA-Bench, in `src/bench/`
([methods, scenarios, and metrics](../src/bench/README.md)).
