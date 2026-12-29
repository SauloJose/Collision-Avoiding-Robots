# Gymnasium and IR-Sim

How [HeDCA-Bench](../README.md) uses the simulator: what Gymnasium and IR-Sim do, the environment that joins
them (`IRSimGymEnv`), and how to drive it with a planner or with a policy.

- [Roles](#roles)
- [The environment](#the-environment): [observation](#observation), [action](#action), [reward](#reward),
  [end of an episode](#end-of-an-episode)
- [Running a planner](#running-a-planner)
- [A specialized observation](#a-specialized-observation)

## Roles

| Component | What it does here |
|---|---|
| **IR-Sim** | Loads the YAML, represents the world, integrates the motion of the robots and of the obstacles, simulates the LiDARs, detects the collisions, and draws the window. |
| **Gymnasium** | Only an interface: `reset()` starts an episode, and `step(action)` applies an action and returns the next observation, a reward, and whether the episode ended. It has no physics and no algorithm. |
| **`IRSimGymEnv`** | Translates one into the other ([`src/gymnasium_env.py`](../src/gymnasium_env.py)). |
| **Method** | Chooses the commands. The planners read the simulator, and the networks read an observation; none of them moves a robot. |

Because of this common interface, the benchmark, the test projects, and the training run every method through the
same loop:

```python
observation, info = env.reset(seed=123)
while True:
    action = ...  # commands (robots, 2) of the method
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

## The Environment

```python
from src.gymnasium_env import IRSimGymEnv

env = IRSimGymEnv("environments/benchmark/cenario3/NH_env3.yaml", max_episode_steps=500)
try:
    observation, info = env.reset(seed=123)
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
finally:
    env.close()
```

| Argument | Meaning |
|---|---|
| `render_mode`, `render_interval`, `show_lidar` | `"human"` opens the window; the pause (s) between frames; draw or hide the LiDARs |
| `max_episode_steps`, `arrival_threshold`, `stop_on_collision` | [End of the episode](#end-of-an-episode) |
| `command_kinematics` | `"omni"` or `"diff"`: every robot accepts commands in that kinematics, and the ones of the other receive the [onboard converter](../src/bench/README.md#mixed-kinematics) |
| `start_jitter`, `step_time`, `lidar_std`, `robot_v_max`, `robot_w_max` | Displacement of the starts, and values that replace the ones of the YAML |
| `observation_adapter`, `reward_function` | [Specialized observation](#a-specialized-observation) and [reward](#reward) |

`reset(seed=...)` creates the simulator again, with the seed of the episode. The number of robots and of obstacles
is fixed when the environment is created: another YAML is another environment.

### Observation

A dictionary with the true state of the world:

- `observation["robots"]`: `(robots, 8)` with the position `(x, y)`, the heading, the goal `(x, y)`, the velocity
  `(vx, vy)` in the world frame, and the radius;
- `observation["obstacles"]`: `(obstacles, 5)` with the center `(x, y)`, the velocity `(vx, vy)`, and the radius of the
  circle around it.

It has neither the vertices of the polygons nor the LiDAR. The geometric planners do not use it: they read the
simulator (`env.sim`) through [`src/scene.py`](../src/scene.py), and the networks receive a
[specialized observation](#a-specialized-observation).

### Action

An array `(robots, 2)`, within the `vel_min` and `vel_max` of each robot in the YAML:

- omnidirectional robot: `(forward, lateral)` velocity in the body frame of the robot;
- differential robot: `(v, w)`, linear and angular velocity.

An action outside the limits, with another shape, or that is not finite is an error, so the loops clip the commands
before `step()`. A planner that computes velocities in the world frame needs a conversion, which `IRSimAdapter` does.

### Reward

Only the training uses it. The default one is the mean progress toward the goals, plus 10 when every robot arrives, or
minus 10 with a collision. `reward_function` replaces it:

```python
def my_reward(previous_observation, action, observation, terminated, truncated, info):
    previous, robots = previous_observation["robots"], observation["robots"]
    return float((robots[:, 0] - previous[:, 0]).mean())  # progress along x


env = IRSimGymEnv("environments/benchmark/cenario3/NH_env3.yaml", reward_function=my_reward)
```

### End of an Episode

- `terminated`: every robot is within `arrival_threshold` of its goal (`info["is_success"]`), or IR-Sim is done (every
  robot arrived or stopped after a collision). With `stop_on_collision=True`, also the first collision; without it, the
  robots that collided stay still and the others go on.
- `truncated`: `max_episode_steps` was reached.
- A robot with a sequence of goals ([waypoints](waypoints.md)) counts only at the last one.

`info` has `is_success`, `collision`, `robot_collisions` (one per robot), `goal_distances`, and `step`.

## Running a Planner

`IRSimAdapter` connects a planner to the simulator, and `run_gymnasium_policy` has the loop of one episode (reset,
clipping, steps, and closing):

```python
from src.adapter import IRSimAdapter
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy
from src.orca import PyORCA

env = IRSimGymEnv("environments/benchmark/cenario3/H_env3.yaml", render_mode="human")
adapter = IRSimAdapter(PyORCA(dt=0.1, v_max=1.5))
adapter.reset(seed=123)
result = run_gymnasium_policy(env, adapter.act, max_steps=500, seed=123)
print(result.steps, result.info["is_success"])
```

The robots of the YAML must have the kinematics of the planner. To run a registered method with the values of the
benchmark, use a [test project](../projects/README.md); to compare methods, use the
[benchmark](../projects/BENCHMARK/README.md), which has the seeds, the noise, and the metrics.

## A Specialized Observation

A network needs the observation it was trained with. Instead of another environment, `IRSimGymEnv` accepts an
**observation adapter**: an object that converts the state of the simulator and keeps what depends on time, such as the
last scans.

```python
class MyObservationAdapter:
    observation_space = None  # set by reset, which knows the size of the team

    def reset(self, sim):
        """Start of an episode: clears the history and sets observation_space."""

    def observe(self, sim, observation):
        """Observation of the network, from the simulator and from the generic observation."""


env = IRSimGymEnv(path, observation_adapter=MyObservationAdapter())
```

The action goes the other way: the policy returns native commands or, when its network has other units, implements
`native_actions(sim, action)`. The adapters of the repository are:

| Adapter | What it builds |
|---|---|
| [`HPSTNObservationAdapter`](../src/nn/hpstn/hpstn_observation.py) | Obstacles from the LiDAR and states of the neighbors, in three frames |
| [`HybridRLObservationAdapter`](../src/nn/hybridrl/hybrid_rl_observation.py) | The last three LiDAR scans, the goal, and the velocity |

An adapter with a `perception` attribute receives the noise of the benchmark there, and must take from it the positions
of the others and its own ([learned methods](../conf/methods/README.md#learned-methods)). The training of HPSTN
([`train.py`](../src/nn/hpstn/train.py)) is an example of an environment with an adapter and a reward of its own. The
benchmark and the test projects do not give the adapter to the environment: the controller of the method calls it
(`PolicyController` of [`controllers.py`](../src/bench/controllers.py)), because the conversion is part of its decision
time.
