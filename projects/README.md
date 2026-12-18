# Test Projects of HeDCA-Bench

The folders of `projects/` are for testing the code of
[HeDCA-Bench](../README.md). Each one runs a single method in IR-Sim, with a
window by default, so its implementation can be checked and its behavior
watched on a scenario, with the same planner and parameters as the benchmark.
They do not produce the results of HeDCA-Bench: those come from
[`BENCHMARK/`](BENCHMARK/README.md), its command line, which runs the
registered methods with fixed seeds and records the metrics. `basic_proj/`
previews worlds without any controller. The list of projects and their guides
is in the [root README](../README.md#test-projects).

This guide describes the recommended pattern for adding an algorithm or a new
test project under `projects/`, using the shared YAML scenarios and IR-Sim. The
core rule is to avoid reimplementing the simulator: IR-Sim loads the world and
updates the robots, while Gymnasium provides a standard episode interface for
training and benchmarking.

## Responsibilities

| Component | Responsibility |
|---|---|
| `environments/benchmark/cenarioN/` | Benchmark scenarios 0 to 6 and their variants (see [`environments/README.md`](../environments/README.md)); `worlds/` holds reusable paper worlds. |
| `environments/teste/` | Test YAMLs grouped by `homo` and `heter` robot teams. |
| `src/gymnasium_env.py` (`IRSimGymEnv`) | Generic adapter translating an IR-Sim YAML world into the Gymnasium `reset()`/`step()` interface. |
| `src/gymnasium_runner.py` (`run_gymnasium_policy`) | Shared episode loop that routes controller actions through `IRSimGymEnv`. |
| `src/<planner>.py` or `src/nn/<policy>/` | Reusable algorithm implementation, organized around a planner/policy class. |
| `src/scene.py`, `src/adapter.py` (`IRSimAdapter`) | Read the IR-Sim world and connect it to the geometric planners (with optional per-observer `PerceptionNoise`); distinct from the Gymnasium adapter. |
| `src/planner_entry.py` (`planner_main`) | Command line shared by the `entry.py` of the geometric planners. |
| `src/onboard_converter.py` | Lets one method drive a team that mixes omnidirectional and differential robots (`IRSimGymEnv(command_kinematics=...)`). |
| `src/nn/rlrvo/`, `src/nn/hpstn/`, `src/nn/hybridrl/` | Reusable RL policy classes, specialized observation adapters, model support, runners, and tests. |
| `projects/<project>/` | Test project: a thin entrypoint that runs one method, and a README; reusable planner/policy logic belongs in `src/`. |
| `src/bench/` | HeDCA-Bench: reusable benchmark runner (`benchmark.py`), registry of methods (`methods.py`, over the YAMLs of `conf/methods/`), controllers (`controllers.py`), metrics (`metrics.py`), perception noise model (`perception.py`), and tests; `projects/BENCHMARK/entry.py` is its CLI. |
| `entryGym.py` | Orchestrate RL training: create the environment, policy, and trainer; run training; save checkpoints. |
| `entry.py` | Load a trained solution or classical planner and run/visualize it in IR-Sim; it does not train. |

Classical algorithms such as VO, RVO, ORCA, S-ORCA, NH-ORCA, AVOCADO,
DD-AVOCADO, DWA, and Heter-CA use `entry.py` to run their planners. Learned methods (`HPSTN`, `RL-RVO`, and
`Hybrid-RL`) also keep their reusable implementations under `src/nn/`; HPSTN and
RL-RVO have thin test entrypoints under `projects/`, and Hybrid-RL runs only in
the benchmark (`--method hybridrl`).

The project folders include test projects for the classical planners (VO, RVO,
ORCA, S-ORCA, NH-ORCA, AVOCADO, DD-AVOCADO, DWA, and Heter-CA) and for the
learned methods HPSTN and RL-RVO, a preview of the environments, and the command
line of HeDCA-Bench. The benchmark runner, error models, and method limitations
are documented in `src/bench/README.md`. The root README indexes the test
projects and links to the available guides.

## Add a Reusable Planner or Policy

Put reusable method logic in `src/`, not in a project entrypoint. Use a class
to group the method's configuration, model/checkpoint loading when applicable,
and inference. A planner/policy should offer a small, documented interface
such as `reset()` and `act(observation)`, with `act()` returning an action
accepted by the environment. Keep scenario selection and experiment-specific
settings in `projects/<project>/entry.py`.

For new Gymnasium-based projects, use `IRSimGymEnv` from
`src/gymnasium_env.py`. Its name is **`IRSimGymEnv`**, not
“IRSimGymAdapter”. `IRSimAdapter` in `src/adapter.py` is a different helper, for the
geometric planners. Supply an observation adapter to
`IRSimGymEnv` when a method requires custom observations or temporal history;
convert policy actions before passing them to its shared native action space.
Examples of specialized observers include `src/nn/hpstn/hpstn_observation.py`
(`HPSTNObservationAdapter`) and `src/nn/hybridrl/hybrid_rl_observation.py`
(`HybridRLObservationAdapter`).

Recommended layout:

```text
src/nn/my_method/
    __init__.py
    policy.py           # MyPolicy class and inference
    trainer.py          # only for a trainable RL method
    observation.py      # only for method-specific observations
projects/MyMethod_proj/
    README.md
    entry.py            # run/visualize the policy
    entryGym.py         # only when training is implemented

```

Keep the entrypoint responsible for wiring the reusable pieces together:

```python
from pathlib import Path

from src.gymnasium_env import IRSimGymEnv
from src.nn.my_method.policy import MyPolicy

env = IRSimGymEnv(
    Path("environments/benchmark/worlds/world_ro.yaml"),
    render_mode="human",
)
try:
    observation, info = env.reset(seed=7)
    policy = MyPolicy(...)
    policy.reset()
    for _ in range(1000):
        observation, reward, terminated, truncated, info = env.step(
            policy.act(observation)
        )
        if terminated or truncated:
            break
finally:
    env.close()

```

This illustrates the ownership boundary, not a complete CLI. Real entrypoints
should parse their options, resolve YAML paths from the repository root, and
put environment creation inside a `try/finally` lifecycle. Classical methods
may use `IRSimAdapter` or the IR-Sim API directly if their contracts require
it, but the planner class should remain reusable from outside its project
folder. Learned policies should also provide explicit checkpoint loading;
keep training in `entryGym.py` and inference in `entry.py`.

## 1. Reuse the Generic Adapter

Install the project dependencies, including Gymnasium:

```powershell
pip install -r requirements.txt

```

Create an `IRSimGymEnv` by passing the path to the YAML world to simulate:

```python
from pathlib import Path

import numpy as np

from src.gymnasium_env import IRSimGymEnv

world_path = Path(
    r"environments\teste\homo\circular\holonomic\objects\none\homo_env_2.yaml"
)
env = IRSimGymEnv(
    world_path,
    render_mode=None,  # Use "human" to open the IR-Sim window.
    max_episode_steps=1500,
    arrival_threshold=0.2,
    seed=7,
)

try:
    observation, info = env.reset()
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    observation, reward, terminated, truncated, info = env.step(action)
finally:
    env.close()

```

Pass the seed either to the constructor or to the first `reset()`, not both:
with this adapter, calling `reset(seed=...)` after constructing the environment
reinitializes the IR-Sim simulation to apply the seed.

The generic adapter's current contract is:

* `reset(*, seed: int | None = None, options: dict | None = None)` returns
`(observation, info)`.
* `step(action)` accepts a NumPy array with shape `(N, 2)` and returns
`(observation, reward, terminated, truncated, info)`.
* `render()` updates the visualization when `render_mode="human"`; `close()`
shuts down IR-Sim. Always call `close()`, preferably in a `finally` block.
* The observation is a dictionary: `robots` has shape `(N, 8)` with position,
heading, goal, velocity, and radius; `obstacles` has shape `(M, 5)` with
center, velocity, and radius.
* The two action columns are `(forward, lateral)` in the body frame for holonomic
robots or `(v, omega)` for differential-drive robots. The limits come from the
YAML and must be respected.
* The default generic reward encourages progress toward goals, rewards
arrival, and penalizes collisions. Pass a `reward_function` callback to
`IRSimGymEnv` to define an algorithm-specific reward; it receives previous
and current observations, the action, termination flags, and `info`.
`terminated` indicates success or the end of the simulation (and also a collision,
if the environment was created with `stop_on_collision=True`); `truncated`
indicates that the step limit was reached. `info` includes
`is_success`, `collision`, `robot_collisions`, `goal_distances`, and `step`.

This observation is intentionally generic; it is not a universally ideal
format for every network. If a policy needs different features, normalization,
temporal history, processed LiDAR, or normalized actions, create a specialized
observation adapter or project-specific environment wrapper around
`IRSimGymEnv`. A different reward alone only requires passing a custom
`reward_function`; no extra wrapper is needed. Keep physics, state updates, and
collision handling in IR-Sim; the specialized layer should only adapt
observations and actions.

## 2. Recommended Contract for a Specialized Environment

A project-specific environment class should inherit from `gymnasium.Env`,
compose `IRSimGymEnv`, and implement Gymnasium's public method signatures.
Keep `observation_space` and `action_space` consistent with the values actually
returned and accepted.

```python
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from src.gymnasium_env import IRSimGymEnv


class MyProjectEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        environment_path: str | Path,
        *,
        render_mode: str | None = None,
        render_interval: float = 0.05,
        max_episode_steps: int = 1500,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.base_env = IRSimGymEnv(
            environment_path,
            render_mode=render_mode,
            render_interval=render_interval,
            max_episode_steps=max_episode_steps,
            seed=seed,
        )
        self.render_mode = render_mode

        # Define these spaces to match your model's observations and actions.
        # Example for a fixed-size observation vector:
        # self.observation_space = gym.spaces.Box(...)
        # self.action_space = gym.spaces.Box(...)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        raw_observation, info = self.base_env.reset(seed=seed, options=options)
        observation = self._adapt_observation(raw_observation)
        return observation, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        native_action = self._adapt_action(action)
        raw_observation, reward, terminated, truncated, info = (
            self.base_env.step(native_action)
        )
        observation = self._adapt_observation(raw_observation)
        return observation, reward, terminated, truncated, info

    def render(self) -> None:
        self.base_env.render()

    def close(self) -> None:
        self.base_env.close()

    def _adapt_observation(self, observation: dict[str, np.ndarray]) -> Any:
        # Convert the generic contract to the policy's observation contract.
        raise NotImplementedError

    def _adapt_action(self, action: np.ndarray) -> np.ndarray:
        # Validate and convert the policy action to IR-Sim's (N, 2) units.
        raise NotImplementedError

```

This snippet is a skeleton: replace the `NotImplementedError` placeholders
and declare the spaces in `__init__`; do not copy the placeholders as a
working implementation. To use the generic observation without conversion,
use `IRSimGymEnv` directly rather than creating an empty wrapper class.

The HPSTN and Hybrid-RL projects serve as references for specialized observation
adapters that plug directly into `IRSimGymEnv` without duplicating the
simulation lifecycle:

* `src/nn/hpstn/hpstn_observation.py` (`HPSTNObservationAdapter`) converts
simulated 2D LiDAR scans into obstacle features and neighboring robot states
(optionally perturbed via `PerceptionNoise`) into temporal features.
* `src/nn/hybridrl/hybrid_rl_observation.py` (`HybridRLObservationAdapter`) builds
temporal stacks of 2D LiDAR scans cast over the true geometry, with the noise of the
sensor declared in the YAML.

## 3. Organize an RL Project

A recommended structure is:

```text
src/nn/my_rl_method/
    __init__.py
    policy.py           # reusable policy class and inference
    trainer.py          # RL training algorithm
    environment.py      # only if specialized observations/actions are needed
projects/MyRL_proj/
    README.md
    entry.py            # inference/visualization in IR-Sim
    entryGym.py         # RL training

```

Not every project needs all of these files or classes; choose the modules the
architecture requires. Keep reusable policy, trainer, and specialized
environment code under `src/`; keep only project wiring and experiment
configuration under `projects/`. Separate training, inference, and simulation
clearly.

### Policy

Define a class that builds the network, produces actions from observations,
and can save/load its weights. A minimal inference interface is:

```python
class MyPolicy:
    def act(self, observation, *, deterministic: bool = True):
        """Return an action valid for env.action_space."""

    def save(self, path) -> None:
        """Save weights and metadata needed to reconstruct the network."""

    @classmethod
    def load(cls, path, *, device):
        """Reconstruct the policy and load its checkpoint."""

```

The return value of `act()` must fit `env.action_space`. Before implementing
the policy, decide whether it consumes the generic observation or the
observation from a specialized wrapper. Save the architecture configuration
and, when relevant, observation/action contracts and normalization metadata
alongside the weights.

### Trainer

The trainer receives a Gymnasium environment, collects episodes using
`reset()`/`step()`, updates the policy, and saves checkpoints. A recommended
signature is:

```python
class MyTrainer:
    def __init__(self, env, policy, *, device, **algorithm_options) -> None:
        ...

    def train(
        self,
        *,
        total_steps: int,
        seed: int,
        output_dir: str | Path,
        initial_checkpoint: str | Path | None = None,
    ) -> Path:
        """Train, save a checkpoint, and return its path."""

```

The trainer may accept algorithm-specific arguments such as `rollout_steps`,
`gamma`, or minibatch size. Treat `terminated` and `truncated` as episode ends
for resetting the environment, but preserve their distinction when computing
bootstrapping/returns if required by the algorithm. Manage environment closure
in the entrypoint with `try/finally` so a successful run or an error does not
leave a window or simulation open.

### `entryGym.py`: Training

The training entrypoint should:

1. Expose CLI arguments for the world path, seed, training steps, algorithm
configuration, and output directory.
2. Resolve the YAML path and validate inputs before creating the environment.
3. Create the environment (generic or specialized adapter), policy, and
trainer.
4. Run `trainer.train(...)` and save the configuration/checkpoint.
5. Close the environment in a `finally` block.

Example of the intended usage once the project has been implemented:

```powershell
python projects\MyRL_proj\entryGym.py --world environments\teste\homo\circular\holonomic\objects\none\homo_env_2.yaml --total-steps 500000 --seed 7

```

Using `--world` for an arbitrary YAML path is a recommended convention;
shortcuts such as `world_ro` may be provided as conveniences. Resolve relative
paths from the repository root, not the terminal's current directory, so the
command works consistently.

### `entry.py`: Run a Trained Policy

The inference entrypoint loads the checkpoint, creates the selected IR-Sim
environment, and calls `policy.act(observation)` at each step:

```python
observation, info = env.reset(seed=args.seed)
for _ in range(args.max_steps):
    action = policy.act(observation, deterministic=True)
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

```

Provide arguments for the checkpoint, YAML file, seed, maximum steps, and
rendering. `entry.py` must not start the trainer or update weights. Close the
environment in a `finally` block.

## 4. Create and Use Scenarios

Reusable worlds belong in `environments/`, not in algorithm code. Store
benchmark worlds in `environments/benchmark/cenario0/` through `cenario6/`
(or `environments/benchmark/worlds/` for standalone paper layouts) and test
YAMLs under `environments/teste/<homo|heter>/<layout>/`, followed by kinematics
and object type. First inspect a similar scenario to preserve the schema
accepted by the installed IR-Sim version.

When creating a YAML file:

1. Define the world dimensions, origin, and `step_time`.
2. Configure robot count, dimensions, kinematics, velocity limits, initial
distribution, and goals.
3. Configure static/dynamic obstacles and any required sensors (such as
`lidar2d` with sensor noise parameters for `_low`, `_medium`, and `_high`
benchmark variants).
4. Ensure start positions, goals, and obstacles make sense and do not create
a trivial or impossible episode.
5. Preview the layout without a controller:
```powershell
python projects\basic_proj\entry.py --list

```


To add the YAML to this entrypoint's preview list, register it in the
`SCENARIOS` dictionary in `projects\basic_proj\entry.py`, or create a
preview runner that passes the path directly to `irsim.make(...)`.
6. Pass the YAML path to your `entryGym.py` using `--world`; there is no need
to copy the world into the project.

Use IR-Sim's random distributions in the YAML to vary initial robot or
obstacle positions between episodes. Pass a seed to `reset(seed=...)` for
reproducibility; if the seed was already passed to the adapter constructor,
start the first episode with `reset()` without passing it again. Structural
changes (for example, a different number of entities) should be handled as a
different YAML/environment instance, not as an unexpected change mid-episode.

### Varying Scenario Counts and Structures

The generic `IRSimGymEnv` determines the robot count `N` and obstacle count
`M` when it is constructed. Its spaces and shapes `(N, 8)`, `(M, 5)`, and
`(N, 2)` therefore remain fixed for that instance. To change the YAML or
entity counts, create a new environment (usually close the old one first);
do not silently change the number of entities during an episode or between
`reset()` calls on the same instance.

A single policy can accept multiple scenarios with different entity counts
only if its observation/action contract keeps dimensions compatible. Common
options include:

* use `spaces.Sequence`/padding masks and a network that supports variable-size
sets, or define maximum counts and pad to fixed shapes;
* train a separate policy/checkpoint for each count configuration;
* restrict training to worlds with the same dimensions.

If using padding, include masks to distinguish real entities from padding
values, and apply the same rules during data collection, training, and
inference. In addition to entity counts, verify that kinematics, action
limits, feature scales, sensors, and observation semantics are compatible
with the checkpoint. In particular, specialized adapters such as
`HPSTNObservationAdapter` and `HybridRLObservationAdapter` enforce their own
sensor and kinematics requirements and do not automatically support every YAML
that the generic adapter can load.

## 5. Validate and Document the Environment

Before starting a long training run:

* run a short episode and check shapes, `dtype`, action limits, finite rewards,
and termination conditions;
* run `gymnasium.utils.env_checker.check_env` on the specialized wrapper;
* verify that `reset(seed=...)` is reproducible and `close()` shuts down the
window/IR-Sim;
* test checkpoint loading in `entry.py` with the same observation/action
contract used during training;
* keep `entry.py` and `entryGym.py` on the same environment/adapter
implementation to avoid duplicating state conversion.

## 6. Register a Method in HeDCA-Bench

A test project only runs a method by itself. To compare it with the others, register it in
the benchmark. A method is registered by one YAML in `conf/methods/`, which points to its file and saves its
configuration. Neither `src/bench/benchmark.py` nor `src/bench/controllers.py` changes. The complete
guide, with all the fields, is in [`conf/methods/README.md`](../conf/methods/README.md#add-a-method):

1. Implement the method in `src/`. A geometric planner is a class with `reset(seed)` and
`compute_velocity` / `compute_velocities` (holonomic) or `compute_control` (differential), as
described in [`src/README.md`](../src/README.md#planner-apis). The adapter takes care of the
obstacles, the perception noise, and the conversion of commands. A learned method is a function
`load(options)` that returns a `PolicySetup`
([guide](../conf/methods/README.md#learned-methods)); one that uses the state of other agents must
read it through `options["perception"]`. Ground-truth collision and clearance metrics in
`MetricCollector` remain unaffected by perception noise.
2. Copy `conf/methods/_template.yaml` to `conf/methods/<name>.yaml` and fill in `label`, `file`,
`class` (or `loader`), and `kinematics`. The kinematics selects the default scenarios and makes the
mixed-kinematics ones work without any extra code: there, the robots of the other kinematics receive
an [onboard converter](../src/bench/README.md#mixed-kinematics-scenario-1). Scenarios with
incompatible robots are refused.
3. Save the calibrated values, if any, in `calibrated`. The results record them.
4. Check the registration with `python -m src.bench.check_methods <name>`.
5. Add tests that compare the implementation with its authors to `src/test_methods.py`.

Add `projects/<MyRL_proj>/README.md` describing the algorithm, dependencies,
observation/action formats, scenario, training and inference commands,
checkpoint format/location, and known limitations. Update the root
`README.md` and `src/bench/README.md` to include the new method.
