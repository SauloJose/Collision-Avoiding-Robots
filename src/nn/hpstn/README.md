# HPSTN with IR-Sim and Gymnasium

Paper: [Zhou et al., “Hierarchical Perception Spatio-Temporal Network for Distributed Multi-Robot Collision Avoidance,” IEEE Transactions on Automation
Science and Engineering, 2026](https://doi.org/10.1109/TASE.2026.3702740). Code and checkpoints:
[official HPSTN repository](https://github.com/ZCBao/hpstn/).

IR-Sim owns the simulation: world loading, robot motion, collisions, goals,
rendering, and native LiDAR ray casting. HPSTN uses the shared `IRSimGymEnv`
Gymnasium interface; its `HPSTNObservationAdapter` supplies the temporal
features expected by the supplied checkpoints.

Run from the repository root:

```powershell
pip install -r requirements.txt
python projects\HPSTN_proj\entry.py --checkpoint R_HPSTN --world world_ro --no-render
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --world world_ro --no-render
python projects\HPSTN_proj\entry.py --checkpoint C_HPSTN --world world_ro --no-render
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --world world_ro --lidar-display
```

`projects/HPSTN_proj/` is a test project of [HeDCA-Bench](../../../README.md):
it runs HPSTN by itself, to check the code and watch the policy on a scenario,
and trains it with `entryGym.py`. The results of the benchmark come from
[`projects/BENCHMARK`](../../../projects/BENCHMARK/README.md) (`--method hpstn`).

`entry.py` is for running a trained checkpoint in IR-Sim; it shows the
simulation by default, and `--no-render` runs headless. Its `--checkpoint`
option accepts a built-in checkpoint name (`R_HPSTN`, `O_HPSTN`, or
`C_HPSTN`) or a checkpoint directory produced by training.

For reuse in another project, `HPSTNPolicy` loads a checkpoint and exposes
`act(observation)`. Pass it observations from `IRSimGymEnv` configured with
`HPSTNObservationAdapter`; the adapter maintains temporal feature history.
Convert normalized policy output to native IR-Sim commands with
`policy.native_actions(env.sim, policy.act(observation))` before `env.step()`.
The reusable policy and specialized observation adapter live in `src/nn/hpstn/`;
`projects/HPSTN_proj/entry.py` runs inference and `entryGym.py` starts training.
See the [project architecture guide](../../../projects/README.md#add-a-reusable-planner-or-policy)
for the recommended pattern for new reusable methods.

### Supplied checkpoints: R, O, and C

The repository provides three built-in checkpoints: `R_HPSTN`, `O_HPSTN`, and
`C_HPSTN`. They use the same inference and evaluation commands; select the
weights by changing `--checkpoint`. The default is `O_HPSTN`. Each checkpoint
is loaded from `src\nn\hpstn\models\<checkpoint>\`, using `best_model.pt` when it
exists and otherwise `latest_model.pt`, together with its `config.yaml`.

Run one episode with the selected policy:

```powershell
python projects\HPSTN_proj\entry.py --checkpoint R_HPSTN --world world_ro
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --world world_ro
python projects\HPSTN_proj\entry.py --checkpoint C_HPSTN --world world_ro
```

Compare the checkpoints over a reproducible set of 100 episodes with the
[benchmark runner](../../bench/README.md), which accepts any YAML path. Each
episode uses the next seed:

```powershell
python -m src.bench.benchmark --method hpstn --checkpoint R_HPSTN --scenarios environments\benchmark\worlds\world_ro.yaml --episodes 100 --seed 7 --output output_dir\BENCHMARK\hpstn\world_ro_R.json
python -m src.bench.benchmark --method hpstn --checkpoint O_HPSTN --scenarios environments\benchmark\worlds\world_ro.yaml --episodes 100 --seed 7 --output output_dir\BENCHMARK\hpstn\world_ro_O.json
python -m src.bench.benchmark --method hpstn --checkpoint C_HPSTN --scenarios environments\benchmark\worlds\world_ro.yaml --episodes 100 --seed 7 --output output_dir\BENCHMARK\hpstn\world_ro_C.json
```

For reproducible comparisons, use the same world, episode count, and seed for
each checkpoint.

LiDAR beams are hidden in the `entry.py` plot by default. Add
`--lidar-display` to show them; this changes visualization only and does not
disable LiDAR readings used by the HPSTN policy.

### Choosing a scenario for `entry.py`

Pass a known world shortcut to `--world` (or `--environment`). To select
any YAML file, use `--path` instead. Relative YAML paths are resolved from the
repository root; absolute paths also work.

```powershell
# A world from the shared worlds catalog
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --world world_ro

# Any compatible scenario in the shared environments catalog
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --path environments\teste\homo\circular\non_holonomic\objects\none\homo_env_2.yaml

# A circular differential-drive benchmark scenario
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --benchmark NH_env5

# An absolute path is accepted too
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --path "C:\path\to\my_world.yaml"

# The training entrypoint uses the same selection options
python projects\HPSTN_proj\entryGym.py --config-checkpoint O_HPSTN --benchmark NH_env5
```

The recognized `--world` shortcuts are `world`, `world_c`, `world_co`,
`world_do`, `world_r`, and `world_ro`; they resolve to the matching YAML
files in `environments\benchmark\worlds\`. The `--benchmark` shortcuts resolve to
`environments\benchmark\cenarioN\`; the ones with differential-drive robots, as
HPSTN requires, are `NH_env2`–`NH_env5` and `NO_NH_env2`. Use `--path` for the
other scenarios. The default is `world_ro`.
`--world`, `--benchmark`, and `--path` are mutually exclusive. To choose a
different trained policy, replace `O_HPSTN` with `R_HPSTN`, `C_HPSTN`, or a
training-run directory containing `config.yaml` and `latest_model.pt` (or
`best_model.pt`).

The checkpoint's network expects the HPSTN observation layout. The adapter therefore supports
robots that accept differential-drive commands and requires the configured LiDAR/feature
geometry and observation limits to match the checkpoint. Circular robots are observed as
circles and rectangular ones as polygons, as in the authors' environment; the supplied
checkpoints were trained with circular robots only. A YAML file may load successfully yet
still be incompatible with the trained network; use a compatible world and matching
checkpoint config.

In the mixed-kinematics scenarios of the benchmark, the omnidirectional robots
receive an [onboard converter](../../bench/README.md#mixed-kinematics-scenario-1)
and accept differential-drive commands, so HPSTN runs on them without changes.
Use `--max-steps`, `--seed`, `--arrival-threshold`, and `--render-interval` to
adjust the inference run. Rendering is enabled by default; pass `--no-render`
for a headless run.

### Create a reusable world and reproduce a training run

Shared worlds are stored in `environments\benchmark\worlds\`. Use
`utils\gerador_yaml.py` to create a scenario. The generator supports circular,
random, dense, and narrow-passage layouts, plus static, dynamic, or mixed
obstacles. Explicitly choose differential-drive (`diff`) robots: the generator
defaults to holonomic (`omni`) robots, which are not compatible with HPSTN.

For example, generate a differential-drive team with static obstacles, a fixed
seed, and save the YAML directly in the shared catalog:

```powershell
python utils\gerador_yaml.py `
  --layout random `
  --num-robots 10 `
  --robot-type diff `
  --robot-radius 0.2 `
  --num-obstacles 8 `
  --obstacle-mode static `
  --obstacle-shape circle `
  --seed 7 `
  --output environments\benchmark\worlds\hpstn_random_static_10.yaml
```

To reproduce a world, keep its generator arguments and seed. The generator
also accepts `--robot-types` and `--robot-radii` for heterogeneous teams,
`--world-size` to set dimensions, and `--output` to select any YAML path. Use
the generated world directly with `--path`; it does not need a permanent
`--world` shortcut.

Train from scratch using the `O_HPSTN` architecture, a fixed seed, and a
named output directory:

```powershell
python projects\HPSTN_proj\entryGym.py `
  --config-checkpoint O_HPSTN `
  --path environments\benchmark\worlds\hpstn_random_static_10.yaml `
  --total-steps 1200000 `
  --seed 7 `
  --output-dir src\nn\hpstn\models\runs\hpstn_random_static_seed7
```

`--config-checkpoint` selects the architecture/configuration used to build the
policy; it defaults to `O_HPSTN`. To continue training from the weights of a
supplied checkpoint, also set `--init-checkpoint`:

```powershell
python projects\HPSTN_proj\entryGym.py `
  --config-checkpoint O_HPSTN `
  --init-checkpoint O_HPSTN `
  --path environments\benchmark\worlds\hpstn_random_static_10.yaml `
  --total-steps 1200000 `
  --seed 7 `
  --output-dir src\nn\hpstn\models\runs\hpstn_finetune_seed7
```

To use another supplied model's architecture, replace `O_HPSTN` with
`R_HPSTN` or `C_HPSTN` in `--config-checkpoint`. Training saves `config.yaml`
and `latest_model.pt` to the output directory. Use that directory to run or
evaluate the resulting policy:

```powershell
python projects\HPSTN_proj\entry.py `
  --checkpoint src\nn\hpstn\models\runs\hpstn_random_static_seed7 `
  --path environments\benchmark\worlds\hpstn_random_static_10.yaml `
  --no-render

python -m src.bench.benchmark --method hpstn `
  --checkpoint src\nn\hpstn\models\runs\hpstn_random_static_seed7 `
  --scenarios environments\benchmark\worlds\hpstn_random_static_10.yaml `
  --episodes 100 `
  --seed 7 `
  --output output_dir\BENCHMARK\hpstn\random_static_seed7.json
```

`--path` selects a YAML for that run; it does not create a permanent shortcut.
To reuse a scenario across projects, save it under `environments\benchmark\worlds\` and
version it with the experiment. The existing `world`, `world_c`, `world_r`,
`world_co`, `world_ro`, and `world_do` scenarios are available through their
matching `--world` shortcuts.

For an HPSTN-compatible custom YAML, declare circular robots with
differential-drive kinematics (`kinematics: {name: diff}`), positive linear
and angular velocity limits, and valid initial and goal states. The adapter
creates a native LiDAR if the YAML does not declare one; for an explicit and
reproducible configuration, set `lidar2d` to 180 beams, 5 m range, and a
180-degree field of view, as in `environments\benchmark\worlds\`. HPSTN observations
cap obstacle and neighbor features at the `max_obstacles` and `max_neighbors`
values in the selected checkpoint config, so additional objects are not all
included.

`entryGym.py` is the HPSTN training entrypoint. It trains the existing HPSTN
actor-critic architecture with PPO through `IRSimGymEnv`; the checkpoint-
specific observation adapter preserves the exact learned observation shape.
Training runs headless by default, on the CPU.

The default training run uses 1,200,000 environment steps and writes a unique
run directory under `src/nn/hpstn/models/runs/`, with `config.yaml` and
`latest_model.pt`. Short runs are useful for smoke tests:

```powershell
python projects\HPSTN_proj\entryGym.py --total-steps 1200 --rollout-steps 120 --update-epochs 4 --minibatch-size 64
```

Continue training from a built-in checkpoint with `--init-checkpoint O_HPSTN`,
or set `--output-dir` to choose where to save the new run. To visualize that
trained run, pass its directory to `entry.py`, for example:

```powershell
python projects\HPSTN_proj\entry.py --checkpoint src\nn\hpstn\models\runs\run_YYYYMMDD_HHMMSS --world world_ro
```

`entryGym.py` accepts either a world shortcut or a path to a YAML file
in the central `environments/` catalog. Relative paths are resolved from the
repository root; absolute paths are also accepted. The default network
configuration is copied from `O_HPSTN`; use `--config-checkpoint` to select
another supplied HPSTN configuration.

For inference and training, `--world` selects a paper world,
`--benchmark` selects a benchmark alias, and `--path` selects any IR-Sim YAML.
Relative paths are resolved from the repository root and absolute paths are
also accepted. For example, use
`--path environments\teste\homo\circular\non_holonomic\objects\none\homo_env_2.yaml`
to select a compatible catalog environment. For inference, use `--max-steps`,
`--seed`, and `--arrival-threshold`. Training also accepts these world names
or `--path`, plus `--total-steps`, `--rollout-steps`, `--update-epochs`, and
`--minibatch-size`.

## Gymnasium contract

```python
from src.gymnasium_env import IRSimGymEnv
from src.nn.hpstn.hpstn_observation import HPSTNObservationAdapter
from src.nn.hpstn.hpstn_reward import hpstn_reward_function
from src.nn.hpstn.hpstn_runner import HPSTNPolicy

policy = HPSTNPolicy("O_HPSTN", device="cpu")  # or "cuda", "cuda:N"
env = IRSimGymEnv(
    "environments/benchmark/worlds/world_ro.yaml",
    reward_function=hpstn_reward_function,
    observation_adapter=HPSTNObservationAdapter(
        observation_radius=float(policy.config["observation_radius"]),
        max_obstacles=int(policy.config["max_obstacles"]),
        max_neighbors=int(policy.config["max_neighbors"]),
    ),
)
observation, info = env.reset(seed=0)
normalized = policy.act(observation)                 # (robots, 2), in [-1, 1]
action = policy.native_actions(env.sim, normalized)  # (robots, 2), [v, omega]
observation, reward, terminated, truncated, info = env.step(action)
env.close()
```

The environment treats the robot team as one Gymnasium policy with shared
team reward:

- `observation["ego"]`: `(robots, 3, 6)` HPSTN ego state
- `observation["obstacles"]`: `(robots, 3, max_obstacles, 7)` lidar-obstacle features
- `observation["neighbors"]`: `(robots, 3, max_neighbors, 7)` RVO neighbor features
- policy output: normalized Cartesian velocities, shape `(robots, 2)`, in `[-1, 1]`
- `IRSimGymEnv.action_space`: native IR-Sim velocity commands; normalized HPSTN
  actions must be converted with `to_native_actions` before calling `step()`

The project reward callback is in `hpstn_reward.py`. Its default follows the
paper: each robot gets a collision/proximity term (`-20` for a robot collision,
or a smooth penalty when clearance is below `0.5`) plus a goal term (`+20` within
`0.1` of the goal, otherwise progress weighted by the change in heading error).
A robot that had already arrived or collided gets `0`. The team reward is the mean
of the per-robot rewards. Clearance is the LiDAR/RVO distance published by the
observation adapter, with a center/radius estimate as a fallback. Edit
`hpstn_reward_function` there or provide another function with the same
signature when constructing `IRSimGymEnv`; it receives generic previous/current
IR-Sim observations, native velocity commands, termination flags, and `info`.

The observation adapter builds policy-specific features while
`IRSimGymEnv` owns the shared simulator reset/step lifecycle. The project
`entryGym.py` runs PPO training through this same interface. The three-frame axis preserves
the temporal input expected by the trained network. Feature arrays are
zero-padded to fixed Gymnasium observation-space
shapes. The adapter uses IR-Sim's native 2D LiDAR with the checkpoint's
180-beam, 180-degree, 5 m scan geometry, clips the noisy ranges to the limits of the sensor
as the original one does, and then applies the HPSTN LO/RVO feature calculations. Normalized actions are mapped to goal-aligned Cartesian velocities and
converted to the native differential-drive `(linear, angular)` commands.

The adapter can also be passed to compatible RL algorithms. The whole robot
team is controlled by one shared policy, which emits an action for each robot.
Algorithms that accept dictionary observations can consume the returned
observation directly; others can apply their normal Gymnasium flattening
wrappers. All simulator lifecycle and native action validation stay in
`IRSimGymEnv`.

Inference runs on the CPU by default and does not require CUDA or TorchScale.
`HPSTNPolicy(..., device="cuda")`, or `--device` in `entry.py` and in the benchmark,
selects a GPU; asking for one that is not available raises an error instead of
silently falling back to the CPU.

The old HPSTN-specific simulator (`env_base`, custom robots/obstacles/rendering,
and `components`) has been removed. IR-Sim now owns simulation and rendering.
The `src/nn/hpstn/utils/` modules calculate the legacy LO/RVO feature geometry
required to preserve the trained networks' observation contract. Reusable
scenarios are stored in the shared `environments/benchmark/worlds/` catalog.
