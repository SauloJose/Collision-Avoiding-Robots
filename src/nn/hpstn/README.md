# HPSTN in IR-Sim

The policy of [Zhou et al., “Hierarchical Perception Spatio-Temporal Network for Distributed Multi-Robot
Collision Avoidance,” IEEE Transactions on Automation Science and Engineering,
2026](https://doi.org/10.1109/TASE.2026.3702740), with the network and the checkpoints of the
[authors' repository](https://github.com/ZCBao/hpstn/). IR-Sim takes the place of their simulator. The comparison
with the article, value by value, is in [`docs/methods.md`](../../../docs/methods.md#hpstn).

- [Run a checkpoint](#run-a-checkpoint)
- [Compatible worlds](#compatible-worlds)
- [Train](#train)
- [Observation, action, and reward](#observation-action-and-reward)
- [Files](#files)

## Run a Checkpoint

From the root of the repository, with a window:

```bash
python projects/HPSTN_proj/entry.py
python projects/HPSTN_proj/entry.py --checkpoint R_HPSTN --benchmark NH_env5 --show-lidar
python projects/HPSTN_proj/entry.py --path environments/benchmark/worlds/world_co.yaml --no-render
```

`--checkpoint` is one of the three checkpoints of the authors or the folder of a [training](#train). `R_HPSTN`,
`O_HPSTN` (the default), and `C_HPSTN` have the same network and options, and differ in the scenario of their
training (R, RO, and C in the `save_path` of their `config.yaml`). The other options are the ones of every
[test project](../../../projects/README.md#options). `--device cuda` uses a GPU; asking for one that is not
available is an error.

To compare checkpoints, use the [benchmark](../../../projects/BENCHMARK/README.md). Its seeds come from the name of
the scenario, so every checkpoint runs the same episodes:

```bash
python -m src.bench.benchmark --method hpstn --checkpoint R_HPSTN --scenarios environments/benchmark/worlds/world_ro.yaml --episodes 100 --output output_dir/BENCHMARK/hpstn/world_ro_R_HPSTN.json
python -m src.bench.benchmark --method hpstn --checkpoint O_HPSTN --scenarios environments/benchmark/worlds/world_ro.yaml --episodes 100 --output output_dir/BENCHMARK/hpstn/world_ro_O_HPSTN.json
python -m src.bench.benchmark --method hpstn --checkpoint C_HPSTN --scenarios environments/benchmark/worlds/world_ro.yaml --episodes 100 --output output_dir/BENCHMARK/hpstn/world_ro_C_HPSTN.json
```

## Compatible Worlds

The network only accepts the observation it was trained with, so the world needs:

- **Differential-drive robots** (`kinematics: {name: diff}`), with positive linear and angular limits. In the mixed
  scenarios of the benchmark, the omnidirectional robots get an
  [onboard converter](../../bench/README.md#mixed-kinematics).
- **The LiDAR of the training**: 180 beams, 180°, and 5 m. A robot without a LiDAR in the YAML gets this one,
  without noise; a LiDAR with another geometry is an error.

Circular robots are observed as circles and rectangular ones as polygons, as in the environment of the authors, but
the checkpoints were trained with circular robots only.

`utils/gerador_yaml.py` generates worlds ([its options](../../../environments/README.md#test-scenarios)). Its robots
are omnidirectional by default, so ask for `diff`:

```bash
python utils/gerador_yaml.py --layout random --num-robots 10 --robot-type diff --robot-radius 0.2 --num-obstacles 8 --obstacle-mode static --obstacle-shape circle --seed 7 --output environments/benchmark/worlds/hpstn_random_static_10.yaml
```

## Train

`projects/HPSTN_proj/entryGym.py` trains the network with PPO, on the CPU and without a window (`--render` opens it):

```bash
# From scratch, for 1,200,000 steps
python projects/HPSTN_proj/entryGym.py --path environments/benchmark/worlds/hpstn_random_static_10.yaml --seed 7 --output-dir src/nn/hpstn/models/runs/static_seed7

# From the weights of a checkpoint
python projects/HPSTN_proj/entryGym.py --init-checkpoint O_HPSTN --output-dir src/nn/hpstn/models/runs/finetune

# A short run, to check the code
python projects/HPSTN_proj/entryGym.py --total-steps 1200 --rollout-steps 120 --update-epochs 4
```

- The world is chosen with the options of the test projects; the default is `world_ro`.
- `--config-checkpoint` chooses the checkpoint whose `config.yaml` gives the network, the observation, and the
  defaults of the training (`O_HPSTN`).
- `config.yaml` is written at the beginning, and `latest_model.pt`, after each update, in `--output-dir` (by default,
  `src/nn/hpstn/models/runs/run_<date>_<time>/`).

That folder is the checkpoint of the new policy:

```bash
python projects/HPSTN_proj/entry.py --checkpoint src/nn/hpstn/models/runs/static_seed7
python -m src.bench.benchmark --method hpstn --checkpoint src/nn/hpstn/models/runs/static_seed7
```

## Observation, Action, and Reward

`HPSTNPolicy` loads a checkpoint and brings the observation adapter of its configuration:

```python
from src.gymnasium_env import IRSimGymEnv
from src.nn.hpstn.hpstn_policy import HPSTNPolicy

policy = HPSTNPolicy("O_HPSTN", device="cpu")  # or "cuda", "cuda:N"
env = IRSimGymEnv(
    "environments/benchmark/worlds/world_ro.yaml", observation_adapter=policy.observation_adapter
)
observation, _ = env.reset(seed=0)
action = policy.act(observation)  # (robots, 2), in [-1, 1]
commands = policy.native_actions(env.sim, action)  # (robots, 2), [v, w]
observation, reward, terminated, truncated, info = env.step(commands)
env.close()
```

**Observation.** Each array has the robots in the first axis and the last three steps, from the oldest to the newest,
in the second. The positions and the velocities are in the frame of the robot whose x axis points to its goal:

| Key | Shape | Contents of the last axis |
|---|---|---|
| `ego` | `(robots, 3, 6)` | velocity (2), radius, heading, desired speed, distance to the goal |
| `obstacles` | `(robots, 3, max_obstacles, 7)` | velocity obstacle of each group of LiDAR points: apex (2), left ray (2), right ray (2), distance |
| `neighbors` | `(robots, 3, max_neighbors, 7)` | the same, for the reciprocal velocity obstacle of each robot |

Only the five obstacles and the five neighbors that would be hit first are kept (`max_obstacles` and `max_neighbors`
of the checkpoint), and the missing ones are zeros. The LiDAR is simulated by IR-Sim; the velocity obstacles are the
code of the authors (`utils/`), with the geometry compiled by Numba. The numbers are the same as in Python.

**Action.** The network gives a velocity between -1 and 1 in each axis of that same frame. `native_actions` scales it
to the limits of the robots of the training and converts it into `[v, w]`: the turn that points the robot to the
velocity in one step, and the component of the velocity along its heading. Robots that arrived or collided stop.

**Reward** ([`hpstn_reward.py`](hpstn_reward.py), used only by the training). It is the mean over the team of the
reward of the authors for each robot:

- `-20` on a collision; otherwise a penalty that grows from 0 to -1 as the clearance goes from 0.5 m to 0;
- `+20` on arrival, within 0.1 m of the goal; otherwise 3 times the progress to the goal in the step, times the
  cosine of the change of the direction to the goal;
- 0 for a robot that had already arrived or collided.

To train with another reward, pass another function with the same arguments as the `reward_function` of
`IRSimGymEnv` ([reward](../../../docs/gymnasium-irsim-concepts.md#reward)).

## Files

| File | Contents |
|---|---|
| [`hpstn_policy.py`](hpstn_policy.py) | `HPSTNPolicy`: loads a checkpoint and decides |
| [`hpstn_observation.py`](hpstn_observation.py) | `HPSTNObservationAdapter`: the observation and the conversion of the actions |
| [`hpstn_reward.py`](hpstn_reward.py), [`hpstn_trainer.py`](hpstn_trainer.py), [`train.py`](train.py) | Reward, PPO, and command line of the training |
| [`method.py`](method.py) | What the benchmark loads ([`conf/methods/hpstn.yaml`](../../../conf/methods/hpstn.yaml)) |
| [`actor_critic.py`](actor_critic.py), `utils/`, `models/` | Network, geometry of the velocity obstacles, and checkpoints of the authors ([license](LICENSE)) |
