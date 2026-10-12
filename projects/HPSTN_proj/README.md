# HPSTN with IR-Sim and Gymnasium

[Original HPSTN repository](https://github.com/ZCBao/hpstn/)

IR-Sim owns the simulation: world loading, robot motion, collisions, goals,
rendering, and native LiDAR ray casting. `HPSTNGymEnv` exposes that simulation
through Gymnasium's `reset()` and `step()` API and adapts its state to the
observation/action contract used by the supplied HPSTN checkpoints.

Run from the repository root:

```powershell
pip install -r requirements.txt
pip install -r requirements-hpstn.txt
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --world world_ro
python projects\HPSTN_proj\entryGym.py --world world_ro --total-steps 1200000
python projects\HPSTN_proj\entryGym.py --world environments\circular\homo\non_holonomic\objects\none\homo_env_2.yaml --total-steps 1200000
python src\nn\hpstn\test.py --checkpoint O_HPSTN --world world_ro --episodes 100
```

`entry.py` is for running a trained checkpoint in IR-Sim; it shows the
simulation by default, and `--no-render` runs headless. Its `--checkpoint`
option accepts a built-in checkpoint name (`R_HPSTN`, `O_HPSTN`, or
`C_HPSTN`) or a checkpoint directory produced by training.

### Choosing a scenario for `entry.py`

Pass the scenario to `--world` (or `--environment`). You can use one of the
five paper-world shortcuts, or point to a YAML file in the shared
`environments/` directory. Relative YAML paths are resolved from the
repository root; absolute paths also work.

```powershell
# A world from the paper_figures catalog
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --world world_ro

# Any compatible scenario in the shared environments catalog
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --world environments\circular\homo\non_holonomic\objects\none\homo_env_2.yaml

# An absolute path is accepted too
python projects\HPSTN_proj\entry.py --checkpoint O_HPSTN --world "C:\path\to\my_world.yaml"
```

The recognized shortcuts are `world`, `world_c`, `world_co`, `world_r`, and
`world_ro`; they resolve to the matching YAML files in
`environments\paper_figures\`. The default is `world_ro`. To choose a
different trained policy, replace `O_HPSTN` with `R_HPSTN`, `C_HPSTN`, or a
training-run directory containing `config.yaml` and `latest_model.pt` (or
`best_model.pt`).

The checkpoint's network expects the HPSTN observation layout. The current
adapter therefore supports circular differential-drive robots and requires
the configured LiDAR/feature geometry and observation limits to match the
checkpoint. A YAML file may load successfully yet still be incompatible with
the trained network; use a compatible world and matching checkpoint config.
Use `--max-steps`, `--seed`, `--arrival-threshold`, and `--render-interval` to
adjust the inference run. Rendering is enabled by default; pass `--no-render`
for a headless run.

`entryGym.py` is the HPSTN training entrypoint. It trains the existing HPSTN
actor-critic architecture with PPO through Gymnasium and `HPSTNGymEnv`; the
checkpoint-specific adapter preserves the exact learned observation shape.
Training runs headless by default. `src/nn/hpstn/test.py` evaluates a trained
checkpoint over multiple episodes.

The default training run uses 1,200,000 environment steps and writes a unique
run directory under `output_dir/HPSTN/runs/`, with `config.yaml` and
`latest_model.pt`. Short runs are useful for smoke tests:

```powershell
python projects\HPSTN_proj\entryGym.py --total-steps 1200 --rollout-steps 120 --update-epochs 4 --minibatch-size 64
```

Continue training from a built-in checkpoint with `--init-checkpoint O_HPSTN`,
or set `--output-dir` to choose where to save the new run. To visualize that
trained run, pass its directory to `entry.py`, for example:

```powershell
python projects\HPSTN_proj\entry.py --checkpoint output_dir\HPSTN\runs\run_YYYYMMDD_HHMMSS --world world_ro
```

`entryGym.py` accepts either a paper-world shortcut or a path to a YAML file
in the central `environments/` catalog. Relative paths are resolved from the
repository root; absolute paths are also accepted. The default network
configuration is copied from `O_HPSTN`; use `--config-checkpoint` to select
another supplied HPSTN configuration.

For inference and training, `--world` accepts either one of the shortcuts
`world`, `world_c`, `world_co`, `world_r`, and `world_ro` (from
`environments/paper_figures/`) or a path to an IR-Sim YAML scenario. Relative
paths are resolved from the repository root; absolute paths are also accepted.
The HPSTN adapter currently requires circular differential-drive robots. For
example, use
`--world environments\circular\homo\non_holonomic\objects\none\homo_env_2.yaml`
to select a compatible catalog environment. For inference, use `--max-steps`,
`--seed`, and `--arrival-threshold`. Training also accepts these world names
and paths, plus `--total-steps`, `--rollout-steps`, `--update-epochs`, and
`--minibatch-size`.

## Gymnasium contract

```python
from projects.HPSTN_proj.hpstn_gym_env import HPSTNGymEnv

env = HPSTNGymEnv("environments/paper_figures/world_ro.yaml")
observation, info = env.reset(seed=0)
action = env.action_space.sample()
observation, reward, terminated, truncated, info = env.step(action)
env.close()
```

The environment treats the robot team as one Gymnasium policy with shared
team reward:

- `observation["ego"]`: `(robots, 3, 6)` HPSTN ego state
- `observation["obstacles"]`: `(robots, 3, max_obstacles, 7)` lidar-obstacle features
- `observation["neighbors"]`: `(robots, 3, max_neighbors, 7)` RVO neighbor features
- `action`: normalized Cartesian velocities, shape `(robots, 2)`, in `[-1, 1]`

The Gymnasium environment class adapts observations but does not train by
itself; the project `entryGym.py` runs PPO training. The three-frame axis preserves
the temporal input expected by the trained network. Feature arrays are
zero-padded to fixed Gymnasium observation-space
shapes. The adapter uses IR-Sim's native 2D LiDAR with the checkpoint's
180-beam, 180-degree, 5 m scan geometry, then applies the HPSTN LO/RVO feature
calculations. Normalized actions are mapped to goal-aligned Cartesian
velocities and converted to the native differential-drive `(linear, angular)`
commands. The environment currently requires circular differential-drive
robots.

The adapter can also be passed to compatible RL algorithms. The whole robot
team is controlled by one shared policy, which emits an action for each robot.
Algorithms that accept dictionary observations can consume the returned
observation directly; others can apply their normal Gymnasium flattening
wrappers.

```python
from projects.HPSTN_proj.hpstn_runner import HPSTNCheckpoint

policy = HPSTNCheckpoint("O_HPSTN")
observation, _ = env.reset(seed=0)
action = policy.act(observation)
```

`requirements-hpstn.txt` selects the official PyTorch CPU wheel index. The
checkpoint adapter always loads weights with `map_location="cpu"` and does not
require CUDA or TorchScale.

The old HPSTN-specific simulator (`env_base`, custom robots/obstacles/rendering,
and `components`) has been removed. IR-Sim now owns simulation and rendering.
The remaining `env/utils` modules calculate the legacy LO/RVO feature geometry
required to preserve the trained networks' observation contract, while
`env/worlds/world.yaml` retains legacy checkpoint metadata used to recover
action scales. These required files are explicitly kept under version control.
`src/nn/hpstn/test.py` evaluates checkpoints through the same Gymnasium
adapter; pass `--episodes` to choose the evaluation count.
