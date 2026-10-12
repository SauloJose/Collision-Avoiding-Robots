# HPSTN with IR-Sim and Gymnasium

IR-Sim owns the simulation: world loading, robot motion, collisions, goals,
rendering, and native LiDAR ray casting. `HPSTNGymEnv` exposes that simulation
through Gymnasium's `reset()` and `step()` API and adapts its state to the
observation/action contract used by the supplied HPSTN checkpoints.

Run from the repository root:

```powershell
pip install -r requirements.txt
pip install -r requirements-hpstn.txt
python projects/HPSTN_proj/entry.py --checkpoint O_HPSTN --world world_ro
python projects/HPSTN_proj/entryGym.py --checkpoint O_HPSTN --world world_ro --render
python src/nn/hpstn/test.py --checkpoint O_HPSTN --world world_ro --episodes 100
```

Available worlds are `world`, `world_c`, `world_co`, `world_r`, and `world_ro`
under `environments/paper_figures/`. Use `--max-steps`, `--seed`, and
`--arrival-threshold` to configure an episode. `entry.py` shows the trained
policy in an IR-Sim window by default; use `--no-render` for headless
execution. `entryGym.py` is headless by default; use `--render` to display it.
Both run through the same Gymnasium environment and default to `O_HPSTN` on
`world_ro`.

## Gymnasium contract

```python
from projects.HPSTN_proj.hpstn_gym_env import HPSTNGymEnv

env = HPSTNGymEnv("environments/paper_figures/world_ro.yaml")
observation, info = env.reset(seed=0)
action = env.action_space.sample()
observation, reward, terminated, truncated, info = env.step(action)
env.close()
```

The environment treats the robot team as one Gymnasium agent:

- `observation["ego"]`: `(robots, 3, 6)` HPSTN ego state
- `observation["obstacles"]`: `(robots, 3, max_obstacles, 7)` lidar-obstacle features
- `observation["neighbors"]`: `(robots, 3, max_neighbors, 7)` RVO neighbor features
- `action`: normalized Cartesian velocities, shape `(robots, 2)`, in `[-1, 1]`

The three-frame axis preserves the temporal input expected by the trained
network. Feature arrays are zero-padded to fixed Gymnasium observation-space
shapes. The adapter uses IR-Sim's native 2D LiDAR with the checkpoint's
180-beam, 180-degree, 5 m scan geometry, then applies the HPSTN LO/RVO feature
calculations. Normalized actions are mapped to goal-aligned Cartesian
velocities and converted to the native differential-drive `(linear, angular)`
commands. The environment currently requires circular differential-drive
robots.

This is a Gymnasium environment, not a training script. It can be passed to a
compatible RL algorithm; the checkpoint runner is only needed to load and
evaluate the supplied HPSTN policies. The whole robot team is one Gymnasium
agent, so an algorithm controls all robots in each step. Algorithms that accept
dictionary observations can consume the returned observation directly; others
can apply their normal Gymnasium flattening wrappers.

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
`env/worlds/world.yaml` retains the training metadata used to recover their
action scales. These required files are explicitly kept under version control.
`src/nn/hpstn/test.py` evaluates checkpoints through the same Gymnasium
adapter; pass `--episodes` to choose the evaluation count.
