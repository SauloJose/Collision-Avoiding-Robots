# RL-RVO in IR-Sim

The policy of [Han et al., “Reinforcement Learned Distributed Multi-Robot Navigation With Reciprocal Velocity
Obstacle Shaped Rewards,” IEEE Robotics and Automation Letters, 2022](https://doi.org/10.1109/LRA.2022.3161699),
with the network and the weights of the [authors' repository](https://github.com/hanruihua/rl_rvo_nav). Only the
inference is here; the training is in their repository. The comparison with the article and with their code, value
by value, is in [`docs/methods.md`](../../../docs/methods.md#rl-rvo).

## Run

From the root of the repository, with a window:

```powershell
python projects\RL_RVO_proj\entry.py
python projects\RL_RVO_proj\entry.py --benchmark NH_env3 --no-render
```

The default scenario is `NO_NH_env2`. The weights are `checkpoints/pre_train.pt`, the same as the ones of
`pre_train_1000.pt`, the file of the test script of the authors; `--checkpoint` loads another file. A checkpoint is a
Python pickle, which can run code when it is loaded: open only the ones you trust.

`--radius-margin`, `--v-max`, `--tau`, and `--mu` change the values below. The other options are the ones of every
[test project](../../../projects/README.md#options). In the benchmark, the method is `rlrvo`.

From Python:

```python
from src.gymnasium_env import IRSimGymEnv
from src.nn.rlrvo.rl_rvo_policy import RLRVOPolicy

env = IRSimGymEnv("environments/benchmark/cenario3/NH_env3.yaml")
policy = RLRVOPolicy(env)
observation, _ = env.reset(seed=0)
policy.reset()
commands = policy.act(observation)  # (robots, 2), [v, w]
env.close()
```

## Observation

The input of the network is the state of the robot followed by at most five neighbors, all rounded to two decimals:

| Part | Values |
|---|---|
| State (6) | velocity `vx, vy`, desired velocity `vxd, vyd`, heading, and radius |
| Each neighbor (8) | reciprocal velocity obstacle (apex, left ray, and right ray), distance, and risk |

- A neighbor is a robot, a circular obstacle (a plain velocity obstacle), or an edge of a polygon (a line obstacle),
  within 4 m of the center of the robot. The features and their order are a port of `rvo_inter.py`: the most
  dangerous one is the last. The network is recurrent, so the sequence is not padded; without neighbors, it is one
  record of zeros.
- The distance goes from the center of the robot to the surface of the neighbor. The risk is computed for the
  current velocity of the robot, as the article defines it.
- The radius of the robot itself is inflated by 0.2 m (`--radius-margin`), as in the test world of the authors; the
  neighbors keep theirs.
- With the noise of the benchmark, the robot uses the perceived state of the others and of the moving obstacles, and
  its own position with the localization error.

## Action

The network gives an increment of the velocity of the robot, taken as the mean of the policy, without sampling. The
result is a velocity in the world, limited to 1.5 m/s (`--v-max`), which the conversion of the authors turns into
`[v, w]` (`omni_to_diff`; `--tau` is its time to correct the heading, 0.2 s).

So the robots must accept differential-drive commands: a world with omnidirectional robots is refused. In the mixed
scenarios of the benchmark and of the test projects, these robots get an
[onboard converter](../../bench/README.md#mixed-kinematics).

## Files

| File | Contents |
|---|---|
| [`rl_rvo_policy.py`](rl_rvo_policy.py) | `RLRVOPolicy` and `RLRVOConfig`: loads a checkpoint and decides |
| [`rl_rvo_obs.py`](rl_rvo_obs.py) | Observation and conversion of the action, without PyTorch |
| [`method.py`](method.py) | What the benchmark loads ([`conf/methods/rlrvo.yaml`](../../../conf/methods/rlrvo.yaml)) |
| `project/`, `checkpoints/` | Network and weights of the authors ([license](LICENSE)) |

The tests are `python -m unittest tests.test_rl_rvo_obs tests.test_rl_rvo_policy`.
