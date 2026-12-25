# RL-RVO: reinforcement learning with reciprocal velocity obstacles

> **Test project of [HeDCA-Bench](../../README.md).** It runs RL-RVO by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

RL-RVO is a policy trained by reinforcement learning. Each robot knows the position, the velocity, and
the radius of the others by communication, and describes each neighbor to the network by its
reciprocal velocity obstacle (the velocities that would lead to a collision, when both robots share the
effort of avoiding it), its distance, and its risk. The network is recurrent: it reads at most five
neighbors, the most dangerous one last, and gives an increment to the velocity of the robot. The result
is converted to `[v, w]`.

The network and the weights are the ones of the authors, without retraining. Only the inference is
here; the training is in their repository. The comparison with the article and with their code is in
[`docs/methods.md`](../../docs/methods.md#rl-rvo), and the details of the observation and of the action
are in the [guide of `src/nn/rlrvo/`](../../src/nn/rlrvo/README.md).

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\RL_RVO_proj\entry.py
```

The default scenario is `environments\benchmark\cenario2\NO_NH_env2.yaml`. Choose another one, with
differential-drive robots or a mixed team, with the [shared options](../README.md#options):

```powershell
python projects\RL_RVO_proj\entry.py --benchmark NH_env3
python projects\RL_RVO_proj\entry.py --path environments\benchmark\cenario0\NO_NH_R10_env0.yaml
python projects\RL_RVO_proj\entry.py --teste --num-robots 10 --no-render
```

`--mu`, `--tau`, `--radius-margin`, and `--v-max` change the values used in the benchmark, and `--help`
lists all the options. `--checkpoint` loads other weights: the file is a Python pickle, which can run
code when it is loaded, so open only the ones you trust. In the benchmark the method is `rlrvo`:

```powershell
python -m src.bench.benchmark --method rlrvo --environment 1
```

## Limitations of the method

The policy was trained only in circles of robots, without obstacles. Here it also observes them: a
circular obstacle as a velocity obstacle that does not share the effort, and each edge of a polygon as a
line obstacle.

## Original research

- Han et al., “Reinforcement Learned Distributed Multi-Robot Navigation With Reciprocal Velocity
  Obstacle Shaped Rewards,” IEEE Robotics and Automation Letters, 2022
  ([DOI](https://doi.org/10.1109/LRA.2022.3161699)).
- [Authors' repository](https://github.com/hanruihua/rl_rvo_nav), with the network and the weights used
  here ([license](../../src/nn/rlrvo/LICENSE)).
