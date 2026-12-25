# Hybrid-RL: reinforcement learning inside a hybrid control

> **Test project of [HeDCA-Bench](../../README.md).** It runs Hybrid-RL by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

Hybrid-RL decides with the LiDAR alone, without communication: walls, moving obstacles, and other
robots are only readings of the sensor. A network trained by reinforcement learning receives the last
three scans, the goal, and the velocity of the robot, and gives `[v, w]`. It avoids collisions well,
but does not stop at the goal, so at each step a hybrid control chooses who drives the robot:

1. **PID**, if the goal is nearer than any obstacle, or if the robot is in open space: it goes
   straight to the goal.
2. **Safe policy**, if an obstacle is too close: the same network, with the scan scaled down (the
   obstacles look closer) and limited speed.
3. **Network**, in all the other cases.

**The authors published neither code nor weights** (searched on 2026-11-29: the article, the project
page, and GitHub). The network and the `stage2` weights are the ones of
[rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance), a third-party
implementation of the previous work of the same group. `HybridRLPolicy`, in
`src/nn/hybridrl/hybrid_rl_policy.py`, builds the hybrid control from the article. What the article
leaves open, and what was decided, is in [`docs/methods.md`](../../docs/methods.md#hybrid-rl).

## Run

From the repository root:

```powershell
pip install -r requirements.txt
git submodule update --init          # extras/HybridRL: the network and the weights
python projects\HYBRID_RL_proj\entry.py
```

The default scenario is `environments\benchmark\cenario2\NO_NH_env2.yaml`. Choose another one, with
differential-drive robots or a mixed team, with the [shared options](../README.md#options):

```powershell
python projects\HYBRID_RL_proj\entry.py --benchmark NH_env2      # with moving obstacles
python projects\HYBRID_RL_proj\entry.py --path environments\benchmark\cenario3\NH_env3.yaml
python projects\HYBRID_RL_proj\entry.py --teste --num-robots 10 --no-render
```

`--r-safe` and `--r-risk` (the distances that choose the PID and the safe policy), `--p-scale`,
`--v-safe`, `--k-v`, and `--k-w` change the values used in the benchmark; `--help` lists all the
options. To watch only the network, the "RL policy" of the article:

```powershell
python projects\HYBRID_RL_proj\entry.py --hybrid 0
```

In the benchmark the method is `hybridrl`:

```powershell
python -m src.bench.benchmark --method hybridrl --environment 1
```

The method is deterministic. The training is not here: it is in the repository of the weights.

## Limitations of the method

- The LiDAR covers the 180° ahead of the robot: what comes from behind is not seen.
- The network was trained with speeds of at most 1 m/s and 1 rad/s, and keeps these limits when the
  robots can go faster.
- It was trained to arrive within 0.5 m of the goal; the PID does the rest.

## Original research and related software

- Fan, Long, Liu, and Pan, “Distributed multi-robot collision avoidance via deep reinforcement
  learning for navigation in complex scenarios,” The International Journal of Robotics Research,
  vol. 39, no. 7, 2020 ([DOI](https://doi.org/10.1177/0278364920916531);
  [preprint](https://arxiv.org/abs/1808.03841)).
- Long et al., “Towards Optimally Decentralized Multi-Robot Collision Avoidance via Deep
  Reinforcement Learning,” ICRA 2018 ([preprint](https://arxiv.org/abs/1709.10082)), the previous
  work, which the weights implement.
- [rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance) (Tianyu Liu), the
  third-party implementation. It states no license, so it is a submodule and not part of this
  repository.
