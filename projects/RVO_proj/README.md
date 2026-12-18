# RVO: Reciprocal Velocity Obstacles

> **Test project of [HeDCA-Bench](../../README.md).** It runs RVO by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

With Reciprocal Velocity Obstacles, each robot assumes that the others share the effort of
avoiding a collision. At every step it samples velocities and takes the one with the lowest
penalty, which adds the inverse of the time to collision to the distance to the preferred
velocity. Robots decide independently and at the same time; obstacles, still or moving, are
plain velocity obstacles.

`PyRVO` in `src/rvo.py` follows the paper and ports what it leaves open from the authors'
RVO Library 1.1.1. The parameters are the ones of the official example; see
[`src/bench/README.md`](../../src/bench/README.md#rvo-rvo).

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\RVO_proj\entry.py
```

The default scenario is `environments\benchmark\cenario2\NO_env2.yaml`. Choose another one,
always with holonomic robots, with `--world`, `--benchmark`, `--path`, or the
`--teste`/`--congested` options:

```powershell
python projects\RVO_proj\entry.py --benchmark H_env3
python projects\RVO_proj\entry.py --teste --num-robots 50 --no-render
```

`--safety-factor` (the weight `w`), `--n-samples`, `--d-max`, `--max-neighbors`, `--v-max`,
and `--radius-factor` change the values used in the benchmark; `--help` lists all the
options. RVO is a classical planner and does not require policy training.

## Original project and references

- van den Berg, Lin, and Manocha, “Reciprocal Velocity Obstacles for Real-Time Multi-Agent
  Navigation,” ICRA 2008 ([DOI](https://doi.org/10.1109/ROBOT.2008.4543489),
  [PDF](https://gamma-web.iacs.umd.edu/RVO/icra2008.pdf)).
- [RVO Library 1.1.1](https://gamma.cs.unc.edu/RVO2/downloads/) (Copyright 2008 University
  of North Carolina at Chapel Hill, Apache License 2.0).
