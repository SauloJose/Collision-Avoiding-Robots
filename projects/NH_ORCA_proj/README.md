# NH-ORCA: ORCA for non-holonomic robots

> **Test project of [HeDCA-Bench](../../README.md).** It runs NH-ORCA by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

A differential-drive robot can follow a holonomic velocity with a bounded position error `E`.
NH-ORCA solves ORCA for discs of radius `r + E`, restricted to the velocities the robot can
follow with that error, and maps the result to `[v, w]`. The restriction is a convex polygon
that enters the linear program: the solution is optimal among the trackable velocities, not a
projection of the holonomic one. `E` decreases stepwise when robots are close to each other.

`PyNHORCA` is in `src/nhorca.py`, with the values of the paper's experiments (see
[`src/bench/README.md`](../../src/bench/README.md#nh-orca-nhorca)). NH-ORCA is distinct from
S-ORCA: goals stay in the world frame and the controlled point is the center of the robot.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\NH_ORCA_proj\entry.py
```

The default scenario is `environments\benchmark\cenario2\NO_NH_env2.yaml`. Choose another
differential-drive world with `--world`, `--benchmark`, `--path`, or the
`--teste`/`--congested` options:

```powershell
python projects\NH_ORCA_proj\entry.py --benchmark NH_env3
python projects\NH_ORCA_proj\entry.py --teste --num-robots 50 --no-render
```

`--error-ratio` (`E` in robot radii), `--t-maneuver` (`T`), `--t-h`, `--t-h-obst`, `--w-max`,
`--wheel-base`, `--v-max`, `--d-max`, `--max-neighbors`, and `--radius-factor` change the
values used in the benchmark; `--help` lists all the options.

NH-ORCA is a classical planner and does not require policy training.

## Original research and related software

- [Original NH-ORCA paper](https://doi.org/10.1007/978-3-642-32723-0_15):
  Alonso-Mora et al., “Optimal Reciprocal Collision Avoidance for Multiple
  Non-Holonomic Robots,” DARS 2010, published in 2013
  ([PDF](https://la.disneyresearch.com/wp-content/uploads/alonsomora10dars_paper1.pdf)).
- [ORCA authors' project page and software](https://gamma.cs.unc.edu/ORCA/)
  links to the original [RVO2 repository](https://github.com/snape/RVO2), the
  holonomic ORCA implementation on which NH-ORCA is based. This project
  implements the non-holonomic extension independently in Python.
- [NH-ORCA-python](https://github.com/dongfangliu/NH-ORCA-python) is a related
  third-party implementation for two-wheeled robots, not an official
  Alonso-Mora et al. repository; its README cites the 2010 differential-drive
  paper.
