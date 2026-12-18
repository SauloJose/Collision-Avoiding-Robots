# AVOCADO: Adaptive Optimal Collision Avoidance Driven by Opinion

> **Test project of [HeDCA-Bench](../../README.md).** It runs AVOCADO by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

AVOCADO is a velocity-obstacle planner for holonomic robots. Instead of assuming that
every neighbor shares the avoidance effort, it adapts to the cooperation it observes
through a nonlinear opinion model, which also breaks the deadlocks of symmetric scenes.

The planner is the authors' C++ library (Python package `pyavocado`, sources in
`extras/AVOCADO`), unmodified. `PyAVOCADO` in `src/avocado.py` drives it as the authors'
scripts do, with the values of Table I of the paper: adaptive responsibility, moving obstacles
as non-cooperative agents, and static ones as polygons. `entry.py` uses the same planner and
parameters as the benchmark, which keeps Table I and the sensing range of 2.5 m, and replaces
the number of neighbors, the horizons, and the direction of the preferred velocity by
[values calibrated for circular scenarios](../../src/bench/README.md#calibrated-values-orca-avocado-and-ddavocado).

The adaptation is only active with `const_alpha > 1` (the authors use 100). The default value
of the library, 0.5, turns it into plain ORCA.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\AVOCADO\entry.py
```

`requirements.txt` compiles and installs the library (`pyavocado`) with `extras/pyavocado`, from
the sources of the submodule `extras/AVOCADO`. It needs a C++ compiler; see
[Installation](../../README.md#installation). To add it to an installation made without it, run
`pip install .\extras\pyavocado`.

The default scenario is `environments\benchmark\cenario2\env2.yaml`. Choose another one,
always with holonomic robots, with `--world`, `--benchmark`, `--path`, or the
`--teste`/`--congested` options:

```powershell
python projects\AVOCADO\entry.py --benchmark H_env4
python projects\AVOCADO\entry.py --path environments\benchmark\cenario0\H_R14_env0.yaml
python projects\AVOCADO\entry.py --teste --num-robots 50 --no-render
```

`--time-horizon`, `--time-horizon-obst`, `--neighbor-dist`, `--max-neighbors`,
`--base-bias`, `--noise-scale`, `--max-noise`, `--const-alpha`, `--v-max`, the opinion parameters (`--a`, `--b`, `--c`, `--d`,
`--kappa`, `--epsilon`, `--delta`), and `--radius-factor` change the values used in the
benchmark; see [`src/bench/README.md`](../../src/bench/README.md#avocado-avocado).

The library adds a small noise to the perceived velocities, as the paper proposes, with a
generator that cannot be seeded: two runs with the same seed are not identical (the angular
noise of `--noise-scale` is seeded). AVOCADO does not require policy training.

## Original project and reference

- [Official AVOCADO repository](https://github.com/dmartinezbaselga/AVOCADO)
- Martinez-Baselga et al., “AVOCADO: Adaptive Optimal Collision Avoidance Driven by
  Opinion,” IEEE Transactions on Robotics, 2025
  ([DOI](https://doi.org/10.1109/TRO.2025.3552350),
  [arXiv:2407.00507](https://arxiv.org/abs/2407.00507)).
