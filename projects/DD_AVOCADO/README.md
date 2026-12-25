# DD-AVOCADO: AVOCADO for differential-drive robots

> **Test project of [HeDCA-Bench](../../README.md).** It runs DD-AVOCADO by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

AVOCADO plans for robots that move in any direction. A differential robot asked to follow those
velocities deviates from them, and in a crowd that deviation is a collision. DD-AVOCADO keeps the
adaptation of AVOCADO and adds two things: the radii are enlarged by the largest deviation allowed
(`error_max`), and the chosen velocity has to be inside `P_AHV`, the rectangle of velocities that
the robot follows with at most that deviation. The result is mapped to `[v, w]` with the
controller of NH-ORCA.

**The authors published no code for this method** (searched on 2026-11-29: the article, the
repositories of the authors, and GitHub). `PyDDAVOCADO`, in `src/ddavocado.py`, is built from the
article over the AVOCADO library of the same authors, unmodified: it updates the opinions and
returns the half-planes, and the linear program is solved again here with the rectangle as a hard
constraint. What the article leaves open, and what was decided, is in
[`docs/methods.md`](../../docs/methods.md#dd-avocado).

`entry.py` uses the same planner and parameters as the benchmark: `error_max` and `T` of the
hardware experiments of the article, and the number of neighbors, the horizons, and the direction of
the preferred velocity of AVOCADO's
[values calibrated for circular scenarios](../../docs/methods.md#calibrated-values).

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\DD_AVOCADO\entry.py
```

It needs `pyavocado`, as [AVOCADO](../AVOCADO/README.md#run) does. The default scenario is
`environments\benchmark\cenario2\NO_NH_env2.yaml`. Choose another one, with differential-drive
robots or a mixed team, with the [shared options](../README.md#options):

```powershell
python projects\DD_AVOCADO\entry.py --benchmark NH_env3
python projects\DD_AVOCADO\entry.py --path environments\benchmark\cenario0\NH_R14_env0.yaml
python projects\DD_AVOCADO\entry.py --teste --num-robots 50 --no-render
```

`--error-max`, `--t-maneuver`, `--wheel-base`, the parameters of AVOCADO (`--time-horizon`,
`--base-bias`, `--const-alpha`, ...), and `--radius-factor` change the values used in the
benchmark; `--help` lists all the options. In the benchmark the method is `ddavocado`:

```powershell
python -m src.bench.benchmark --method ddavocado --environment 1
```

As in AVOCADO, the library adds a small noise to the perceived velocities with a generator that
cannot be seeded, so two runs with the same seed are not identical. The method does not require
training.

## Original research and related software

- Martinez-Baselga, Lanaspa, Riazuelo, and Montano, “Adaptive Optimal Collision Avoidance of
  Dynamic Agents for Differential-Drive Robots,” Robotics, vol. 15, no. 4, article 72, 2026
  ([DOI](https://doi.org/10.3390/robotics15040072), open access;
  [PDF](https://zaguan.unizar.es/record/171052/files/texto_completo.pdf)).
- [Official AVOCADO repository](https://github.com/dmartinezbaselga/AVOCADO), the library it is
  built on.
- NH-ORCA ([paper](https://doi.org/10.1007/978-3-642-32723-0_15)), where the controller and the
  tracking error come from.
