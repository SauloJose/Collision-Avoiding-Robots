# VO: Velocity Obstacles

> **Test project of [HeDCA-Bench](../../README.md).** It runs VO by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

The velocity obstacle of an object is the set of velocities that, if kept, lead the robot to
a collision with it, assuming the object keeps its own velocity. At each step the robot takes
the velocities it can reach, removes the velocity obstacles of imminent collisions, and picks
one of the remaining ones with a heuristic: the highest speed within an angle of the goal
direction (`MV`) or the highest speed on the line to the goal (`TG`). Unlike the reciprocal
methods, VO takes the whole effort of avoiding the other robots.

`PyVO` in `src/vo.py` follows Fiorini and Shiller; see
[`src/bench/README.md`](../../src/bench/README.md#vo-vo) for the choices the paper leaves
open.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\VO_proj\entry.py
```

The default world is
`environments\teste\homo\linear\holonomic\objects\mixed\homo_env_1.yaml`. Choose another
one, always with holonomic robots, with `--world`, `--benchmark`, `--path`, or the
`--teste`/`--congested` options:

```powershell
python projects\VO_proj\entry.py --benchmark H_env2
python projects\VO_proj\entry.py --benchmark H_env2 --heuristic TG --no-render
```

`--t-h`, `--heuristic`, `--mv-angle`, `--a-max`, `--d-max`, `--v-max`, and `--radius-factor`
change the values used in the benchmark; `--help` lists all the options. VO is a classical
planner and does not require policy training.

## Original research

- Fiorini and Shiller, “Motion Planning in Dynamic Environments Using Velocity Obstacles,”
  International Journal of Robotics Research, 1998
  ([DOI](https://doi.org/10.1177/027836499801700706)).
