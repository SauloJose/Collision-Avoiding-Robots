# S-ORCA: ORCA for differential-drive robots

> **Test project of [HeDCA-Bench](../../README.md).** It runs S-ORCA by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

The center of a differential-drive robot cannot move sideways, but a point ahead of the axle
can move in any direction. S-ORCA applies ORCA to that point, the *effective center*, with an
*effective radius* that contains the whole robot, and converts the chosen velocity into wheel
speeds. `PySORCA` is in `src/sorca.py`; the values are the ones of the paper (see
[`src/bench/README.md`](../../src/bench/README.md#s-orca-sorca)).

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\S-ORCA_proj\entry.py
```

The default is 100 differential-drive robots in
`environments\teste\homo\circular\non_holonomic\objects\none\homo_env_100_wide.yaml`.
Choose another differential-drive world with `--world`, `--benchmark`, `--path`, or the
`--teste`/`--congested` options:

```powershell
python projects\S-ORCA_proj\entry.py --benchmark NH_env3
python projects\S-ORCA_proj\entry.py --teste --num-robots 10 --no-wide --no-render
```

`--d-scale` is the offset of the effective center in robot radii and `--wheel-base` the
distance between the wheels (paper: `D = r` and `L = 2r`). `--t-h`, `--t-h-obst`, `--d-max`,
`--max-neighbors`, `--v-max` (maximum speed of each wheel), and `--radius-factor` change the
other values used in the benchmark; `--help` lists all the options.

The paper assumes a robot that reverses and turns at up to `v_max / r`. Robots without that
capability, as the ones of the benchmark, receive commands they cannot execute entirely.

This is a classical collision-avoidance planner, not an RL policy; it uses the
shared `IRSimGymEnv` episode lifecycle and requires no training.

## Original research and software

- [Original S-ORCA paper and authors' project page](https://gamma.cs.unc.edu/ORCA-DD/):
  Snape et al., “Smooth and Collision-Free Navigation for Multiple Robots
  Under Differential-Drive Constraints,” IROS 2010.
- The authors' [RVO2 repository](https://github.com/snape/RVO2) provides the
  open-source ORCA software underlying the method, ported in `src/orca.py`. The
  differential-drive extension is implemented from the paper.
- [NH-ORCA-python](https://github.com/dongfangliu/NH-ORCA-python) is a related
  third-party implementation for two-wheeled robots that cites the 2010
  differential-drive paper; it is not an official repository from the paper's
  authors.
