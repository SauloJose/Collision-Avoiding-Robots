# Heter-CA: collision avoidance for heterogeneous mobile robots

> **Test project of [HeDCA-Bench](../../README.md).** It runs Heter-CA by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

Heter-CA is a reactive method for differential robots of different sizes and limits. The robots
communicate position, heading, speed, and radius, and each one senses the static obstacles with
its LiDAR. If a neighbor in the field of view (220° and 1.2 m) is going to cross its path, the
robot slows down and turns right until the neighbor is at its left; an obstacle is avoided by the
side that needs the smaller turn. Without anything ahead it goes straight to the goal. There is no
optimization, only proportional laws, so it is very cheap to compute.

**The authors published no code** (searched on 2026-11-29: the article, its authors, and GitHub).
`PyHeterCA`, in `src/heterca.py`, is written from the article, with the LiDAR of `src/lidar.py`,
cast over the true geometry of the world. The article leaves several points open and contradicts
itself in others; each of them, with the decision taken and its effect, is in
[`docs/methods.md`](../../docs/methods.md#heter-ca).

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\Heter_CA\entry.py
```

The default scenario is `environments\benchmark\cenario2\NO_NH_env2.yaml`. Choose another one, with
differential-drive robots or a mixed team, with the [shared options](../README.md#options):

```powershell
python projects\Heter_CA\entry.py --benchmark NH_env4
python projects\Heter_CA\entry.py --path environments\benchmark\cenario1\NH_env1.yaml
python projects\Heter_CA\entry.py --teste --num-robots 10 --no-render
```

`--fov-depth`, `--fov-angle`, `--d-max`, `--responsibility`, `--angle-threshold`,
`--parallel-tolerance`, `--rightmost 1`, `--ignore-robots 1`, `--v-max`, `--w-max`, and
`--radius-factor` change the values used in the benchmark; `--help` lists all the options. In the
benchmark the method is `heterca`:

```powershell
python -m src.bench.benchmark --method heterca --environment 1
```

The method is deterministic and does not require training.

## Limitations of the method

The article declares three: it does not avoid moving obstacles that do not communicate, it does
not work well among dense and irregular obstacles, and it ignores the dynamics of the robot. The
equations add others, explained in
[`docs/methods.md`](../../docs/methods.md#known-limitations): a robot next to a wall or side by side
with another one can stop forever, and within `d_max` of the goal nothing is avoided.

## Original research

- Chen, Cao, Cheng, and Jiang, “Towards Efficient Distributed Collision Avoidance for
  Heterogeneous Mobile Robots,” IEEE Transactions on Mobile Computing, vol. 23, no. 5,
  pp. 3605–3619, 2024 ([DOI](https://doi.org/10.1109/TMC.2023.3279906)).
