# DWA: Dynamic Window Approach

> **Test project of [HeDCA-Bench](../../README.md).** It runs DWA by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

The Dynamic Window Approach chooses `[v, w]` among the circular trajectories that the robot
can reach in one step with its accelerations (the dynamic window) and on which it can still
stop before the first obstacle (the admissible velocities). It takes the one that maximizes
the smoothed sum of three terms: heading to the goal, clearance on the trajectory, and speed.

`PyDWA` in `src/dwa.py` follows Fox, Burgard, and Thrun, with their weights and accelerations,
and reproduces the experiments of the paper (see
[`src/bench/README.md`](../../src/bench/README.md#dwa-dwa)). `entry.py` draws the trajectory
chosen by the first moving robot as a red dashed line.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\DWA\entry.py
```

The default scenario is `environments\benchmark\cenario4\NH_env4.yaml`. Choose
another one, always with differential-drive robots only, with the shared options:

```powershell
python projects\DWA\entry.py --benchmark NH_env2
python projects\DWA\entry.py --path environments\benchmark\cenario0\NH_R8_env0.yaml
python projects\DWA\entry.py --teste --num-robots 10 --no-render
```

`--alpha`, `--beta`, `--gamma`, `--acceleration`, `--angular-acceleration`,
`--side-clearance`, `--obstacle-range`, `--v-max`, `--w-max`, and `--radius-factor` change the
values used in the benchmark; `--help` lists all the options.

## Limitations of the method

DWA was designed for one robot among obstacles seen by range sensors. It does not predict
motion: the other robots enter as still obstacles at their current position, so two robots
that approach each other need twice the braking distance each of them assumes. The heading
term also creates local minima in front of obstacles; the paper recommends a smaller `alpha`
in wide and populated environments, and the benchmark keeps the value of the experiments.

This is a classical online controller and does not require policy training. In the benchmark,
it also runs on the mixed-kinematics scenarios through the
[onboard converter](../../src/bench/README.md#mixed-kinematics-scenario-1).

## Original paper and reference implementation

- [Original DWA paper](https://doi.org/10.1109/100.580977): Fox, Burgard, and
  Thrun, “The Dynamic Window Approach to Collision Avoidance,” IEEE Robotics
  & Automation Magazine, 1997.
- [PythonRobotics DWA example](https://github.com/AtsushiSakai/PythonRobotics/tree/master/PathPlanning/DynamicWindowApproach)
  is a separate educational/reference implementation, not the original
  authors' repository. `src/dwa.py` is implemented from the paper.
