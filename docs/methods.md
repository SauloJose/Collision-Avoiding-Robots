# Methods

How each method of [HeDCA-Bench](../README.md) works, the values it runs with next to the ones of
its authors, and what was decided here. The source of the values is the code and the YAMLs of
[`conf/methods/`](../conf/methods/README.md); this page documents them. To change one, see
[How to change a value](../conf/README.md#how-to-change-a-value).

Every method follows its authors: the equations of the paper, the official code when there is one,
and the parameter values of the authors. The exception is the neighborhood, the horizons, and the
angular deviation of `orca`, `avocado`, and `ddavocado`, which are [calibrated](#calibrated-values)
for circular scenarios. `tests/test_methods.py` checks each planner against its reference.

- [Summary](#summary), [how to read the tables](#how-to-read-the-tables),
  [what was adjusted](#what-was-adjusted), [common settings](#common-settings), and
  [calibrated values](#calibrated-values)
- Geometric planners: [VO](#vo), [RVO](#rvo), [ORCA](#orca), [AVOCADO](#avocado),
  [S-ORCA](#s-orca), [NH-ORCA](#nh-orca), [DD-AVOCADO](#dd-avocado), [DWA](#dwa),
  [Heter-CA](#heter-ca)
- Learned policies: [RL-RVO](#rl-rvo), [HPSTN](#hpstn), [Hybrid-RL](#hybrid-rl)
- [Known limitations](#known-limitations)

## Summary

| Method | Authors | Implementation | Plans in | What it knows about the world |
|---|---|---|---|---|
| `vo` | Fiorini and Shiller, 1998 | `src/vo.py` | omni | Circles, polygons, and the velocity of everything that moves |
| `rvo` | van den Berg, Lin, and Manocha, 2008 | `src/rvo.py`, port of the RVO Library 1.1.1 | omni | Same |
| `orca` | van den Berg et al., 2011 | `src/orca.py`, port of RVO2 | omni | Same |
| `avocado` | Martinez-Baselga et al., 2025 | Authors' C++ library through `src/avocado.py` | omni | Same; static circles as circumscribed 16-sided polygons |
| `sorca` | Snape et al., 2010 (ORCA-DD) | `src/sorca.py` | diff | Same, as ORCA |
| `nhorca` | Alonso-Mora et al., 2010 | `src/nhorca.py` | diff | Same, as ORCA |
| `ddavocado` | Martinez-Baselga et al., 2026 | `src/ddavocado.py`, over `src/avocado.py` and the controller of `src/nhorca.py` | diff | Same, as AVOCADO |
| `dwa` | Fox, Burgard, and Thrun, 1997 | `src/dwa.py` | diff | Circles and polygons; everything that moves is taken as still |
| `heterca` | Chen et al., 2024 | `src/heterca.py` | diff | LiDAR (220°, 1.2 m) for obstacles, communication for the other robots |
| `rlrvo` | Han et al., 2022 | Authors' network, `src/nn/rlrvo/` | diff | Circles and wall segments within 4 m, at most five |
| `hpstn` | Zhou et al., 2026 | Authors' network, `src/nn/hpstn/` | diff | LiDAR for obstacles, communication for the other robots |
| `hybridrl` | Fan et al., 2020 | `src/nn/hybridrl/`, over the network of a third-party implementation of Long et al., 2018 | diff | LiDAR only |

"Plans in" is the kinematics of the commands: `omni` methods return `[forward, lateral]` in the
robot body frame, and `diff` methods return `[v, w]`. Teams that mix both run through the
[onboard converter](../src/bench/README.md#mixed-kinematics).

The nine geometric planners share one adapter (`src/adapter.py`), which reads the world through
`src/scene.py`. Robots and moving obstacles are discs; a rectangular robot is the disc of its
bounding radius. The planners see those discs **10% larger** (`RADIUS_FACTOR = 1.1`): the papers only
guarantee zero distance between discs, and here a touch caused by rounding already counts as a
collision. The value is the one the authors of AVOCADO use for their method and for their ORCA
baseline. The learned policies see the real radii.

## How to Read the Tables

**Status:** where the value of the benchmark comes from.

| Status | Authors' value? | Meaning |
|---|---|---|
| same | yes | The authors' value. A source in parentheses says which one, when they give more than one (paper, code, hardware). |
| calibrated | no, adjusted by us | Calibrated in the circular scenarios (`time_horizon_obst` of AVOCADO and DD-AVOCADO, in all of them). It replaces the authors' value or adds something the original method does not have (the angular deviation). |
| adapted | yes, converted | The authors' value, converted to the robots or to the simulator of the benchmark. |
| ours | no, chosen by us | The authors give no value, or the benchmark requires a choice. |

**Authors:** "not given" means that the text does not state the value; "none", that the method does
not have the parameter.

**Set in:** where the value is.

| Set in | Where |
|---|---|
| `calibrated`, `parameters` | Table of that name in `conf/methods/<method>.yaml` |
| scenario | YAMLs of `environments/benchmark/` (limits, sizes, time step), given to the method by the `scenario` field of its YAML |
| CLI | Option of `python -m src.bench.benchmark` |
| default | Default of the constructor, or constant, in the file of the method |
| code | Fixed in the code of the method, not a parameter |
| checkpoint | The checkpoint of a learned method and its configuration |

## What Was Adjusted

Only the values that are not the authors' unchanged. The rest of each table is `same`.

| Method | Calibrated | Adapted | Ours |
|---|---|---|---|
| VO | | `a_max` | `t_h`, `mv_angle`, `n_speeds`, `n_angles` |
| RVO | | time step | `goal_tolerance` |
| ORCA | `t_h`, `t_h_obst`, `d_max`, `base_bias`, `noise_scale` | | |
| AVOCADO | `max_neighbors`, `time_horizon`, `time_horizon_obst`, `base_bias`, `noise_scale` | | static circles as polygons |
| S-ORCA | | reverse motion | `t_h`, `t_h_obst`, `d_max`, `max_neighbors`, `perturbation` |
| NH-ORCA | | `wheel_base`, reverse motion | `t_h_obst`, `d_max`, `max_neighbors`, `n_rays` |
| DD-AVOCADO | the five of AVOCADO | `wheel_base`, reverse motion, time step, grid of `S_AHV` | choice of the rectangle, static obstacles |
| DWA | | time interval | `obstacle_range`, `side_clearance`, `dist` in Eq. 14, `n_linear`, `n_angular`, `goal_tolerance` |
| Heter-CA | | communication range, time step, LiDAR geometry | `responsibility`, `d_max`, `ε_g`, `angle_threshold`, `parallel_tolerance` |
| RL-RVO | | radius of the robots, `std_factor` | polygons as edges, limit of `w` on both sides |
| HPSTN | | robots | |
| Hybrid-RL | | `r_safe` and `r_risk` (exchanged), goal radius, stop at the goal, robots | law and gains of the PID |

## Common Settings

Equal for every method.

| Setting | Value | Set in |
|---|---|---|
| Time step (`dt`) | 0.1 s (10 Hz) | scenario; CLI (`--steptime`, in ms) |
| Circular robots | radius of 0.2 m | scenario |
| Rectangular robots | 0.65 m by 0.4 m; the geometric planners see the bounding disc (0.38 m) | scenario |
| Limits of the omnidirectional robots | 1.5 m/s in each axis | scenario |
| Limits of the differential robots | `v` in [0, 1.5] m/s, `w` in [-1.5, 1.5] rad/s | scenario |
| Preferred speed (`v_max`) | the speed limit of the robots | scenario |
| Acceleration limits | none | scenario |
| Episode length | 500 steps (50 s) | CLI (`--max-steps`) |
| Goal tolerance | 0.2 m | CLI (`--goal-tolerance`) |
| Start displacement | at most 0.05 m, from the episode seed, equal for every method | CLI (`--start-jitter`) |
| Radius factor of the geometric planners | 1.1 | `RADIUS_FACTOR` in [`src/adapter.py`](../src/adapter.py); CLI (`--radius-factor`) |
| Communication noise, localization error | standard deviations of 0.02, 0.05, and 0.10 m in `_low`, `_medium`, and `_high` | [`src/bench/perception.py`](../src/bench/perception.py); CLI ([noise levels](../projects/BENCHMARK/README.md#noise-levels)) |
| LiDAR noise | standard deviations of 0.01, 0.05, and 0.15 m in `_low`, `_medium`, and `_high` | scenario; CLI (`--lidar-std-levels`) |
| Onboard converter of the mixed teams | control point 0.1 m ahead of the axle | `LOOKAHEAD` in [`src/onboard_converter.py`](../src/onboard_converter.py) |
| Processor | one core, also for the networks | `load_policy` in [`src/bench/controllers.py`](../src/bench/controllers.py) |

## Calibrated Values

`orca`, `avocado`, and `ddavocado` run with values calibrated in the circular scenarios, kept in the
`calibrated` table of their YAMLs and saved in every results file (`config.planner_calibration`). The
defaults of `PyORCA`, `PyAVOCADO`, and `PyDDAVOCADO` are still the authors' ones. `ddavocado` uses
the table of `avocado`, the method it extends. S-ORCA and NH-ORCA, which are built on ORCA, are not
affected.

| Parameter | `orca`: authors | `orca`: benchmark | `avocado`: authors | `avocado`, `ddavocado`: benchmark |
|---|---|---|---|---|
| Neighbor distance | 15 m | 3 m | 2.5 m | 2.5 m |
| Maximum number of neighbors | 10 | 10 | 15 | 14 |
| Horizon, agents | 5 s (10 s in `Circle.cc`) | 1 s | 2.5 s | 1 s |
| Horizon, static obstacles | 5 s (10 s in `Circle.cc`) | 1 s | 2.5 s | 1.5 s |
| Angular bias `b0` | none | 0.10 rad | none | 0.15 rad |
| Angular noise | none | 0.02 rad | none | 0.02 rad |

**Angular deviation.** In a circle with antipodal goals, ORCA deadlocks because of the symmetry. The
authors of AVOCADO report it: "ORCA experiences deadlocks from geometrical symmetries, so it fails in
all cooperative circle scenarios" ([arXiv:2407.00507](https://arxiv.org/abs/2407.00507), section V-B).
The preferred velocity is rotated by `bias + noise`, with
$\text{bias} = \text{clip}(b_0 / \sqrt{N/10},\ 0.03,\ b_0)$ for a team of $N$ robots. All the robots
deviate to the same side, so the exchange of positions becomes a roundabout. The noise is
$0.02 \sin(12.9898\,x + 78.233\,y)$ in `orca`, with $(x, y)$ the position of the robot, and uniform in
$[-0.02, 0.02]$, seeded by the episode, in `avocado` and `ddavocado`. It is not part of the original
methods.

**Horizons and neighbor distance.** The values of the authors belong to robots of other sizes and
speeds. To compare them, the table gives the horizon as the distance traveled at the preferred speed,
in radii of the robot ($\tau v / r$), and the neighbor distance in radii ($d / r$). This is our
analysis, not a claim of the authors.

| Method | Source | r (m) | v (m/s) | τ (s) | τ v / r | d / r |
|---|---|---|---|---|---|---|
| ORCA | `Blocks.cc`, `Roadmap.cc` | 2.0 | 1.0 | 5 | 2.5 | 7.5 |
| ORCA | `Circle.cc` | 1.5 | 1.0 | 10 | 6.7 | 10 |
| **ORCA** | **benchmark** | 0.2 | 1.5 | 1 | **7.5** | **15** |
| ORCA | authors' values taken literally | 0.2 | 1.5 | 5 | 37.5 | 75 |
| AVOCADO | paper and code | 0.2 | 1.0 | 2.5 | 12.5 | 12.5 |
| **AVOCADO, DD-AVOCADO** | **benchmark** | 0.2 | 1.5 | 1 | **7.5** | **12.5** |
| NH-ORCA | paper, section 5 | 0.05 | 0.1 | 7 | 14 | not given |
| **NH-ORCA** | **benchmark** | 0.2 | 1.5 | 7 | **52.5** | 75 |
| **S-ORCA** | **benchmark** (effective radius `r + D`) | 0.4 | 1.06 | 5 | **13.3** | 37.5 |
| RVO | paper, Circle experiment | not given | not given | no horizon | no horizon | 8 |
| **RVO** | **benchmark** | 0.2 | 1.5 | no horizon | no horizon | **75** |
| **VO** | **benchmark** | 0.2 | 1.5 | 5 | **37.5** | unlimited |

With r = 0.2 m and v = 1.5 m/s, one second corresponds to 7.5 radii, inside the range of the published
values (2.5 to 14). Heter-CA has no horizon: what limits how early it reacts is the depth of the field
of view, 1.2 m, which is 5.2 to 11.4 radii in the article and 6 here, but 2.4 to 2.7 s in the article
(0.45 to 0.50 m/s) and 0.8 s here (1.5 m/s).

**What is not converted.** NH-ORCA, S-ORCA, Heter-CA, RVO, and VO keep values in seconds and meters.
Relative to the size and the speed of the robots, the horizons of NH-ORCA and VO and the neighbor
distances of NH-ORCA, S-ORCA, and RVO are longer than in the original experiments, which tends to make
these methods more conservative. The distance matters less than the horizon here, because a team has at
most 14 robots and each one considers the 10 nearest.

**Static obstacles of AVOCADO.** `time_horizon_obst` is the only value chosen in all the scenarios (24
at the time), for `avocado` and `ddavocado` together, with episode seeds other than the ones of the
benchmark.

The sensing range of AVOCADO (2.5 m, the limited sensing of its paper), its adaptation
(`const_alpha = 100`), and its opinion parameters (Table I) are not calibrated.

## Geometric Planners

### VO

Fiorini and Shiller, "Motion Planning in Dynamic Environments Using Velocity Obstacles," 1998
([DOI](https://doi.org/10.1177/027836499801700706)). File: [`src/vo.py`](../src/vo.py).

At each step the robot takes the velocities it can reach (RV), removes the velocity obstacles of
everything around it, with the velocity each one has now, and picks one of the remaining *reachable
avoidance velocities* (RAV). Only imminent collisions count, the ones before the horizon `t_h`. The
other robots are moving obstacles, without reciprocity, which is the difference to RVO.

The heuristics are the ones of the paper: `MV`, the highest speed within an angle of the direction of
the goal, and `TG`, the highest speed on the line to the goal. With `TG`, a robot that faces a still
obstacle slows down and never goes around it.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| `heuristic` | TG or MV | MV | same | default |
| `t_h` (imminent collision horizon) | exists in the method; value not checked | 5 s, the horizon of the RVO2 examples | ours | default |
| `mv_angle` | "within some angle"; value not checked | 90° | ours | default |
| `n_speeds`, `n_angles` (polar grid of velocities) | value not checked | 15, 181 | ours | default |
| `a_max` | part of the method (reachable velocities) | none, since the robots have no limit | adapted | default |
| `d_max` (neighbor distance) | none | none | same | default |

**Ours:** also the choice of the latest collision when no avoidance velocity is left. The full text of
the paper is not openly available, so its numeric values could not be checked; the definitions were
checked against the [RVO paper](https://gamma-web.iacs.umd.edu/RVO/icra2008.pdf) (section III) and an
[open-access article](https://www.mdpi.com/1424-8220/23/6/3039) that describes TG and MV.

### RVO

[van den Berg, Lin, and Manocha, 2008](https://gamma-web.iacs.umd.edu/RVO/icra2008.pdf), and the
official example of the [RVO Library 1.1.1](https://gamma.cs.unc.edu/RVO2/downloads/) (`example.cpp`,
robots with a radius of 2 m). File: [`src/rvo.py`](../src/rvo.py).

Each robot, independently, takes the velocity of lowest penalty `w / tc(v') + |v_pref - v'|` among the
samples of the speed disc. The time to collision `tc` uses the reciprocal relative velocity
`2v' - v_A - v_B` for robots and `v' - v_O` for obstacles. The candidate selection, the first sample
(`v_pref`), the segment test, and the behavior in contact are ported from `Agent.cpp`.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| `n_samples` | 250 (paper, section VI, and library) | 250, seeded by the episode | same | default |
| `safety_factor` (`w`) | 7.5 (library); not given in the paper | 7.5 | same | default |
| `d_max` | 15 m (library); 8 agent radii in the Circle experiment (paper) | 15 m | same (library) | default |
| `max_neighbors` | 10 (library) | 10 | same | default |
| Time step | 0.25 s (paper) | 0.1 s | adapted | scenario |
| `goal_tolerance` (null preferred velocity) | "close to the goal" (paper, section V-C) | 0.2 m | ours | CLI |
| Static obstacles | penalized as any object (paper); only when it is too late to brake, because a roadmap goes around them (library) | penalized as any object | same (paper) | code |

### ORCA

[van den Berg et al., "Reciprocal n-Body Collision Avoidance"](https://gamma.cs.unc.edu/ORCA/publications/ORCA.pdf),
2011. File: [`src/orca.py`](../src/orca.py), YAML: [`orca.yaml`](../conf/methods/orca.yaml).

Port of the authors' library, [RVO2](https://github.com/snape/RVO2), to Numba: the half-planes of the
agents and of the obstacles, and the 2-D and 3-D linear programs, in which the constraints of the
obstacles are never relaxed. The tests compare it with the RVO2 code compiled inside AVOCADO. The
preferred speed decreases in the last second, as in `Circle.cc`.

The paper gives no values; the authors' ones are in the examples of RVO2: `Blocks.cc` and `Roadmap.cc`
(radius of 2 m) and `Circle.cc` (radius of 1.5 m), all with a preferred speed of 1 m/s.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| `t_h` | 5 s (`Blocks`, `Roadmap`), 10 s (`Circle`) | 1 s | calibrated | `calibrated` |
| `t_h_obst` | 5 s (`Blocks`, `Roadmap`), 10 s (`Circle`) | 1 s | calibrated | `calibrated` |
| `d_max` | 15 m | 3 m | calibrated | `calibrated` |
| `max_neighbors` | 10 | 10 | same | `calibrated` |
| `base_bias` (angular bias) | none | 0.10 rad | calibrated | `calibrated` |
| `noise_scale` (angular noise) | none | 0.02 rad | calibrated | `calibrated` |
| `perturbation` of `v_pref` | 1e-4 m/s (`Blocks`) | 1e-4 m/s | same | default |

**Ours:** a static circle is a disc with full responsibility and a hard constraint (RVO2 only has
segments), a moving obstacle is a neighbor with full responsibility, and a robot whose only admissible
velocity is zero stops, even if rounding makes the linear program look infeasible.

### AVOCADO

[Martinez-Baselga et al., 2025](https://arxiv.org/abs/2407.00507), and the scripts of the
[official repository](https://github.com/dmartinezbaselga/AVOCADO) (`actors.py`, `experiments.py`),
with robots of 0.2 m at 1 m/s. File: [`src/avocado.py`](../src/avocado.py), YAML:
[`avocado.yaml`](../conf/methods/avocado.yaml).

The planner is the authors' library, unmodified, driven as in their `actors.py`: adaptive
responsibility, `v_pref` straight to the goal, static obstacles as polygons, and moving obstacles as
non-cooperative agents.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| `const_alpha` (above 1: adaptive; the default of the library, 0.5, is plain ORCA) | 100 | 100 | same | default |
| `a`, `b`, `c`, `d` | 0.3, 0, 0.7, 2 (Table I) | 0.3, 0, 0.7, 2 | same | default |
| `kappa`, `epsilon`, `delta` | 14.15, 3.22, 0.57 (Table I) | 14.15, 3.22, 0.57 | same | default |
| `neighbor_dist` (sensing range) | 2.5 m (paper and code) | 2.5 m | same | default |
| `max_neighbors` | 15 (code) | 14 | calibrated | `calibrated` |
| `time_horizon` | 2.5 s (code) | 1 s | calibrated | `calibrated` |
| `time_horizon_obst` | 2.5 s (code) | 1.5 s | calibrated | `calibrated` |
| `base_bias` (angular bias) | none | 0.15 rad | calibrated | `calibrated` |
| `noise_scale` (angular noise) | none | 0.02 rad, uniform, seeded by the episode | calibrated | `calibrated` |
| `max_noise` (velocity noise) | 5e-4 (`actors.py`), 1e-4 (`experiments.py`) | 5e-4 | same | default |
| Radius of the robots | 1.1 times the real one (code) | 1.1 times | same | `RADIUS_FACTOR` |
| Static circles | not used | circumscribed 16-sided polygons | ours | `CIRCLE_SIDES` (default) |

The authors tuned Table I with Bayesian optimization. The library adds `max_noise` with a generator
that cannot be seeded, so two runs of AVOCADO are not identical.

**Ours:** also one simulator per robot when there is communication noise or localization error, because
then each robot perceives a different world.

### S-ORCA

[Snape et al., 2010](https://gamma.cs.unc.edu/ORCA-DD/ORCA-DD.pdf) (ORCA-DD), tested on iRobot Create
robots with wheels of at most 0.5 m/s in both directions. File: [`src/sorca.py`](../src/sorca.py).

ORCA is applied to the *effective center*, `D` ahead of the axle, with an effective radius `r + D`. The
chosen velocity becomes wheel speeds through `u = M(θ)⁻¹ v`. The speed limit of the linear program is
the incircle of the attainable set, so the wheels never saturate.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| `D_scale` (`D / r`) | 1 | 1 | same | default |
| `wheel_base` (`L`) | 2 r | 2 r | same | default |
| Speed limit of the linear program | v_max / √2 | v_max / √2 (1.06 m/s) | same | code |
| `t_h`, `t_h_obst` | not given | 5 s (RVO2) | ours | default (`src/orca.py`) |
| `d_max`, `max_neighbors` | not given | 15 m, 10 (RVO2) | ours | default (`src/orca.py`) |
| `perturbation` | not given | 1e-4 m/s (RVO2) | ours | default (`src/orca.py`) |
| Reverse motion | yes | no | adapted | scenario |

The paper assumes wheels free in `[-v_max, v_max]`, that is, a robot that reverses and turns at up to
`v_max / r`. The robots of the benchmark do not reverse and turn at most at 1.5 rad/s: the commands
beyond that are clipped by the environment and count as
[kinematic violation](../src/bench/README.md#metrics).

**Ours:** the goal of the effective center is the point where it will be when the center of the robot is
at the goal (`goal + D (cos θ, sin θ)`).

### NH-ORCA

[Alonso-Mora et al., 2010](https://la.disneyresearch.com/wp-content/uploads/alonsomora10dars_paper1.pdf),
section 5: e-puck robots with a radius of 0.05 m, v_max = 0.13 m/s, and w_max = 4.96 rad/s. File:
[`src/nhorca.py`](../src/nhorca.py).

A differential robot follows a holonomic velocity with an error of at most `E`. ORCA is solved for discs
of radius `r + E`, with the solution restricted to the velocities the robot can follow, and the result
is mapped to `[v, w]` by equation 9. The implementation has the set of allowed velocities (Theorem 2),
its polygonal approximation `P_AHV,A` inside the linear program (Remark 2), the stepwise reduction of
`E` when discs would overlap (Remark 4), the 3-D program when both regions are infeasible, and `v_opt`
as the current holonomic velocity, which the robots communicate.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| `error_ratio` (`E / r`) | 0.2 (E = 0.01 m, r = 0.05 m) | 0.2 | same | default |
| `T_maneuver` | 0.35 s | 0.35 s | same | default |
| `t_h` | 7 s | 7 s | same | default |
| `t_h_obst` | not given | 7 s | ours | default |
| `d_max`, `max_neighbors` | not given | 15 m, 10 (RVO2) | ours | default (`src/orca.py`) |
| `wheel_base` | 0.0525 m | 0: independent limits of `v` and `w`, as in IR-Sim | adapted | default |
| `n_rays` (polygon of the allowed velocities) | not given | 65 | ours | default |
| `perturbation` | none; full symmetry is broken to the right side | 0 | same | default |
| Reverse motion | yes | no | adapted | scenario |

**Ours:** a robot without reverse has only the velocities it follows by turning in place in the backward
region, and `E` is also reduced near obstacles. With noise, the velocity of the others is the perceived
one.

### DD-AVOCADO

[Martinez-Baselga et al., 2026](https://doi.org/10.3390/robotics15040072), "Adaptive Optimal Collision
Avoidance of Dynamic Agents for Differential-Drive Robots". Simulations with a radius of 0.2 m,
v_max = 0.5 m/s, and w_max = 2.5 or 0.5 rad/s; hardware experiments with Turtlebot 2 (0.65 m/s, π rad/s,
wheels 0.23 m apart). File: [`src/ddavocado.py`](../src/ddavocado.py), YAML:
[`ddavocado.yaml`](../conf/methods/ddavocado.yaml).

**The authors published no code** (searched on 2026-11-29). `src/ddavocado.py` is built from the
article, over the AVOCADO library of the same authors, unmodified.

**How it works.** AVOCADO chooses a velocity in any direction, which a differential robot cannot execute
exactly: while it turns, it deviates from the requested path. DD-AVOCADO limits that deviation to
`error_max` and makes room for it:

1. *Before the episode.* For each holonomic velocity (in the robot frame), equation 11 gives the error of
   the controller that turns to its direction in `T` seconds. The velocities with an error of at most
   `error_max` form the admissible set `S_AHV`, and `P_AHV` is a rectangle inside it. With the robots of
   the benchmark it is [0, 1.78] m/s ahead by ±0.095 m/s to the sides: the robot can be fast only where
   it is pointing at.
2. *Cooperation.* At each step the library updates the opinion on each neighbor, exactly as in AVOCADO
   (equation 5): someone who does not change velocity receives less trust, and the robot takes a larger
   part of the avoidance.
3. *Half-planes.* Each neighbor becomes a half-plane of allowed velocities, with the share given by the
   opinion and the radius `r_r + r_i + 2 error_max` (equations 15 to 17).
4. *Choice.* The velocity closest to the preferred one that satisfies the half-planes and is inside
   `P_AHV`, rotated to the heading of the robot (equations 18 to 20). The preferred velocity points to the
   goal; in the benchmark it is deviated by the calibrated angle of AVOCADO.
5. *Command.* The controller of NH-ORCA turns it into `[v, w]` (equation 10): it turns and moves forward at
   the same time if the new heading is reachable in `T`; otherwise it turns in place.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| `error_max` | 0.1 m (hardware, section 5.4); 0.03 m in Fig. 2; not given for the simulations | 0.1 m | same (hardware) | default |
| `T_maneuver` | 0.35 s | 0.35 s | same | default |
| `const_alpha`, `a`, `b`, `c`, `d`, `kappa`, `epsilon`, `delta` | not given (the ones of AVOCADO) | Table I of AVOCADO | same (AVOCADO) | default |
| `neighbor_dist` | not given (AVOCADO: 2.5 m) | 2.5 m | same (AVOCADO) | default |
| `max_neighbors` | not given (AVOCADO: 15) | 14 | calibrated | `calibrated` of `avocado.yaml` |
| `time_horizon` | not given (AVOCADO: 2.5 s) | 1 s | calibrated | `calibrated` of `avocado.yaml` |
| `time_horizon_obst` | not given (AVOCADO: 2.5 s) | 1.5 s | calibrated | `calibrated` of `avocado.yaml` |
| `base_bias` (angular bias) | none | 0.15 rad | calibrated | `calibrated` of `avocado.yaml` |
| `noise_scale` (angular noise) | none | 0.02 rad, uniform, seeded by the episode | calibrated | `calibrated` of `avocado.yaml` |
| `max_noise` | not given (AVOCADO: 5e-4) | 5e-4 | same (AVOCADO) | default |
| `wheel_base` (`l_w`) | 0.23 m (hardware) | 0: independent limits of `v` and `w`, as in IR-Sim | adapted | default |
| Reverse motion | yes (`S_AHV` is symmetric in Fig. 2) | no | adapted | scenario |
| Time step | 0.05 s (hardware) | 0.1 s | adapted | scenario |
| Grid of `S_AHV` | 80 x 80 | 401 x 401 | adapted | `GRID_SIZE` (default) |
| Choice of the rectangle `P_AHV` | not given | the one of largest area | ours | code |
| Static obstacles | none in the experiments | polygons, as in AVOCADO | ours | code |

The calibration was made for AVOCADO and not redone for DD-AVOCADO: what differs between the two methods
is the treatment of the kinematics. S-ORCA and NH-ORCA keep the values of their authors, so part of a
difference between them and DD-AVOCADO comes from the calibration.

**What differs from the article.**

| Point | Article | Here | Why |
|---|---|---|---|
| Horizons and number of neighbors | not given | the calibrated ones of AVOCADO | The article gives none of them, and the AVOCADO of the benchmark uses these. |
| Preferred velocity | straight to the goal | deviated by the angle of the calibration (at most 0.15 rad, plus the noise) | Decision of the benchmark, the same as in AVOCADO. |
| Solver | "quadratic program" | the linear programs of the AVOCADO library | It is the same problem (closest velocity under linear constraints and a speed disc), solved by the authors' algorithm. The library does not accept extra constraints, so its half-planes are read (`getAgentORCALine`) and the program is solved again with the four sides of `P_AHV` first (`src/orca.py`). Without the rectangle, the result is the one of the library (tested). |
| No solution | not discussed | the half-planes of the robots are relaxed; `P_AHV` and the static obstacles, never | It is what the library does with its obstacles. |
| Velocity in the half-planes | the preferred one, `v_pref` (equations 16 and 17) | the current one | The library uses the current velocity, and so does the AVOCADO of the benchmark. |
| Current velocity | not discussed | the measured one, of the robot and of the others | There is no communication in the method. (NH-ORCA uses the planned holonomic velocities, which its robots communicate.) |
| Robot without reverse | not considered | the backward half of `S_AHV` only has what is followed by turning in place, as in NH-ORCA | The largest rectangle then has no backward part: a goal behind is reached by turning in place through the lateral velocities. |
| Grid | 80 x 80 | 401 x 401 | With 1.5 m/s, a cell of an 80 x 80 grid would be 0.045 m/s, half of the rectangle to each side. |
| `error_max` near other robots | fixed | fixed | The reduction of `E` when discs overlap (Remark 4 of NH-ORCA) is not part of DD-AVOCADO. Two robots closer than `r_r + r_i + 2 error_max` are already in "collision" for the library, which makes them separate in one step. |
| Static obstacles | none | radius `r_r + error_max` | The obstacle has no tracking error, so the enlargement is applied once. |

**Two details of the article.** The caption of Fig. 2 says v_max = 0.15 m/s, but the set drawn is the one
of 0.13 m/s (the e-puck of NH-ORCA): with 0.13 the border read in the figure has the error of 0.03 m within
1 mm, and with 0.15 it does not (tested). And equation 10 saturates `v` at `v_max` in the region A2, while
equation 11 uses `v_max,w`; with independent limits both are equal.

**Check against the article.** In a circle with 10 cooperative agents and random goals (scenario E5 of the
article, 0.5 m/s and 2.5 rad/s), all of them arrive without collisions, using part of the slack
`2 error_max`, as in Table 2. With 20 cooperative agents (E1 and E3) there are no collisions either; with
half of them blind (E2 and E4), 7.5% and 11.7% of the robots collide, against collision rates of 2.4% and
25.6% in the article, whose metric and circle are not fully specified (12 runs of each, in a circle with a
radius of 1.5 m, with `error_max = 0.03` m and the values of the authors, without the calibration).

### DWA

[Fox, Burgard, and Thrun, 1997](https://www.ri.cmu.edu/pub_files/pub1/fox_dieter_1997_1/fox_dieter_1997_1.pdf):
one robot (RHINO, at most 0.95 m/s) among obstacles seen by its sensors. File: [`src/dwa.py`](../src/dwa.py).

Circular trajectories, restricted to the admissible velocities (the robot can stop before the obstacle on
that curvature) and to the dynamic window. The chosen one maximizes the smoothed sum of heading, clearance,
and velocity. The heading is the one the robot would have after braking, so it slows down near the goal.
Section 5.3 is also implemented: rotate-away mode and speed-dependent side clearance.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| `alpha` (heading) | 0.8 (section 5.4) | 0.8 | same | default |
| `beta` (clearance) | 0.1 | 0.1 | same | default |
| `gamma` (velocity) | 0.1 | 0.1 | same | default |
| `acceleration` | 0.5 m/s² | 0.5 m/s² | same | default |
| `angular_acceleration` | 60°/s² | 60°/s² | same | default |
| Time interval | 0.25 s | 0.1 s | adapted | scenario |
| `obstacle_range` (clearance of a free curvature) | "a large constant" | 3 m | ours | default |
| `side_clearance` (margin per unit of speed) | grows linearly with the speed; not given | 0.2 s | ours | default |
| `dist` in Eq. 14 (admissible velocities) | `dist` | `dist - v dt`: discounts what the robot travels in the next interval | ours | code |
| `n_linear`, `n_angular` (grid of velocities) | not given | 16, 31 | ours | default |
| `goal_tolerance` | not given | 0.2 m | ours | CLI |
| Motion of the other robots | not predicted | not predicted | same | code |

`obstacle_range` and `side_clearance` were chosen on the authors' own experiments, outside the scenarios of
the benchmark: with the limits of RHINO, the implementation averages 0.80 and 0.59 m/s in the experiments of
Figs. 21 and 22, against 0.72 and 0.65 m/s in the paper.

Only forward motion is planned: a negative `v_min` is an error (`v_min` is 0 in every scenario of the
method). The paper recommends a smaller `alpha` in wide and populated environments; the benchmark keeps the
value of the experiments.

### Heter-CA

[Chen et al., 2024](https://doi.org/10.1109/TMC.2023.3279906). Three robots in Gazebo: Burger, Waffle, and
PolyCar, with radii of 0.105, 0.220, and 0.230 m, up to 0.45, 0.50, and 0.45 m/s, and up to 2.84, 1.82, and
1.85 rad/s. File: [`src/heterca.py`](../src/heterca.py).

**The authors published no code** (searched on 2026-11-29). `src/heterca.py` is written from the article.

**How it works.** There is no optimization: each robot picks one thing to avoid and applies a proportional
law. At each step (Algorithm 1):

1. *Final mode.* If the goal is closer than `d_max`, the robot goes straight to it and **ignores everything
   else**. The speed decreases with the distance and the angular velocity is the angle to the goal
   (equation 1).
2. *Robots* (Algorithm 2). They communicate position, heading, speed, and radius. A robot in the field of
   view (220° and 1.2 m) is dangerous if both occupy the crossing of their paths at the same time (equations
   5 and 6) or, when the headings are parallel, if the lateral distance is below the sum of the radii
   (equation 8). The radii grow with the localization error (equation 7).
3. *Obstacles* (Algorithm 3). The LiDAR readings within 1.2 m are grouped; four beams without a reading
   separate two groups. Each group has a distance (mean of the readings), an angle (mean of the beams), and a
   size (distance times the tangent of half of its angular width).
4. *Navigation mode.* Without any of them, the robot goes to the goal (equation 1).
5. *Avoidance mode* (Algorithm 4). The nearest robot and the nearest obstacle are compared. The obstacle is
   the one avoided if it is nearer and its angle differs from the one of the robot by more than `theta_thr`
   (otherwise the reading is the robot itself). With `K = (r_obs + r) / d_obs`, the speed becomes
   `(1 - K) v_pref` (equation 13), null at contact. From a robot, it always turns **right**, with
   `w = K / λ (θ_obs - δ)`, until the robot is at its left (equation 14). From an obstacle, it turns to the
   side that needs the smaller turn, with `w = K (θ_obs ± δ)` (equation 15).

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| `fov_angle` (`2 θ_fov`) | 220° | 220° | same | default |
| `fov_depth` (`d_fov`) | 1.2 m | 1.2 m | same | default |
| LiDAR | 3.5 m, 1° per beam (LDS-01) | 3.5 m, 1° per beam: 221 beams in the field of view | same | default (`LIDAR_RANGE`, `LIDAR_STEP`) |
| `n_sep` | 4 | 4 | same | default |
| `delta` (`δ`) | π/2 | π/2 | same | default |
| `position_error` (upper bound of `ε_p`) | 0.4 mm (real robots); not given in simulation | 0.4 mm | same | default |
| `range_error` (lower bound of `ε_l`) | -10 mm (real robots) | -10 mm | same | default |
| `v_max`, `w_max` | one pair per robot | the ones of each robot | same | scenario (`v_max_per_robot`, `w_max_per_robot`) |
| `rightmost` | Algorithm 4: nearest; text of section IV-C: right-most | nearest | same (Algorithm 4) | default |
| `ignore_robots` | Algorithm 3 uses every reading | no | same (Algorithm 3) | default |
| Communication range | 10 m | unlimited; the field of view (1.2 m) is always smaller | adapted | code |
| Time step | 0.5 ms | 0.1 s | adapted | scenario |
| LiDAR geometry | Gazebo | cast over the true geometry, with the noise of the scenario (`src/lidar.py`) | adapted | code |
| `responsibility` (`λ`) | no formula; "sums to one for a pair of robots" | 0.5 | ours | default |
| `d_max` | not given | `v_max / min(π/2, w_max)`: 1 m | ours | default (computed when `None`) |
| `ε_g` | not given | half of the goal tolerance: 0.1 m | ours | code |
| `angle_threshold` (`θ_thr`) | not given | 10° | ours | default |
| `parallel_tolerance` | exact equality | 1° | ours | default |

Where the values that are ours come from:

- `λ`: the article says that it is "determined by the difference between its preferred velocity and current
  velocity", without a formula, "inspired from" Wang and Cavallaro (ICASSP 2018), whose text is not open. The
  [code of those authors](https://github.com/yiming107/aorca) (2017) uses another rule. 0.5 is the equal
  share, and the sum for the pair is one.
- `d_max`: the smallest value with which equation 38 holds, that is, with which the robot turns tightly enough
  to reach the goal. It is computed for each robot. A larger one would make the robot blind for longer (step 1).
- `ε_g`: with equation 1 the speed vanishes at `ε_g` and the robot only approaches it asymptotically, so it
  cannot be equal to the tolerance with which the arrival is measured.
- `θ_thr`: half of the angle under which a robot of 0.2 m is seen at 1.2 m (9.6°).

**What differs from the article.** The text has typing errors and leaves cases undefined, so a literal
transcription does not run. Each point:

| Point | Article | Here | Why |
|---|---|---|---|
| Angle to the goal (equation 1) | `arctan((x_g - x) / (y_g - y))` | `atan2(y_g - y, x_g - x)` | x and y are swapped, and `arctan` loses the quadrant. |
| Angle to the obstacle (equation 2) | `arctan` | `atan2`, wrapped to ±180° | Same. |
| Opposite headings | `θ_a = -θ_b` | `θ_a = θ_b + π` | With `-θ_b` the headings are only opposite at ±90°; Fig. 3(b) shows opposite ones. |
| Parallel headings | equality | within 1° | With real numbers the equality never holds. |
| Lateral distance (equation 8) | `d sin θ_obs` | its absolute value | Without it, everything at the right of the robot would be dangerous. |
| Distance to the crossing (equation 4) | `dist`, always positive | positive ahead, negative behind | With `dist`, a crossing that was already passed counts as a future one. Tested: the condition never misses a real collision at constant velocity. |
| Speed zero (equation 5) | division by zero | a still robot is on the crossing forever or never | It is the limit of the equation. |
| Sign of the turn (equations 14 and 15) | `θ_obs + δ`, positive clockwise | `θ_obs - δ`, positive counter-clockwise | Same motion in the usual convention: to the right, as in Definition IV.1 and Fig. 5(a). |
| Field of view in Algorithm 2 | input of the algorithm, not used in its lines | only robots with the center inside it | Sections III-C and IV-C, Fig. 2, and equation 37. |
| Last group of Algorithm 3 | lost (a group is only closed by a separation) | kept | An obstacle cut by the edge of the field of view would not exist. |
| Angle of an obstacle (equation 11) | mean of `k l_lid`, with `k` the index of the beam counted from the edge of the field of view | mean of the angles of the beams, measured from the heading | `θ_obs` is "the angle between robot orientation and obstacles" (Fig. 4), and equations 14 and 15 measure it from the heading. |
| Robots in the LiDAR | every reading is an obstacle | every reading is an obstacle | Kept as written, although O is called "static obstacles": a robot that is not predicted to collide is avoided as a static one. `ignore_robots` discards those readings. |
| Limits of `[v, w]` | constraint of the problem | the command is clipped by the method | "Within the motion constraints." |
| Moving obstacles | declared limitation | only seen by the LiDAR, as still | They do not communicate. |
| `position_error` with noise | known bound | 0.4 mm also in the `_low`, `_medium`, and `_high` scenarios | The authors' value is kept; the method does not know the noise of the benchmark. |
| Radii | circumscribed | the same, times the radius factor 1.1 | Common to all the planners. |

**Check against the article.** The experiments of Table II without obstacles were repeated with the robots of
the article (6 episodes, limit of 90 s, time step of 0.05 s, radius factor of 1.0, and starts displaced by at
most 5 cm in each axis). Success, time, distance, and speed of the robots that arrived:

| Scenario | Article | As written (benchmark) | With `ignore_robots` |
|---|---|---|---|
| Circle, 6 robots | 100%, 19.6 s, 6.46 m, 0.330 m/s | 100%, 24.2 s, 7.68 m, 0.317 m/s | 100%, 14.9 s, 6.29 m, 0.423 m/s |
| Circle, 12 robots | 93.3%, 36.8 s, 12.18 m, 0.331 m/s | 86.1%, 39.4 s, 14.06 m, 0.357 m/s | 100%, 26.3 s, 11.01 m, 0.419 m/s |
| Group swap, 6 robots | 93.3%, 10.3 s, 3.27 m, 0.317 m/s | 63.9%, 24.9 s, 7.72 m, 0.310 m/s | 33.3%, 7.1 s, 2.93 m, 0.412 m/s |

**The group swap is not reproduced**: no combination of the open points reaches the 93.3% of the article (40
were tested: crossings behind the robot, current or preferred speed, tolerance of the parallel case, three laws
for `λ`, and LiDAR with or without robots; the best one reaches 83%). It probably depends on details that are
not published.

**The guarantees do not cover the benchmark, nor all the experiments of the article.** The sufficient condition
between two equal robots face to face (equation 26) is `v_pref ≤ (r_1 + r_2) π/4`. It gives 0.16 m/s for two
Burgers, 0.35 for two Waffles, and 0.36 for two PolyCars, below the 0.45 to 0.50 m/s of the simulations, and
0.31 m/s for two robots of 0.2 m of the benchmark, which move at 1.5. The condition for obstacles (equation 36)
is `v_pref ≤ (r_obs + r) π/2` with the obstacle straight ahead: 0.63 m/s for an obstacle of 0.2 m. This is our
analysis.

## Learned Policies

RL-RVO and HPSTN run with the networks and the weights of their authors, without retraining. Hybrid-RL does
not: its authors published neither.

### RL-RVO

[Han et al., 2022](https://doi.org/10.1109/LRA.2022.3161699), and
[rl_rvo_nav](https://github.com/hanruihua/rl_rvo_nav). File:
[`src/nn/rlrvo/rl_rvo_policy.py`](../src/nn/rlrvo/rl_rvo_policy.py) (`RLRVOConfig`), YAML:
[`rlrvo.yaml`](../conf/methods/rlrvo.yaml). Usage: [guide](../src/nn/rlrvo/README.md).

The checkpoint runs as in the `post_train.py` of the authors, with the world of their test script
(`test_world.yaml`): at most five neighbors within 4 m, own radius inflated by 0.2 m, increments added to the
current velocity, and the original conversion to `[v, w]`. The observation is a port of `rvo_inter.py`: robots
are reciprocal records, circles are plain ones, and the edges of polygons are line records clipped to the
region, as the line obstacles of the authors.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| Checkpoint | `pre_train_check_point_1000.pt` | the same weights (`pre_train.pt`) | same | checkpoint |
| `neighbor_region` (sensing range) | 4 m | 4 m | same | default |
| `max_neighbors` | 5 | 5 | same | default |
| `radius_margin` | 0.1 m in training (R_c = 0.3 m, Table I), 0.2 m in the test | 0.2 m | same (test) | default |
| Maximum speed | 1.5 m/s, 1.5 rad/s | 1.5 m/s, 1.5 rad/s | same | default (`v_max`), scenario (`w`) |
| `ctime_threshold` | 5 s for discs, 1 s for lines | 5 s, 1 s | same | default |
| `mu` (`acceler_vel`) | 1 | 1 | same | default |
| `guarantee_time` (conversion to `[v, w]`) | 0.2 s | 0.2 s | same | default |
| Goal threshold | 0.2 m | 0.2 m | same | CLI |
| Time step | 0.1 s | 0.1 s | same | scenario |
| Velocity in the collision time | the current one (paper, section III); the last action (code) | the current one | same (paper) | code |
| Radius of the robots | 0.2 m | the one of the scenario (rectangles: bounding radius) | adapted | scenario |
| `std_factor` | 1e-5 | mean of the policy, without sampling | adapted | default |
| Polygonal obstacles | not observed: only circles and lines | each edge is a line | ours | code |
| Limit of `w` | only `w > w_max` (code) | both sides | ours | code |

### HPSTN

[Zhou et al., 2026](https://doi.org/10.1109/TASE.2026.3702740), and [ZCBao/hpstn](https://github.com/ZCBao/hpstn),
checkpoint `O_HPSTN` and its `config.yaml`. File: [`src/nn/hpstn/hpstn_policy.py`](../src/nn/hpstn/hpstn_policy.py)
and [`hpstn_observation.py`](../src/nn/hpstn/hpstn_observation.py), YAML: [`hpstn.yaml`](../conf/methods/hpstn.yaml).
Usage and training: [guide](../src/nn/hpstn/README.md).

Network, observation, and conversion of the actions of the authors. The obstacles come from the LiDAR and the
other robots from the communication, in three frames of history. Rectangular robots are observed as polygons,
as in the environment of the authors, although the checkpoints were trained with circular robots only. Robots
that arrived or collided receive a zero command. The geometry of the observation is the code of the authors,
compiled by Numba: only its speed changes.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| LiDAR | 180° and 5 m | 180°, 5 m, and 180 beams | same | default |
| History | 3 frames | 3 frames | same | default |
| `observation_radius` | 5 m | 5 m | same | checkpoint |
| `max_obstacles`, `max_neighbors` | 5, 5 | 5, 5 | same | checkpoint |
| Time step | 0.1 s | 0.1 s | same | scenario |
| Stop radius at the goal | 0.1 m | 0.1 m | same | default |
| Robots | circles of 0.2 m, at 1.5 m/s and 1.5 rad/s (training) | the ones of the scenario; rectangles as polygons | adapted | scenario |

A sensor of the YAML that is not the one of the training is an error; without a sensor, the adapter adds one
without noise.

### Hybrid-RL

[Fan, Long, Liu, and Pan, 2020](https://doi.org/10.1177/0278364920916531), "Distributed multi-robot collision
avoidance via deep reinforcement learning for navigation in complex scenarios", IJRR 39(7). What was read is the
preprint of the same work ([arXiv:1808.03841](https://arxiv.org/abs/1808.03841)); the text of the journal is not
open. It continues the policy of [Long et al., 2018](https://arxiv.org/abs/1709.10082), from the same group.
File: [`src/nn/hybridrl/hybrid_rl_policy.py`](../src/nn/hybridrl/hybrid_rl_policy.py) (`HybridRLConfig`), YAML:
[`hybridrl.yaml`](../conf/methods/hybridrl.yaml).

**The authors published neither code nor weights** (searched on 2026-11-29: the article, the project page, and
GitHub). The network and the `stage2` weights are the ones of
[rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance) (Tianyu Liu), a third-party
implementation of Long et al.: its README says "I am not the author of the paper and not in their group
either". The hybrid control is built from the article.

**How it works.** The network maps the last three LiDAR scans, the goal, and the current velocity to `[v, w]`,
without communication. It avoids collisions well, but it cannot stop and "may wander around its goal rather
than directly moving toward the goal, even though the robot is already in the close proximity of the target"
(section 4.4). At each step the hybrid control (Algorithm 2) chooses, from the nearest reading `min o_z` and the
distance to the goal `o_g`:

1. *PID*, if `min o_z > o_g` (the goal is nearer than any obstacle: the robot can go straight to it) or, in open
   space, if `min o_z > r_safe`.
2. *Safe policy*, if `min o_z ≤ r_risk`: the network with the scan divided by `p_scale` and the output limited to
   `v_max`; if the robot is faster than that, it stops (Algorithm 3).
3. *Network*, in all the other cases.

| Parameter | Authors | Benchmark | Status | Set in |
|---|---|---|---|---|
| LiDAR beams and field of view | 512, 180° | 512, 180° | same | default |
| LiDAR range | 4 m (article), 6 m (implementation of the weights) | 6 m | same (implementation) | default |
| Scans | 3 consecutive, one per step | 3 consecutive, one per step (0.1 s) | same | default |
| Goal given to the network | polar, normalized (article); Cartesian, in meters (implementation) | Cartesian, in meters | same (implementation) | code |
| Action | sampled in training; mean in the test of the implementation (`circle_test.py`) | mean of the policy | same (implementation) | code |
| Limits of `v` and `w` | [0, 1] m/s, [-1, 1] rad/s | [0, 1] m/s, [-1, 1] rad/s | same | default |
| PID near the goal | `min o_z > o_g` | `min o_z > o_g` | same | code |
| `p_scale`, `v_max` of the safe policy (`v_safe`) | 1.25, 0.5 | 1.25, 0.5 m/s | same | `parameters` |
| `r_safe` (PID in open space) | 0.1 (Table 2) | 0.8 m, from the surface of the robot | adapted (exchanged) | `parameters` |
| `r_risk` (safe policy) | 0.8 (Table 2) | 0.1 m, from the surface of the robot | adapted (exchanged) | `parameters` |
| Goal radius | 0.1 (equation 5); 0.5 m (implementation) | 0.2 m, the tolerance of every method | adapted | CLI |
| Stop at the goal | not given; `v = 0` (`circle_test.py`) | `v = w = 0` | adapted | code |
| Robot | disc of 0.12 m (article), 0.44 m by 0.38 m (implementation) | the ones of the scenario | adapted | scenario |
| Law and gains of the PID (`k_v`, `k_w`) | not given | `v = 1.5 d cos α`, `w = 2.5 α`, saturated; turns in place with the goal behind | ours | default |

**What differs from the article.**

| Point | Article | Here | Why |
|---|---|---|---|
| Network | trained by the authors (disc of 0.12 m, 4 m of range, normalized inputs) | weights of a third party | The authors published none. The inputs follow the code the weights come from. |
| Law of the PID | "provides an almost optimal solution to move the robot toward its target" | proportional | The article gives neither law nor gains. Integral and derivative terms are not needed: the velocity command is followed without error. |
| `r_safe` and `r_risk` | 0.1 and 0.8 | 0.8 and 0.1 | As printed, the network is never chosen: any reading above 0.1 goes to the PID and the rest is below 0.8. The text ("neither too small nor too large") and Figs. 7, 8, 11, and 12, where the network drives, require `r_risk < r_safe`. We take the two values as exchanged in the table. |
| Distance to the obstacles in `r_safe` and `r_risk` | the reading of a scanner at the front of the robot | the reading minus the radius of the robot | The scanner here is at the center. The comparison with the distance to the goal has no correction: both are measured from the same point. |
| LiDAR | Stage | cast over the true geometry of obstacles and robots, with the noise of the YAML (`src/lidar.py`) | It is the simulator of the benchmark. |

To run only the network (the "RL policy" of the article), add `hybrid: false` to the `parameters` of the YAML.
`r_safe: null` and `r_risk: null` turn off the PID in open space and the safe policy.

## Known Limitations

They follow from how each method works, and the benchmark does not correct them with parameters.

- **No global path.** No method plans a path: the geometric planners aim straight at the goal, so a robot pushed
  away from a door can stop against the wall.
- **Deadlocks.** ORCA and NH-ORCA do not guarantee that the goal is reached (Remark 5 of the NH-ORCA paper). The
  methods that enlarge the discs (S-ORCA, NH-ORCA, and DD-AVOCADO) need more free space.
- **Noise and margin.** The radius factor 1.1 adds 0.02 m to a robot of 0.2 m, less than the communication noise
  of `_medium` and `_high`. NH-ORCA (`E`) and DD-AVOCADO (`error_max`) have a larger margin, made for the
  tracking error.
- **S-ORCA** assumes wheels that turn backward, and the robots of the benchmark do not reverse: part of its
  commands is outside their limits.
- **DWA** was made for one robot. It takes the others as still obstacles, so two robots face to face start to
  brake too late.
- **Heter-CA** has a fixed point: an obstacle exactly at the side gives `w = 0`, and with `r_obs + r ≥ d_obs` it
  also gives `v = 0` (equation 13), so the robot stays there. The size of an obstacle comes from its angular
  width (equation 12), so a wall looks like a very large one.
- **RL-RVO** was trained only in circles of robots, without obstacles.
- **Hybrid-RL**: the network was trained to arrive within 0.5 m of the goal and does not stop there. The PID does
  the arrival.
