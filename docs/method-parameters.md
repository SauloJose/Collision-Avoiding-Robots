# Configured Parameters of the Methods

Every value each method runs with in [HeDCA-Bench](../README.md), next to the authors' value, and
whether it is the authors' value or one adjusted for the benchmark. This is a summary in tables: the reasons
behind each value and the measured effect of each choice are in [`conf/README.md`](../conf/README.md),
under the section with the same name as the method.

The values were checked against the code and the YAMLs of [`conf/methods/`](../conf/methods/README.md)
on 2026-12-03. If they ever disagree, the code and the YAMLs are right.

- [How to Read the Tables](#how-to-read-the-tables)
- [What Was Adjusted, by Method](#what-was-adjusted-by-method)
- [Common Settings](#common-settings)
- Geometric planners: [VO](#vo), [RVO](#rvo), [ORCA](#orca), [AVOCADO](#avocado),
  [S-ORCA](#s-orca), [NH-ORCA](#nh-orca), [DD-AVOCADO](#dd-avocado), [DWA](#dwa),
  [Heter-CA](#heter-ca)
- Learned policies: [RL-RVO](#rl-rvo), [HPSTN](#hpstn), [Hybrid-RL](#hybrid-rl)

## How to Read the Tables

**Status:** where the benchmark value comes from.

| Status | Authors' value? | Meaning |
|---|---|---|
| same | yes | The authors' value, unchanged. A source in parentheses says which one, when the authors give more than one (paper, code, hardware). |
| calibrated | no, adjusted by us | Calibrated in the circular scenarios. It either replaces the authors' value or adds something the original method does not have (the angular bias and noise). Only ORCA, AVOCADO, and DD-AVOCADO have calibrated values. |
| adapted | yes, converted | The authors' value, converted to the robots or to the simulator of the benchmark. |
| ours | no, chosen by us | The authors give no value, or the benchmark requires a choice. |

**Authors:** "not given" means the text does not state the value; "none" means the method does not
have the parameter.

**Set in:** where to change the value.

| Set in | Where |
|---|---|
| `calibrated` | `calibrated` table of `conf/methods/<method>.yaml` |
| `parameters` | `parameters` table of `conf/methods/<method>.yaml` |
| scenario | YAMLs of `environments/benchmark/` (limits, sizes, time step), passed to the method by the `scenario` field of its YAML |
| CLI | command line of `python -m src.bench.benchmark` |
| default | default of the constructor or of the module constant, in the file of the method |
| code | fixed in the code of the method, not a parameter |
| checkpoint | the checkpoint of a learned method and its configuration |

## What Was Adjusted, by Method

Only the parameters that are not the authors' value unchanged. The rest of each table is `same`.

| Method | Calibrated by us | Adapted | Ours (no value from the authors) |
|---|---|---|---|
| VO | | `a_max` | `t_h`, `mv_angle`, `n_speeds`, `n_angles` |
| RVO | | time step | `goal_tolerance` |
| ORCA | `t_h`, `t_h_obst`, `d_max`, `base_bias`, `noise_scale` | | |
| AVOCADO | `max_neighbors`, `time_horizon`, `time_horizon_obst`, `base_bias`, `noise_scale` | | static circles as polygons |
| S-ORCA | | reverse motion | `t_h`, `t_h_obst`, `d_max`, `max_neighbors`, `perturbation` |
| NH-ORCA | | `wheel_base`, reverse motion | `t_h_obst`, `d_max`, `max_neighbors`, `n_rays` |
| DD-AVOCADO | the same five as AVOCADO | `wheel_base`, reverse motion, time step, grid of `S_AHV` | choice of the rectangle, static obstacles |
| DWA | | time interval | `obstacle_range`, `side_clearance`, `n_linear`, `n_angular`, `goal_tolerance` |
| Heter-CA | | communication range, time step, LiDAR geometry | `responsibility`, `d_max`, `ε_g`, `angle_threshold`, `parallel_tolerance` |
| RL-RVO | | radius of the robots, `std_factor` | polygons as edges, limit of `w` on both sides |
| HPSTN | | robots | |
| Hybrid-RL | | `r_safe` and `r_risk` (exchanged), goal radius, stop at the goal, robots | law and gains of the PID |

The network of Hybrid-RL is not the authors': they published no weights, and the benchmark uses the
ones of a third-party implementation ([details](#hybrid-rl)). RL-RVO and HPSTN use the authors' weights.

## Common Settings

Equal for every method.

| Setting | Value | Set in |
|---|---|---|
| Time step | 0.1 s (10 Hz) | scenario; CLI (`--steptime`, in ms) replaces it in every scenario of a run |
| Circular robots | radius 0.2 m | scenario |
| Rectangular robots | 0.65 m by 0.4 m; the geometric planners see the bounding disc (0.38 m) | scenario |
| Speed limits, omnidirectional robots | 1.5 m/s in each axis | scenario |
| Speed limits, differential robots | `v` in [0, 1.5] m/s, `w` in [-1.5, 1.5] rad/s | scenario |
| Acceleration limits | none | scenario |
| Episode length | 500 steps (50 s with the step of 0.1 s) | CLI (`--max-steps`) |
| Goal tolerance | 0.2 m | CLI (`--goal-tolerance`) |
| Start displacement | at most 0.05 m, from the episode seed, equal for every method | CLI (`--start-jitter`) |
| Radius factor of the geometric planners | 1.1, the value of AVOCADO's authors for their method and their ORCA baseline | `RADIUS_FACTOR` in [`src/adapter.py`](../src/adapter.py); CLI (`--radius-factor`) in a run |
| Communication noise | standard deviation of 0.02, 0.05, and 0.10 m in `_low`, `_medium`, and `_high` | [`src/bench/perception.py`](../src/bench/perception.py) |
| Localization error (own position) | standard deviation of 0.02, 0.05, and 0.10 m in `_low`, `_medium`, and `_high` | [`src/bench/perception.py`](../src/bench/perception.py) |
| LiDAR noise | standard deviation of 0.01, 0.05, and 0.15 m in `_low`, `_medium`, and `_high` | scenario (scenario 5) |
| Onboard converter of mixed teams | control point 0.1 m ahead of the axle | `LOOKAHEAD` in [`src/onboard_converter.py`](../src/onboard_converter.py) |

## Geometric Planners

### VO

Fiorini and Shiller, 1998. The full text is not openly available, so the authors' numeric values
could not be checked. File: [`src/vo.py`](../src/vo.py). [Why](../conf/README.md#vo).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| `heuristic` | MV | TG or MV | same | default |
| `t_h` (imminent collision horizon) | 5 s | exists; value not checked | ours | default |
| `mv_angle` | 90° | "within some angle"; value not checked | ours | default |
| `n_speeds`, `n_angles` (grid of velocities) | 15, 181 | value not checked | ours | default |
| `a_max` | none (the robots have no limit) | part of the method | adapted | default |
| `d_max` | unlimited | none | same | default |

### RVO

van den Berg, Lin, and Manocha, 2008, and the RVO Library 1.1.1. File:
[`src/rvo.py`](../src/rvo.py). [Why](../conf/README.md#rvo).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| `n_samples` | 250 | 250 (paper and library) | same | default |
| `safety_factor` (`w`) | 7.5 | 7.5 (library); not given in the paper | same | default |
| `d_max` | 15 m | 15 m (library); 8 agent radii (paper, Circle) | same (library) | default |
| `max_neighbors` | 10 | 10 (library) | same | default |
| Time step | 0.1 s | 0.25 s (paper) | adapted | scenario |
| `goal_tolerance` (null preferred velocity) | 0.2 m | "close to the goal" | ours | CLI |
| Static obstacles | penalized as any object | penalized as any object (paper); only when too late to brake (library) | same (paper) | code |

### ORCA

van den Berg et al., 2011. The paper gives no values; the authors' ones are in the examples of RVO2
(`Blocks`, `Roadmap`, `Circle`). File: [`src/orca.py`](../src/orca.py), YAML:
[`orca.yaml`](../conf/methods/orca.yaml). [Why](../conf/README.md#orca).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| `t_h` | 1 s | 5 s (`Blocks`, `Roadmap`), 10 s (`Circle`) | calibrated | `calibrated` |
| `t_h_obst` | 1 s | 5 s (`Blocks`, `Roadmap`), 10 s (`Circle`) | calibrated | `calibrated` |
| `d_max` | 3 m | 15 m | calibrated | `calibrated` |
| `max_neighbors` | 10 | 10 | same | `calibrated` |
| `base_bias` (angular bias) | 0.10 rad | none | calibrated | `calibrated` |
| `noise_scale` (angular noise) | 0.02 rad | none | calibrated | `calibrated` |
| `perturbation` | 1e-4 m/s | 1e-4 m/s (`Blocks`) | same | default |

Without the `calibrated` table, the class defaults are the authors' values (5 s, 5 s, 15 m, 10, no
bias, no noise).

### AVOCADO

Martinez-Baselga et al., 2025, and the scripts of the official repository. File:
[`src/avocado.py`](../src/avocado.py), YAML: [`avocado.yaml`](../conf/methods/avocado.yaml).
[Why](../conf/README.md#avocado).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| `const_alpha` (above 1: adaptive) | 100 | 100 | same | default |
| `a`, `b`, `c`, `d` | 0.3, 0, 0.7, 2 | 0.3, 0, 0.7, 2 (Table I) | same | default |
| `kappa`, `epsilon`, `delta` | 14.15, 3.22, 0.57 | 14.15, 3.22, 0.57 (Table I) | same | default |
| `neighbor_dist` (sensing range) | 2.5 m | 2.5 m (paper and code) | same | default |
| `max_neighbors` | 14 | 15 (code) | calibrated | `calibrated` |
| `time_horizon` | 1 s | 2.5 s (code) | calibrated | `calibrated` |
| `time_horizon_obst` | 1.5 s | 2.5 s (code) | calibrated | `calibrated` |
| `base_bias` (angular bias) | 0.15 rad | none | calibrated | `calibrated` |
| `noise_scale` (angular noise) | 0.02 rad, uniform, seeded by the episode | none | calibrated | `calibrated` |
| `max_noise` (velocity noise) | 5e-4 | 5e-4 (`actors.py`), 1e-4 (`experiments.py`) | same | default |
| Radius of the robots | 1.1 times the real one | 1.1 times (code) | same | `RADIUS_FACTOR` |
| Static circles | circumscribed 16-sided polygons | not used | ours | `CIRCLE_SIDES` (default) |

### S-ORCA

Snape et al., 2010 (ORCA-DD). It inherits the defaults of ORCA, without its calibration. File:
[`src/sorca.py`](../src/sorca.py). [Why](../conf/README.md#s-orca).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| `D_scale` (`D / r`) | 1 | 1 | same | default |
| `wheel_base` (`L`) | 2 r | 2 r | same | default |
| Speed limit of the linear program | v_max / √2 (1.06 m/s) | v_max / √2 | same | code |
| `t_h`, `t_h_obst` | 5 s (RVO2) | not given | ours | default (`src/orca.py`) |
| `d_max`, `max_neighbors` | 15 m, 10 (RVO2) | not given | ours | default (`src/orca.py`) |
| `perturbation` | 1e-4 m/s (RVO2) | not given | ours | default (`src/orca.py`) |
| Reverse motion | no; the clipped commands count as kinematic violation | yes | adapted | scenario |

### NH-ORCA

Alonso-Mora et al., 2010, section 5 (e-puck robots). It inherits the defaults of ORCA, without its
calibration. File: [`src/nhorca.py`](../src/nhorca.py). [Why](../conf/README.md#nh-orca).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| `error_ratio` (`E / r`) | 0.2 | 0.2 (E = 0.01 m, r = 0.05 m) | same | default |
| `T_maneuver` | 0.35 s | 0.35 s | same | default |
| `t_h` | 7 s | 7 s | same | default |
| `t_h_obst` | 7 s | not given | ours | default |
| `d_max`, `max_neighbors` | 15 m, 10 (RVO2) | not given | ours | default (`src/orca.py`) |
| `wheel_base` | 0: independent limits of `v` and `w`, as in IR-Sim | 0.0525 m | adapted | default |
| `n_rays` (polygon of the allowed velocities) | 65 | not given | ours | default |
| `perturbation` | 0 | none; symmetry broken to the right side | same | default |
| Reverse motion | no | yes | adapted | scenario |

### DD-AVOCADO

Martinez-Baselga et al., 2026. The authors published no code. It uses the calibrated table of
AVOCADO (`calibrated: avocado` in its YAML). File: [`src/ddavocado.py`](../src/ddavocado.py), YAML:
[`ddavocado.yaml`](../conf/methods/ddavocado.yaml). [Why](../conf/README.md#dd-avocado).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| `error_max` | 0.1 m | 0.1 m (hardware); 0.03 m in Fig. 2; not given in the simulations | same (hardware) | default |
| `T_maneuver` | 0.35 s | 0.35 s | same | default |
| `const_alpha`, `a`, `b`, `c`, `d`, `kappa`, `epsilon`, `delta` | Table I of AVOCADO | not given (the ones of AVOCADO) | same (AVOCADO) | default |
| `neighbor_dist` | 2.5 m | not given (AVOCADO: 2.5 m) | same (AVOCADO) | default |
| `max_neighbors` | 14 | not given (AVOCADO: 15) | calibrated | `calibrated` of `avocado.yaml` |
| `time_horizon` | 1 s | not given (AVOCADO: 2.5 s) | calibrated | `calibrated` of `avocado.yaml` |
| `time_horizon_obst` | 1.5 s | not given (AVOCADO: 2.5 s) | calibrated | `calibrated` of `avocado.yaml` |
| `base_bias` (angular bias) | 0.15 rad | none | calibrated | `calibrated` of `avocado.yaml` |
| `noise_scale` (angular noise) | 0.02 rad, uniform, seeded by the episode | none | calibrated | `calibrated` of `avocado.yaml` |
| `max_noise` | 5e-4 | not given (AVOCADO: 5e-4) | same (AVOCADO) | default |
| `wheel_base` (`l_w`) | 0: independent limits of `v` and `w`, as in IR-Sim | 0.23 m (hardware) | adapted | default |
| Reverse motion | no | yes (`S_AHV` is symmetric in Fig. 2) | adapted | scenario |
| Time step | 0.1 s | 0.05 s (hardware) | adapted | scenario |
| Grid of `S_AHV` | 401 x 401 | 80 x 80 | adapted | `GRID_SIZE` (default) |
| Choice of the rectangle `P_AHV` | the one of largest area | not given | ours | code |
| Static obstacles | polygons, as in AVOCADO | none in the experiments | ours | code |

### DWA

Fox, Burgard, and Thrun, 1997 (one robot, RHINO). File: [`src/dwa.py`](../src/dwa.py).
[Why](../conf/README.md#dwa).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| `alpha` (heading) | 0.8 | 0.8 (section 5.4) | same | default |
| `beta` (clearance) | 0.1 | 0.1 | same | default |
| `gamma` (velocity) | 0.1 | 0.1 | same | default |
| `acceleration` | 0.5 m/s² | 0.5 m/s² | same | default |
| `angular_acceleration` | 60°/s² | 60°/s² | same | default |
| Time interval | 0.1 s | 0.25 s | adapted | scenario |
| `obstacle_range` (clearance of a free curvature) | 3 m | "a large constant" | ours | default |
| `side_clearance` (margin per unit of speed) | 0.2 s | grows with the speed; not given | ours | default |
| `dist` in Eq. 14 (admissible velocities) | `dist - v dt`: discounts what the robot travels in the next interval | `dist` | ours | code |
| `n_linear`, `n_angular` (grid of velocities) | 16, 31 | not given | ours | default |
| `goal_tolerance` | 0.2 m | not given | ours | CLI |
| Motion of the other robots | not predicted | not predicted | same | code |

`obstacle_range` and `side_clearance` were chosen on the authors' own experiments (Figs. 21 and 22),
outside the scenarios of the benchmark.

### Heter-CA

Chen et al., 2024. The authors published no code. File: [`src/heterca.py`](../src/heterca.py).
[Why](../conf/README.md#heter-ca).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| `fov_angle` (`2 θ_fov`) | 220° | 220° | same | default |
| `fov_depth` (`d_fov`) | 1.2 m | 1.2 m | same | default |
| LiDAR | 3.5 m, 1° per beam (221 beams in the field of view) | 3.5 m, 1° per beam (LDS-01) | same | default (`LIDAR_RANGE`, `LIDAR_STEP`) |
| `n_sep` | 4 | 4 | same | default |
| `delta` (`δ`) | π/2 | π/2 | same | default |
| `position_error` (upper bound of `ε_p`) | 0.4 mm | 0.4 mm (real robots); not given in simulation | same | default |
| `range_error` (lower bound of `ε_l`) | -10 mm | -10 mm (real robots) | same | default |
| `v_max`, `w_max` | the ones of each robot | one pair per robot | same | scenario (`v_max_per_robot`, `w_max_per_robot`) |
| `rightmost` | no: the nearest obstacle | nearest (Algorithm 4); right-most (text of section IV-C) | same (Algorithm 4) | default |
| `ignore_robots` | no: every reading is an obstacle | every reading (Algorithm 3) | same (Algorithm 3) | default |
| Communication range | unlimited; the field of view (1.2 m) is always smaller | 10 m | adapted | code |
| Time step | 0.1 s | 0.5 ms | adapted | scenario |
| LiDAR geometry | cast over the true geometry, with the noise of the scenario (`src/lidar.py`) | Gazebo | adapted | code |
| `responsibility` (`λ`) | 0.5 | no formula; "sums to one for a pair of robots" | ours | default |
| `d_max` | `v_max / min(π/2, w_max)`: 1 m | not given | ours | default (computed when `None`) |
| `ε_g` | half of the goal tolerance: 0.1 m | not given | ours | code |
| `angle_threshold` (`θ_thr`) | 10° | not given | ours | default |
| `parallel_tolerance` | 1° | exact equality | ours | default |

## Learned Policies

RL-RVO and HPSTN run with the authors' networks and weights, without retraining. Hybrid-RL does not:
see its section.

### RL-RVO

Han et al., 2022, and the repository `rl_rvo_nav`. File:
[`src/nn/rlrvo/rl_rvo_policy.py`](../src/nn/rlrvo/rl_rvo_policy.py) (`RLRVOConfig`), YAML:
[`rlrvo.yaml`](../conf/methods/rlrvo.yaml). [Why](../conf/README.md#rl-rvo).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| Checkpoint | `pre_train.pt` (the same weights) | `pre_train_check_point_1000.pt` | same | checkpoint |
| `neighbor_region` (sensing range) | 4 m | 4 m | same | default |
| `max_neighbors` | 5 | 5 | same | default |
| `radius_margin` | 0.2 m | 0.1 m (training), 0.2 m (test) | same (test) | default |
| Maximum speed | 1.5 m/s, 1.5 rad/s | 1.5 m/s, 1.5 rad/s | same | default (`v_max`), scenario (`w`) |
| `ctime_threshold` | 5 s for discs, 1 s for lines | 5 s for discs, 1 s for lines | same | default |
| `mu` (`acceler_vel`) | 1 | 1 | same | default |
| `guarantee_time` (conversion to `[v, w]`) | 0.2 s | 0.2 s | same | default |
| Goal threshold | 0.2 m | 0.2 m | same | CLI |
| Time step | 0.1 s | 0.1 s | same | scenario |
| Velocity in the collision time | the current one | the current one (paper); the last action (code) | same (paper) | code |
| Radius of the robots | the one of the scenario (rectangles: bounding radius) | 0.2 m | adapted | scenario |
| `std_factor` | mean of the policy, without sampling | 1e-5 | adapted | default |
| Polygonal obstacles | each edge is a line | not observed (only circles and lines) | ours | code |
| Limit of `w` | both sides | only `w > w_max` (code) | ours | code |

### HPSTN

Zhou et al., 2026, and the repository `ZCBao/hpstn`, checkpoint `O_HPSTN` and its `config.yaml`. File:
[`src/nn/hpstn/method.py`](../src/nn/hpstn/method.py), YAML:
[`hpstn.yaml`](../conf/methods/hpstn.yaml). [Why](../conf/README.md#hpstn).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| LiDAR | 180°, 5 m, 180 beams | 180°, 5 m | same | checkpoint |
| History | 3 frames | 3 frames | same | checkpoint |
| `observation_radius` | 5 m | 5 m | same | checkpoint |
| `max_obstacles` | 5 | 5 | same | checkpoint |
| `max_neighbors` | 5 | 5 | same | checkpoint |
| Time step | 0.1 s | 0.1 s | same | scenario |
| Stop radius at the goal | 0.1 m | 0.1 m | same | checkpoint |
| Robots | the ones of the scenario; rectangles observed as polygons | circles of 0.2 m, at 1.5 m/s and 1.5 rad/s (training) | adapted | scenario |

### Hybrid-RL

Fan, Long, Liu, and Pan, 2020 (read in the preprint, arXiv:1808.03841). **The authors published
neither code nor weights.** The network and the `stage2` weights come from `rl-collision-avoidance`,
a third-party implementation of Long et al. (2018); the hybrid control (Algorithm 2) is built from the
article. File: [`src/nn/hybridrl/hybrid_rl_policy.py`](../src/nn/hybridrl/hybrid_rl_policy.py)
(`HybridRLConfig`), YAML: [`hybridrl.yaml`](../conf/methods/hybridrl.yaml).
[Why](../conf/README.md#hybrid-rl).

| Parameter | Benchmark | Authors | Status | Set in |
|---|---|---|---|---|
| LiDAR beams and field of view | 512, 180° | 512, 180° | same | default |
| LiDAR range | 6 m | 4 m (article); 6 m (implementation of the weights) | same (implementation) | default |
| Scans | 3 consecutive, one per step (0.1 s) | 3 consecutive | same | default |
| Goal given to the network | Cartesian, in meters | polar, normalized (article); Cartesian (implementation) | same (implementation) | code |
| Action | mean of the policy | sampled in training; mean in the test of the implementation | same (implementation) | code |
| Limits of `v` and `w` | [0, 1] m/s, [-1, 1] rad/s | [0, 1] m/s, [-1, 1] rad/s | same | default |
| PID near the goal | when `min o_z > o_g` | when `min o_z > o_g` | same | code |
| `p_scale` (safe policy) | 1.25 | 1.25 | same | `parameters` |
| `v_safe` (`v_max` of the safe policy) | 0.5 m/s | 0.5 | same | `parameters` |
| `r_safe` (PID in open space) | 0.8 m, from the surface of the robot | 0.1 (Table 2) | adapted (exchanged) | `parameters` |
| `r_risk` (safe policy) | 0.1 m, from the surface of the robot | 0.8 (Table 2) | adapted (exchanged) | `parameters` |
| Goal radius | 0.2 m, the tolerance of every method | 0.1 (equation 5); 0.5 m (implementation) | adapted | CLI |
| Stop at the goal | `v = w = 0` | not given; `v = 0` (implementation) | adapted | code |
| Robots | the ones of the scenario | disc of 0.12 m (article); 0.44 m by 0.38 m (implementation) | adapted | scenario |
| Law and gains of the PID (`k_v`, `k_w`) | `v = 1.5 d cos α`, `w = 2.5 α`, saturated; turns in place with the goal behind | not given | ours | default |

`r_safe` and `r_risk` are exchanged because, as printed in Table 2, the network is never chosen.
`hybrid: false` in `parameters` runs only the network.
