# Parameter Values of the Methods

Every parameter each method runs with in [HeDCA-Bench](../README.md) (the defaults), next to the
value the authors use, when they publish one. The code and the YAMLs of
[`conf/methods/`](./methods/README.md) are the source of these values; this file only documents them, and
[How to Change a Value](#how-to-change-a-value) says where each one is. To add a method, see
[`conf/methods/README.md`](./methods/README.md#add-a-method). A summary with only the tables, and
where each value is set, is in [`docs/method-parameters.md`](../docs/method-parameters.md).

The last column of the tables tells where the benchmark value comes from:

| Status | Meaning |
|---|---|
| same | The authors' value. |
| calibrated | Replaced by a value calibrated in the circular scenarios (`time_horizon_obst` of AVOCADO and DD-AVOCADO, in all the scenarios). Only ORCA, AVOCADO, and DD-AVOCADO have these. |
| adapted | The authors' value, converted to the robot or the simulator of the benchmark. |
| ours | The authors give no value, or the benchmark requires a choice. |

"Not given" means the text does not state the value. The theory behind each method is in
[`src/bench/README.md`](../src/bench/README.md#method-details).

- [Common Settings](#common-settings)
- Geometric planners: [VO](#vo), [RVO](#rvo), [ORCA](#orca), [AVOCADO](#avocado),
  [S-ORCA](#s-orca), [NH-ORCA](#nh-orca), [DD-AVOCADO](#dd-avocado), [DWA](#dwa),
  [Heter-CA](#heter-ca)
- Learned policies: [RL-RVO](#rl-rvo), [HPSTN](#hpstn), [Hybrid-RL](#hybrid-rl)
- [Scale of the Horizons](#scale-of-the-horizons)
- [Measured Effect of the Choices](#measured-effect-of-the-choices)
- [Expected Failures](#expected-failures)
- [How to Change a Value](#how-to-change-a-value)

## Common Settings

They are equal for every method and come from the scenarios or from the benchmark command
line (`python -m src.bench.benchmark`), whose options can also come from a
[configuration file](../projects/BENCHMARK/README.md#configuration-files).

| Setting | Value | Where |
|---|---|---|
| Time step | 0.1 s (10 Hz) | YAMLs; `--steptime` (ms) replaces it in every scenario of a run |
| Circular robots | radius 0.2 m | YAMLs |
| Rectangular robots | 0.65 m by 0.4 m; the geometric planners see the bounding disc (0.38 m) | YAMLs |
| Speed limits of omnidirectional robots | 1.5 m/s in each axis | YAMLs |
| Speed limits of differential robots | `v` in [0, 1.5] m/s, `w` in [-1.5, 1.5] rad/s | YAMLs |
| Acceleration limits | none | YAMLs |
| Episode length | 500 steps (50 s with the step of 0.1 s) | `--max-steps` |
| Goal tolerance | 0.2 m | `--goal-tolerance` |
| Start displacement | at most 0.05 m, drawn from the episode seed, equal for every method | `--start-jitter` |
| Radius factor of the geometric planners | 1.1, the value of AVOCADO's authors for their method and for their ORCA baseline | `RADIUS_FACTOR` in `src/adapter.py`; `--radius-factor` in a run |
| Communication noise | standard deviation of 0.02, 0.05, and 0.10 m in `_low`, `_medium`, and `_high` | `src/bench/perception.py` |
| Localization error (own position) | standard deviation of 0.02, 0.05, and 0.10 m in `_low`, `_medium`, and `_high` | `src/bench/perception.py` |
| LiDAR noise | standard deviation of 0.01, 0.05, and 0.15 m in `_low`, `_medium`, and `_high` | YAMLs of scenario 5 |
| Onboard converter of mixed teams | control point 0.1 m ahead of the axle | `LOOKAHEAD` in `src/onboard_converter.py` |

## Geometric Planners

### VO

Fiorini and Shiller, 1998 ([DOI](https://doi.org/10.1177/027836499801700706)). The full text
is not openly available, so its numeric values could not be checked.

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| `heuristic` | TG or MV | MV | same |
| `t_h` (imminent collision horizon) | exists in the method; value not checked | 5 s | ours |
| `mv_angle` | "within some angle"; value not checked | 90° | ours |
| `n_speeds`, `n_angles` (grid of velocities) | value not checked | 15, 181 | ours |
| `a_max` | part of the method (reachable velocities) | none, since the robots have no limit | adapted |
| `d_max` (neighbor distance) | none | none | same |

### RVO

[van den Berg, Lin, and Manocha, 2008](https://gamma-web.iacs.umd.edu/RVO/icra2008.pdf), and
the official example of the [RVO Library 1.1.1](https://gamma.cs.unc.edu/RVO2/downloads/)
(`example.cpp`, robots with a radius of 2 m).

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| `n_samples` | 250 (paper, section VI, and library) | 250 | same |
| `safety_factor` (`w`) | 7.5 (library); not given in the paper | 7.5 | same |
| `d_max` | 8 agent radii in the Circle experiment (paper); 15 m (library) | 15 m | same (library) |
| `max_neighbors` | 10 (library) | 10 | same |
| Time step | 0.25 s (paper) | 0.1 s | adapted |
| `goal_tolerance` (null preferred velocity) | "close to the goal" (paper, section V-C) | 0.2 m | ours |
| Static obstacles | penalized as any object (paper); only when it is too late to brake (library) | penalized as any object | same (paper) |

### ORCA

[van den Berg et al., 2011](https://gamma.cs.unc.edu/ORCA/publications/ORCA.pdf). The paper
gives no values; the authors' ones are in the examples of
[RVO2](https://github.com/snape/RVO2): `Blocks.cc` and `Roadmap.cc` (radius of 2 m) and
`Circle.cc` (radius of 1.5 m), all with a preferred speed of 1 m/s.

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| `t_h` | 5 s (`Blocks`, `Roadmap`), 10 s (`Circle`) | 1 s | calibrated |
| `t_h_obst` | 5 s (`Blocks`, `Roadmap`), 10 s (`Circle`) | 1 s | calibrated |
| `d_max` | 15 m | 3 m | calibrated |
| `max_neighbors` | 10 | 10 | same |
| `base_bias` (angular bias) | none | 0.10 rad | calibrated |
| `noise_scale` (angular noise) | none | 0.02 rad | calibrated |
| `perturbation` | 1e-4 m/s (`Blocks`) | 1e-4 m/s | same |

The preferred velocity is rotated by
$\text{clip}(b_0/\sqrt{N/10},\ 0.03,\ b_0) + 0.02 \sin(12.9898\,x + 78.233\,y)$, where
$b_0$ is `base_bias`, $N$ the number of robots, and $(x, y)$ the position of the robot.

**Why it is calibrated.** In a circle with antipodal goals, ORCA deadlocks because of the
symmetry. AVOCADO's authors report it: "ORCA experiences deadlocks from geometrical
symmetries, so it fails in all cooperative circle scenarios"
([arXiv:2407.00507](https://arxiv.org/abs/2407.00507), section V-B). The bias makes every
robot deviate to the same side. It is not part of the original ORCA. The horizons and the
neighbor distance follow the [scale](#scale-of-the-horizons) of the robots.

### AVOCADO

[Martinez-Baselga et al., 2025](https://arxiv.org/abs/2407.00507), and the scripts of the
[official repository](https://github.com/dmartinezbaselga/AVOCADO) (`actors.py`,
`experiments.py`). Robots with a radius of 0.2 m and 1 m/s.

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| `const_alpha` (above 1: adaptive) | 100 | 100 | same |
| `a`, `b`, `c`, `d` | 0.3, 0, 0.7, 2 (Table I) | 0.3, 0, 0.7, 2 | same |
| `kappa`, `epsilon`, `delta` | 14.15, 3.22, 0.57 (Table I) | 14.15, 3.22, 0.57 | same |
| `neighbor_dist` (sensing range) | 2.5 m (paper and code) | 2.5 m | same |
| `max_neighbors` | 15 (code) | 14 | calibrated |
| `time_horizon` | 2.5 s (code) | 1 s | calibrated |
| `time_horizon_obst` | 2.5 s (code) | 1.5 s ([why](#horizon-of-the-static-obstacles)) | calibrated |
| `base_bias` (angular bias) | none | 0.15 rad | calibrated |
| `noise_scale` (angular noise) | none | 0.02 rad, uniform, seeded by the episode | calibrated |
| `max_noise` (velocity noise) | 5e-4 (default of `actors.py`), 1e-4 (`experiments.py`) | 5e-4 | same |
| Radius of the robots | 1.1 times the real one (code) | 1.1 times | same |
| Static circles | not used | circumscribed 16-sided polygons | ours |

Table I was tuned by the authors with Bayesian optimization. The library adds `max_noise`
with a generator that cannot be seeded, so two runs of AVOCADO are not identical.

### S-ORCA

[Snape et al., 2010](https://gamma.cs.unc.edu/ORCA-DD/ORCA-DD.pdf) (ORCA-DD), tested on iRobot
Create robots with wheels of at most 0.5 m/s in both directions.

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| `D_scale` (`D / r`) | 1 | 1 | same |
| `wheel_base` (`L`) | 2 r | 2 r | same |
| Speed limit of the linear program | v_max / √2 | v_max / √2 (1.06 m/s) | same |
| `t_h`, `t_h_obst` | not given | 5 s (RVO2) | ours |
| `d_max`, `max_neighbors` | not given | 15 m, 10 (RVO2) | ours |
| `perturbation` | not given | 1e-4 m/s (RVO2) | ours |
| Reverse motion | yes | no (YAMLs); the clipped commands count as kinematic violation | adapted |

### NH-ORCA

[Alonso-Mora et al., 2010](https://la.disneyresearch.com/wp-content/uploads/alonsomora10dars_paper1.pdf),
section 5: e-puck robots with a radius of 0.05 m, v_max = 0.13 m/s, and w_max = 4.96 rad/s.

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| `error_ratio` (`E / r`) | 0.2 (E = 0.01 m, r = 0.05 m) | 0.2 | same |
| `T_maneuver` | 0.35 s | 0.35 s | same |
| `t_h` | 7 s | 7 s | same |
| `t_h_obst` | not given | 7 s | ours |
| `d_max`, `max_neighbors` | not given | 15 m, 10 (RVO2) | ours |
| `wheel_base` | 0.0525 m | 0: independent limits of `v` and `w`, as in IR-Sim | adapted |
| `n_rays` (polygon of the allowed velocities) | not given | 65 | ours |
| `perturbation` | none; full symmetry is broken to the right side | 0 | same |
| Reverse motion | yes | no (YAMLs) | adapted |

### DD-AVOCADO

[Martinez-Baselga et al., 2026](https://doi.org/10.3390/robotics15040072), "Adaptive Optimal
Collision Avoidance of Dynamic Agents for Differential-Drive Robots". Simulations with a radius of
0.2 m, v_max = 0.5 m/s, and w_max = 2.5 or 0.5 rad/s; hardware experiments with Turtlebot 2
(0.65 m/s, π rad/s, wheels 0.23 m apart). **The authors published no code** (searched on
2026-11-29). `src/ddavocado.py` is built from the article, over the AVOCADO library of the same
authors, unmodified.

**How it works.** AVOCADO chooses a velocity in any direction, which a differential robot cannot
execute exactly: while it turns, it deviates from the requested path. DD-AVOCADO limits that
deviation to `error_max` and makes room for it:

1. *Before the episode.* For each holonomic velocity (in the robot frame), equation 11 gives the
   error of the controller that turns to its direction in `T` seconds. The velocities with an error
   of at most `error_max` form the admissible set `S_AHV`, and `P_AHV` is a rectangle inside it.
   With the robots of the benchmark it is [0, 1.78] m/s ahead by ±0.095 m/s to the sides: the
   robot can be fast only where it is pointing at.
2. *Cooperation.* At each step the library updates the opinion on each neighbor, exactly as in
   AVOCADO (equation 5): someone who does not change velocity receives less trust, and the robot
   takes a larger part of the avoidance.
3. *Half-planes.* Each neighbor becomes a half-plane of allowed velocities, with the share given
   by the opinion and the radius `r_r + r_i + 2 error_max` (equations 15 to 17).
4. *Choice.* The velocity closest to the preferred one that satisfies the half-planes and is inside
   `P_AHV`, rotated to the heading of the robot (equations 18 to 20). The preferred velocity points
   to the goal; in the benchmark it is deviated by the calibrated angle of AVOCADO.
5. *Command.* The controller of NH-ORCA turns it into `[v, w]` (equation 10): it turns and moves
   forward at the same time if the new heading is reachable in `T`; otherwise it turns in place.

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| `error_max` | 0.1 m (hardware, section 5.4); 0.03 m in Fig. 2; not given for the simulations | 0.1 m | same (hardware) |
| `T_maneuver` | 0.35 s | 0.35 s | same |
| `const_alpha`, `a`, `b`, `c`, `d`, `kappa`, `epsilon`, `delta` | not given (the ones of AVOCADO) | Table I of AVOCADO | same (AVOCADO) |
| `neighbor_dist` | not given (AVOCADO: 2.5 m) | 2.5 m | same (AVOCADO) |
| `max_neighbors` | not given (AVOCADO: 15) | 14 | calibrated |
| `time_horizon` | not given (AVOCADO: 2.5 s) | 1 s | calibrated |
| `time_horizon_obst` | not given (AVOCADO: 2.5 s) | 1.5 s ([why](#horizon-of-the-static-obstacles)) | calibrated |
| `base_bias` (angular bias) | none | 0.15 rad | calibrated |
| `noise_scale` (angular noise) | none | 0.02 rad, uniform, seeded by the episode | calibrated |
| `max_noise` | not given | 5e-4 | same (AVOCADO) |
| `wheel_base` (`l_w`) | 0.23 m (hardware) | 0: independent limits of `v` and `w`, as in IR-Sim | adapted |
| Reverse motion | yes (`S_AHV` is symmetric in Fig. 2) | no (YAMLs) | adapted |
| Time step | 0.05 s (hardware) | 0.1 s | adapted |
| Grid of `S_AHV` | 80 x 80 | 401 x 401 | adapted |
| Choice of the rectangle | not given | the one of largest area | ours |
| Static obstacles | none in the experiments | polygons, as in AVOCADO | ours |

DD-AVOCADO runs with the calibration of AVOCADO: the two share one table (`avocado.yaml`), so what
differs between them is the treatment of the kinematics. `error_max`, `T_maneuver`, the opinion, and
the sensing range are not calibrated, and the defaults of `PyDDAVOCADO` are still the authors'
values. The calibration was made for AVOCADO, not redone for DD-AVOCADO; its effect is
[measured below](#measured-effect-of-the-choices). In a comparison with S-ORCA and NH-ORCA, remember
that those two keep the values of ORCA's authors: part of the difference comes from the
calibration.

**What differs from the article.**

| Point | Article | Here | Why |
|---|---|---|---|
| Horizons and number of neighbors | not given | the calibrated ones of AVOCADO | The article gives none of them, and the AVOCADO of the benchmark uses these. |
| Preferred velocity | straight to the goal | deviated by the angle of the calibration (at most 0.15 rad, plus the noise) | Decision of the benchmark, the same as in AVOCADO. All the robots deviate to the same side, which breaks the symmetry of the circles. |
| Solver | "quadratic program" | the linear programs of the AVOCADO library | It is the same problem (closest velocity under linear constraints and a speed disc), solved by the authors' algorithm. The library does not accept extra constraints, so its half-planes are read (`getAgentORCALine`) and the program is solved again with the four sides of `P_AHV` first (`src/orca.py`). Without the rectangle, the result is the one of the library (tested). |
| No solution | not discussed | the half-planes of the robots are relaxed; `P_AHV` and the static obstacles, never | It is what the library does with its obstacles. |
| Velocity in the half-planes | the preferred one, `v_pref` (equations 16 and 17) | the current one | The library uses the current velocity. The AVOCADO of the benchmark does too, so the comparison between both isolates the kinematics. |
| Current velocity | not discussed | the measured one, of the robot and of the others | There is no communication in the method. (NH-ORCA uses the planned holonomic velocities, which its robots communicate.) |
| Robot without reverse | not considered | the backward half of `S_AHV` only has what is followed by turning in place, as in NH-ORCA | The largest rectangle then has no backward part: a goal behind is reached by turning in place through the lateral velocities. |
| Grid | 80 x 80 | 401 x 401 | With 1.5 m/s, a cell of an 80 x 80 grid would be 0.045 m/s, half of the rectangle to each side. |
| `error_max` near other robots | fixed | fixed | Only as a warning: the reduction of `E` when discs overlap (Remark 4 of NH-ORCA) is not part of DD-AVOCADO. Two robots closer than `r_r + r_i + 2 error_max` are already in "collision" for the library, which makes them separate in one step. |
| Static obstacles | none | radius `r_r + error_max` | The obstacle has no tracking error, so the enlargement is applied once. |

**Two details of the article to be aware of.** The caption of Fig. 2 says v_max = 0.15 m/s, but the
set drawn is the one of 0.13 m/s (the e-puck of NH-ORCA): with 0.13 the border read in the figure has
the error of 0.03 m within 1 mm, and with 0.15 it does not (tested). And equation 10 saturates `v` at
`v_max` in the region A2, while equation 11 uses `v_max,w`; with independent limits both are equal.

**Verification.** In a circle with 10 cooperative agents and random goals (scenario E5 of the
article, 0.5 m/s and 2.5 rad/s), all of them arrive without collisions, using part of the slack
`2 error_max`, as in Table 2. With 20 cooperative agents (E1 and E3) there are no collisions
either; with half of them blind (E2 and E4), 7.5% and 11.7% of the robots collide, against collision
rates of 2.4% and 25.6% in the article, whose metric and circle are not fully specified (12 runs of
each, in a circle with a radius of 1.5 m, with `error_max = 0.03` m). These repetitions use the values
of the authors, without the calibration.

### DWA

[Fox, Burgard, and Thrun, 1997](https://www.ri.cmu.edu/pub_files/pub1/fox_dieter_1997_1/fox_dieter_1997_1.pdf):
one robot (RHINO, at most 0.95 m/s) among obstacles seen by its sensors.

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| `alpha` (heading) | 0.8 (section 5.4) | 0.8 | same |
| `beta` (clearance) | 0.1 | 0.1 | same |
| `gamma` (velocity) | 0.1 | 0.1 | same |
| `acceleration` | 0.5 m/s² | 0.5 m/s² | same |
| `angular_acceleration` | 60°/s² | 60°/s² | same |
| Time interval | 0.25 s | 0.1 s | adapted |
| `obstacle_range` (clearance of a free curvature) | "a large constant" | 3 m | ours |
| `side_clearance` (margin per unit of speed) | grows linearly with the speed; not given | 0.2 s | ours |
| `dist` in Eq. 14 (admissible velocities) | `dist` | `dist - v dt`: discounts what the robot travels in the next interval | ours |
| `n_linear`, `n_angular` (grid of velocities) | not given | 16, 31 | ours |
| `goal_tolerance` | not given | 0.2 m | ours |
| Motion of the other robots | not predicted | not predicted | same |

`obstacle_range` and `side_clearance` were chosen on the authors' own experiments, outside
the scenarios of the benchmark: with the limits of RHINO, the implementation averages 0.80
and 0.59 m/s in the experiments of Figs. 21 and 22, against 0.72 and 0.65 m/s in the paper.

### Heter-CA

[Chen et al., 2024](https://doi.org/10.1109/TMC.2023.3279906). Three robots in Gazebo: Burger,
Waffle, and PolyCar, with radii of 0.105, 0.220, and 0.230 m, up to 0.45, 0.50, and 0.45 m/s, and
up to 2.84, 1.82, and 1.85 rad/s. **The authors published no code** (searched on 2026-11-29).
`src/heterca.py` is written from the article.

**How it works.** There is no optimization: each robot picks one thing to avoid and applies a
proportional law. At each step (Algorithm 1):

1. *Final mode.* If the goal is closer than `d_max`, the robot goes straight to it and **ignores
   everything else**. The speed decreases with the distance and the angular velocity is the angle
   to the goal (equation 1).
2. *Robots* (Algorithm 2). They communicate position, heading, speed, and radius. A robot in the
   field of view (220° and 1.2 m) is dangerous if both occupy the crossing of their paths at
   the same time (equations 5 and 6) or, when the headings are parallel, if the lateral distance
   is below the sum of the radii (equation 8). The radii grow with the localization error
   (equation 7).
3. *Obstacles* (Algorithm 3). The LiDAR readings within 1.2 m are grouped; four beams without a
   reading separate two groups. Each group has a distance (mean of the readings), an angle (mean
   of the beams), and a size (distance times the tangent of half of its angular width).
4. *Navigation mode.* Without any of them, the robot goes to the goal (equation 1).
5. *Avoidance mode* (Algorithm 4). The nearest robot and the nearest obstacle are compared. The
   obstacle is the one avoided if it is nearer and its angle differs from the one of the robot by
   more than `theta_thr` (otherwise the reading is the robot itself). With
   `K = (r_obs + r) / d_obs`, the speed becomes `(1 - K) v_pref` (equation 13), null at contact.
   From a robot, it always turns **right**, with `w = K / λ (θ_obs - δ)`, until the robot is at
   its left (equation 14). From an obstacle, it turns to the side that needs the smaller turn, with
   `w = K (θ_obs ± δ)` (equation 15).

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| `fov_angle` (`2 θ_fov`) | 220° | 220° | same |
| `fov_depth` (`d_fov`) | 1.2 m | 1.2 m | same |
| LiDAR | 3.5 m, 1° per beam (LDS-01) | 3.5 m, 1° per beam: 221 beams in the field of view | same |
| `n_sep` | 4 | 4 | same |
| `delta` (`δ`) | π/2 | π/2 | same |
| `position_error` (upper bound of `ε_p`) | 0.4 mm (real robots); not given in simulation | 0.4 mm | same |
| `range_error` (lower bound of `ε_l`) | -10 mm (real robots) | -10 mm | same |
| `v_max`, `w_max` | one pair per robot | the ones of the YAML of each robot | same |
| Communication range | 10 m | unlimited; the field of view (1.2 m) is always smaller | adapted |
| Time step | 0.5 ms | 0.1 s | adapted |
| `responsibility` (`λ`) | no formula; "sums to one for a pair of robots" | 0.5 | ours |
| `d_max` | not given | `v_max / min(π/2, w_max)`: 1 m | ours |
| `ε_g` | not given | half of the goal tolerance: 0.1 m | ours |
| `angle_threshold` (`θ_thr`) | not given | 10° | ours |
| `parallel_tolerance` | exact equality | 1° | ours |
| `rightmost` | Algorithm 4: nearest; text of section IV-C: right-most | nearest | same (Algorithm 4) |
| `ignore_robots` | Algorithm 3 uses every reading | no | same (Algorithm 3) |
| LiDAR geometry | Gazebo | cast over the true geometry, with the noise of the YAML (`src/lidar.py`) | adapted |

Where the values that are ours come from:

- `λ`: the article says that it is "determined by the difference between its preferred velocity and
  current velocity", without a formula, "inspired from" Wang and Cavallaro (ICASSP 2018), whose text
  is not open. The [code of those authors](https://github.com/yiming107/aorca) (2017) uses another
  rule. 0.5 is the equal share, and the sum for the pair is one.
- `d_max`: the smallest value with which equation 38 holds, that is, with which the robot turns
  tightly enough to reach the goal. It is computed for each robot. A larger one would make the
  robot blind for longer (step 1).
- `ε_g`: with equation 1 the speed vanishes at `ε_g` and the robot only approaches it
  asymptotically, so it cannot be equal to the tolerance with which the arrival is measured.
- `θ_thr`: half of the angle under which a robot of 0.2 m is seen at 1.2 m (9.6°).

**What differs from the article.** The text has typing errors and leaves cases undefined, so a
literal transcription does not run. Each point:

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

**Verification.** The experiments of Table II without obstacles were repeated with the robots of the
article (6 episodes, limit of 90 s, time step of 0.05 s, radius factor of 1.0, and starts displaced
by at most 5 cm in each axis):

| Scenario | Article | As written (benchmark) | With `ignore_robots` |
|---|---|---|---|
| Circle, 6 robots | 100%, 19.6 s, 6.46 m, 0.330 m/s | 100%, 24.2 s, 7.68 m, 0.317 m/s | 100%, 14.9 s, 6.29 m, 0.423 m/s |
| Circle, 12 robots | 93.3%, 36.8 s, 12.18 m, 0.331 m/s | 86.1%, 39.4 s, 14.06 m, 0.357 m/s | 100%, 26.3 s, 11.01 m, 0.419 m/s |
| Group swap, 6 robots | 93.3%, 10.3 s, 3.27 m, 0.317 m/s | 63.9%, 24.9 s, 7.72 m, 0.310 m/s | 33.3%, 7.1 s, 2.93 m, 0.412 m/s |

Success, time, distance, and speed of the robots that arrived. As written, the mean speed is
within 8% of the article, the circles have a similar success, and the paths are longer. **The group swap is not reproduced**: no
combination of the open points reaches the 93.3% of the article (40 were tested: crossings behind
the robot, current or preferred speed, tolerance of the parallel case, three laws for `λ`, and LiDAR
with or without robots; the best one reaches 83%). It probably depends on details that are not
published. With `ignore_robots`, 66.7% of the robots touch each other there.

**The guarantees do not cover the benchmark, nor all the experiments of the article.** The
sufficient condition between two equal robots face to face (equation 26) is
`v_pref ≤ (r_1 + r_2) π/4`. It gives 0.16 m/s for two Burgers, 0.35 for two Waffles, and 0.36 for two
PolyCars, below the 0.45 to 0.50 m/s of the simulations, and 0.31 m/s for two robots of 0.2 m of the
benchmark, which move at 1.5. The condition for obstacles (equation 36) is `v_pref ≤ (r_obs + r) π/2` with the
obstacle straight ahead: 0.63 m/s for an obstacle of 0.2 m. This is our analysis.

## Learned Policies

The networks are the authors', with their weights and without retraining.

### RL-RVO

[Han et al., 2022](https://doi.org/10.1109/LRA.2022.3161699), and
[rl_rvo_nav](https://github.com/hanruihua/rl_rvo_nav). The benchmark follows the world of the
test script of the checkpoint (`test_world.yaml`).

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| Checkpoint | `pre_train_check_point_1000.pt` | the same weights (`pre_train.pt`) | same |
| Sensing range (`neighbor_region`) | 4 m | 4 m | same |
| `max_neighbors` | 5 | 5 | same |
| Radius of the robots | 0.2 m | the one of the YAMLs (rectangles: bounding radius) | adapted |
| `radius_margin` | 0.1 m in training (R_c = 0.3 m, Table I), 0.2 m in the test | 0.2 m | same (test) |
| Maximum speed | 1.5 m/s, 1.5 rad/s | 1.5 m/s, 1.5 rad/s | same |
| `ctime_threshold` | 5 s for discs, 1 s for lines | 5 s, 1 s | same |
| `mu` (`acceler_vel`) | 1 | 1 | same |
| `std_factor` | 1e-5 | mean of the policy, without sampling | adapted |
| `guarantee_time` (conversion to `[v, w]`) | 0.2 s | 0.2 s | same |
| Goal threshold | 0.2 m | 0.2 m | same |
| Time step | 0.1 s | 0.1 s | same |
| Velocity used in the collision time | the current one (paper, section III), the last action (code) | the current one | same (paper) |
| Polygonal obstacles | not observed: only circles and lines | each edge is a line | ours |
| Limit of `w` | only `w > w_max` in the original code | both sides | ours |

### HPSTN

[Zhou et al., 2026](https://doi.org/10.1109/TASE.2026.3702740), and [ZCBao/hpstn](https://github.com/ZCBao/hpstn), checkpoint
`O_HPSTN` and its `config.yaml`.

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| LiDAR | 180° and 5 m | 180°, 5 m, and 180 beams | same |
| History | 3 frames | 3 frames | same |
| `observation_radius` | 5 m | 5 m | same |
| `max_obstacles` | 5 | 5 | same |
| `max_neighbors` | 5 | 5 | same |
| Robots in training | circles with a radius of 0.2 m, at 1.5 m/s and 1.5 rad/s | the robots of the YAMLs; rectangles are observed as polygons | adapted |
| Time step | 0.1 s | 0.1 s | same |
| Stop radius at the goal | 0.1 m | 0.1 m | same |

### Hybrid-RL

[Fan, Long, Liu, and Pan, 2020](https://doi.org/10.1177/0278364920916531), "Distributed multi-robot
collision avoidance via deep reinforcement learning for navigation in complex scenarios", IJRR 39(7).
What was read is the preprint of the same work
([arXiv:1808.03841](https://arxiv.org/abs/1808.03841)); the text of the journal is not open. It
continues the policy of [Long et al., 2018](https://arxiv.org/abs/1709.10082) (RL-RAW in earlier
versions of this repository), from the same group.

**The authors published neither code nor weights** (searched on 2026-11-29: the article, the project
page, and GitHub). The network and the `stage2` weights are the ones of
[rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance) (Tianyu Liu), a third-party
implementation of Long et al.: its README says "I am not the author of the paper and not in their
group either". The hybrid control of `src/nn/hybridrl/hybrid_rl_policy.py` is built from the article.

**How it works.** The network maps the last three LiDAR scans, the goal, and the current velocity to
`[v, w]`, without communication. It avoids collisions well, but it cannot stop and "may wander around
its goal rather than directly moving toward the goal, even though the robot is already in the close
proximity of the target" (section 4.4). At each step the hybrid control (Algorithm 2) chooses, from the
nearest reading `min o_z` and the distance to the goal `o_g`:

1. *PID*, if `min o_z > o_g` (the goal is nearer than any obstacle: the robot can go straight to it)
   or, in open space, if `min o_z > r_safe`.
2. *Safe policy*, if `min o_z ≤ r_risk`: the network with the scan divided by `p_scale` and the output
   limited to `v_max`; if the robot is faster than that, it stops (Algorithm 3).
3. *Network*, in all the other cases.

The benchmark uses the complete algorithm, with the values of `conf/methods/hybridrl.yaml`.

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| LiDAR beams and field of view | 512, 180° | 512, 180° | same |
| LiDAR range | 4 m (article), 6 m (implementation of the weights) | 6 m | same (implementation) |
| Scans | 3 consecutive, one per step | 3 consecutive, one per step (0.1 s) | same |
| Goal given to the network | polar, normalized (article); Cartesian, in meters (implementation) | Cartesian, in meters | same (implementation) |
| Action | sampled in training | mean of the policy (`circle_test.py`) | same (implementation) |
| Limits of `v` and `w` | [0, 1] m/s, [-1, 1] rad/s | [0, 1] m/s, [-1, 1] rad/s | same |
| PID near the goal | `min o_z > o_g` | `min o_z > o_g` | same |
| Law and gains of the PID (`k_v`, `k_w`) | not given | `v = 1.5 d cos α`, `w = 2.5 α`, saturated; turns in place with the goal behind | ours |
| `r_safe` (PID in open space) | 0.1 (Table 2) | 0.8 m, from the surface of the robot | adapted (exchanged) |
| `r_risk` (safe policy) | 0.8 (Table 2) | 0.1 m, from the surface of the robot | adapted (exchanged) |
| `p_scale`, `v_max` of the safe policy (`v_safe`) | 1.25, 0.5 | 1.25, 0.5 m/s | same |
| Goal radius | 0.1 (equation 5); 0.5 m (implementation) | 0.2 m, the tolerance of every method | adapted |
| Stop at the goal | not given; `v = 0` (`circle_test.py`) | `v = w = 0` | adapted |
| Robot | disc of 0.12 m (article), 0.44 m by 0.38 m (implementation) | the robots of the YAMLs | adapted |

**What differs from the article.**

| Point | Article | Here | Why |
|---|---|---|---|
| Network | trained by the authors (disc of 0.12 m, 4 m of range, normalized inputs) | weights of a third party | The authors published none. The inputs follow the code the weights come from. |
| Law of the PID | "provides an almost optimal solution to move the robot toward its target" | proportional, the one of an earlier version of this repository | The article gives neither law nor gains. Integral and derivative terms are not needed: the velocity command is followed without error. The gains do not decide the result ([measured](#measured-effect-of-the-choices)). |
| `r_safe` and `r_risk` | 0.1 and 0.8 | 0.8 and 0.1 | As printed, the network is never chosen: any reading above 0.1 goes to the PID and the rest is below 0.8. The text ("neither too small nor too large") and Figs. 7, 8, 11, and 12, where the network drives, require `r_risk < r_safe`. We take the two values as exchanged in the table. |
| Distance to the obstacles in `r_safe` and `r_risk` | the reading of a scanner at the front of the robot | the reading minus the radius of the robot | The scanner here is at the center. The comparison with the distance to the goal has no correction: both are measured from the same point. |

To run only the network (the "RL policy" of the article), add `hybrid: false` to the `parameters` of the
YAML. `r_safe: null` and `r_risk: null` turn off the PID in open space and the safe policy.

## Scale of the Horizons

The authors' values belong to robots of other sizes and speeds. To compare them, the horizon
is expressed as the distance traveled at the preferred speed, in radii of the robot
($\tau v / r$), and the neighbor distance in radii ($d / r$). This is our analysis, not a
claim of the authors.

| Method | Source | r (m) | v (m/s) | τ (s) | τ v / r | d / r |
|---|---|---|---|---|---|---|
| ORCA | `Blocks.cc`, `Roadmap.cc` | 2.0 | 1.0 | 5 | 2.5 | 7.5 |
| ORCA | `Circle.cc` | 1.5 | 1.0 | 10 | 6.7 | 10 |
| **ORCA** | **benchmark** | 0.2 | 1.5 | 1 | **7.5** | **15** |
| ORCA | authors' values taken literally | 0.2 | 1.5 | 5 | 37.5 | 75 |
| AVOCADO | paper and code | 0.2 | 1.0 | 2.5 | 12.5 | 12.5 |
| **AVOCADO** | **benchmark** | 0.2 | 1.5 | 1 | **7.5** | **12.5** |
| NH-ORCA | paper, section 5 | 0.05 | 0.1 | 7 | 14 | not given |
| **NH-ORCA** | **benchmark** | 0.2 | 1.5 | 7 | **52.5** | 75 |
| **DD-AVOCADO** | **benchmark** | 0.2 | 1.5 | 1 | **7.5** | **12.5** |
| **S-ORCA** | **benchmark** (effective radius `r + D`) | 0.4 | 1.06 | 5 | **13.3** | 37.5 |
| RVO | paper, Circle experiment | not given | not given | no horizon | no horizon | 8 |
| **RVO** | **benchmark** | 0.2 | 1.5 | no horizon | no horizon | **75** |
| **VO** | **benchmark** | 0.2 | 1.5 | 5 | **37.5** | unlimited |

With r = 0.2 m and v = 1.5 m/s, one second corresponds to 7.5 radii, inside the range of the
published values (2.5 to 14). This is the argument for the calibrated horizons of ORCA, AVOCADO,
and DD-AVOCADO.

Heter-CA has no horizon: what limits how early it reacts is the depth of the field of view, 1.2 m.
In radii it is 5.2 to 11.4 in the article and 6 here, but in time it is 2.4 to 2.7 s in the
article (0.45 to 0.50 m/s) and 0.8 s here (1.5 m/s).

**Declared limitation.** Only ORCA, AVOCADO, and DD-AVOCADO were converted. NH-ORCA, S-ORCA,
Heter-CA, RVO, and VO keep values in seconds and meters. Relative to the size and the speed of the robots, the
horizons of NH-ORCA and VO and the neighbor distances of NH-ORCA, S-ORCA, and RVO are longer
than in the original experiments, which tends to make these methods more conservative. The
distance matters less than the horizon here, because a team has at most 14 robots and each
one considers the 10 nearest.

## Measured Effect of the Choices

The numbers of this section were measured with the 24 default scenarios of each method, 5 episodes
per scenario (unless noted), and the [common settings](#common-settings). They are the mean
individual success / the mean episode success, in %. With 5 episodes, differences of one or two
points are within chance.

**Two sets of conditions.** On 2026-11-30 scenario 4 received the dimensions of its authors (before: an
arena of 12 m, a door of 2.4 m, and robots of 0.3 m), and `time_horizon_obst` of AVOCADO and DD-AVOCADO
went from 3 s to 1.5 s. The first table and the horizon of the static obstacles were measured after
that. On the same day scenario 2 became a closed cross (corridors of 22 m by 5 m, two of the four moving obstacles ignoring the
robots), and `H_G_env4` and `NH_G_env4` entered the list: the first table has both, and the horizon of the static obstacles does
not. **All the other tables, here and in [Expected Failures](#expected-failures), are of 2026-11-29**:
they compare choices under equal conditions, but are not comparable with the first table.

With the default values (2026-11-30, 25 scenarios, 5 to 100 episodes per scenario):

| VO | RVO | ORCA | AVOCADO | S-ORCA | NH-ORCA | DD-AVOCADO | DWA | Heter-CA | RL-RVO | HPSTN | Hybrid-RL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 92.4 / 76.4 | 81.1 / 66.4 | 97.0 / 89.6 | 97.8 / 93.4 | 90.9 / 74.6 | 93.0 / 80.8 | 91.7 / 81.2 | 9.9 / 0.0 | 49.4 / 4.8 | 83.9 / 44.8 | 91.1 / 77.6 | 90.3 / 65.3 |

### Horizon of the Static Obstacles

`time_horizon_obst` of AVOCADO and DD-AVOCADO, which share the table. The value was chosen with the base
seed 1000 and confirmed with the base seed 0 (the one of the benchmark) and 10 episodes per scenario, in
the 24 scenarios:

| Value | AVOCADO, seed 1000 | AVOCADO, seed 0 | DD-AVOCADO, seed 1000 | DD-AVOCADO, seed 0 |
|---|---|---|---|---|
| 1 s | 97.3 / 90.0 | | 92.2 / 73.3 | |
| 1.25 s | 98.7 / 95.8 | 98.0 / 93.3 | 93.9 / 83.3 | 93.1 / 84.6 |
| **1.5 s (benchmark)** | **97.9 / 94.2** | **97.7 / 93.8** | **94.0 / 83.3** | **93.5 / 84.6** |
| 1.75 s | 92.5 / 81.7 | | 94.5 / 81.7 | |
| 2 s | 89.7 / 74.2 | 91.0 / 80.0 | 93.7 / 83.3 | 91.8 / 77.9 |
| 2.5 s (authors of AVOCADO) | 91.4 / 84.2 | | 93.7 / 81.7 | |
| 3 s (until 2026-11-29) | 93.6 / 80.0 | 93.6 / 81.7 | 93.9 / 87.5 | 93.3 / 89.6 |

- AVOCADO is good from 1 to 1.5 s and loses from 1.75 s on, mostly in the noisy scenarios and in
  `H_R14_env0`. DD-AVOCADO hardly changes its individual success, and loses episodes below 1.25 s.
- Narrow passage of AVOCADO (`H_env4`, 30 episodes): 100 / 100 from 1 to 2.5 s, and 93.7 / 40.0 with 3 s.
- Narrow passage of DD-AVOCADO (`NH_env4`): 65.0 / 0.0 with 1.25 s and 82.3 / 30.0 with 1.5 s (30
  episodes), which decided between the two. With 100 episodes and the seeds of the benchmark: 77.7 / 11.0
  with 1.5 s, 82.9 / 25.0 with 2 s, and 61.1 / 5.0 with 3 s. The episode success of this scenario varies a
  lot between samples: the library draws noise without a seed.
- The cost is paid by DD-AVOCADO: its episode success falls from 89.6 to 84.6, and in the three noisy
  scenarios from 100 to 83 (seed 0). All the loss of those three is in `_low` (94 / 50), without collisions;
  `_medium` and `_high` stay at 100 / 100. The individual success is the same within chance.

### Choices of Each Method

Calibration of ORCA and AVOCADO, adding one group at a time to the authors' values:

| Values | ORCA | AVOCADO |
|---|---|---|
| Authors' values | 93.8 / 80.8 | 86.7 / 65.0 |
| Angular bias and noise | 96.7 / 84.2 | 89.5 / 72.5 |
| Neighborhood (ORCA: 3 m) | 82.8 / 58.3 | |
| Angular and neighborhood | 92.1 / 76.7 | |
| **Angular, neighborhood, and horizons (benchmark)** | **96.8 / 90.8** | **93.9 / 83.3** |
| Benchmark, without the angular bias and noise | | 92.1 / 79.2 |
| Benchmark, with a sensing range of 10 m | | 91.9 / 75.8 |
| Authors' values, with plain ORCA responsibility (`const_alpha = 0.5`) | | 78.8 / 50.0 |

A shorter neighbor distance only helps ORCA together with the shorter horizon. In AVOCADO the
sensing range of the paper (2.5 m) gives a better result than 10 m. AVOCADO is not
reproducible: a second run of the same configuration gave 93.7 / 81.7.

DD-AVOCADO, with and without the calibration, and changing one thing at a time in the authors' values
(the isolated changes were not repeated over the calibration):

| Values | DD-AVOCADO | Collisions per episode |
|---|---|---|
| **Calibration of AVOCADO (benchmark)** | **92.5 / 89.2** | 0.00 |
| Authors' values | 81.8 / 67.5 | 0.00 |
| Authors' values, with plain ORCA responsibility (`const_alpha = 0.5`) | 82.0 / 70.0 | 0.00 |
| Authors' values, with radius factor 1.0 instead of 1.1 | 84.1 / 71.7 | 0.01 |
| Authors' values, with `error_max = 0.03` m (the value of Fig. 2) | 62.8 / 28.3 | 0.18 |

Like AVOCADO, it is not reproducible: another run of the configuration of the benchmark gave
93.4 / 90.8. In both runs there was no collision, and the scenarios with the lowest success were the
same ones: `NO_env1`, `NO_NH_env1`, and `NH_env4`.

Heter-CA, changing one thing at a time. It is deterministic:

| Values | Heter-CA | Collisions per episode |
|---|---|---|
| **As written in the article (benchmark)** | **50.0 / 2.5** | 0.16 |
| `rightmost` (text of section IV-C) | 51.6 / 4.2 | 0.19 |
| Radius factor 1.0 instead of 1.1 | 51.8 / 7.5 | 0.37 |
| `fov_depth = 3` m | 40.0 / 8.3 | 0.20 |
| `ignore_robots` (the LiDAR discards the robots that communicate) | 74.4 / 35.0 | 0.53 |
| `ignore_robots` and radius factor 1.0 | 74.1 / 37.5 | 0.87 |

`ignore_robots` is the only open point of Heter-CA that changes the result much. The article
supports both readings. In favor of the one used: Algorithm 3 uses every reading of the LiDAR, and
the angle test of Algorithm 4 only makes sense if the LiDAR sees the robots. In favor of the other:
O is defined as the "set of static obstacles", and in the group swap of Fig. 10(b) one robot of each
pair goes straight while the other deviates within its field of view.

Other choices:

| Method | Choice | Result |
|---|---|---|
| ORCA, authors' values | radius factor 1.0 instead of 1.1 (a touch counts as a collision) | 73.3 / 43.3 instead of 93.8 / 80.8 |
| DWA | default values | 9.9 / 0.0 |
| DWA | no acceleration limit | 7.5 / 7.5 |
| DWA | weights 0.2, 0.4, 0.4 | 7.7 / 0.0 |
| DWA | weights 0.2, 0.4, 0.4 and no acceleration limit | 78.9 / 41.7 |
| RL-RVO | default values (edges of the polygons, current velocity) | 86.9 / 43.3 |
| RL-RVO | collision time for the last action, as in the authors' code | 73.9 / 28.3 |
| RL-RVO | polygons as bounding circles | 80.2 / 47.5 |

Hybrid-RL, changing the sub-policies. The last columns are the share of the decisions, before the
arrival, taken by the PID and by the safe policy:

| Values | Hybrid-RL | Collisions per episode | PID | Safe policy |
|---|---|---|---|---|
| **Complete Algorithm 2 (benchmark)** | **90.3 / 64.2** | 0.25 | 27% | 10% |
| Without the safe policy (`r_risk: null`) | 88.1 / 63.3 | 0.36 | 26% | |
| Without the PID in open space (`r_safe: null`) | 92.0 / 68.3 | 0.23 | 8% | 11% |
| Without both: the network and the PID near the goal | 91.2 / 67.5 | 0.28 | 8% | |
| Without both, gains of the PID `k_v = 1`, `k_w = 1` | 91.0 / 66.7 | 0.25 | 10% | |
| Without both, gains of the PID `k_v = 3`, `k_w = 5` | 90.5 / 61.7 | 0.27 | 7% | |
| Complete Algorithm 2, as printed in Table 2 (`r_safe = 0.1`, `r_risk = 0.8`) | 30.0 / 9.2 | 3.94 | 17% | 83% |
| Only the network (`hybrid: false`) | 64.4 / 13.3 | 0.26 | | |
| Only the network, goal tolerance of 0.5 m and only `v = 0`, as in `circle_test.py` | 85.6 / 55.0 | 0.26 | | |
| Only the network, scans 0.2 s apart | 67.3 / 20.8 | 0.33 | | |
| Only the network, ranges reduced by what the radius of the robot exceeds 0.17 m | 64.3 / 15.0 | 0.07 | | |
| Only the network, `v` limited to the distance to the goal (1/s) | 70.4 / 25.8 | 0.28 | | |

All the 1027 arrivals measured with the complete algorithm were driven by the PID: what the method gains
over its network is the arrival. The differences between the versions with the hybrid control are small
in the mean; the PID in open space costs some success (it goes straight while nothing is within 0.8 m)
and the safe policy recovers it. The gains of the PID change the result little (measured without both).
The values printed in Table 2 cannot be the ones the authors used: with them the network is never chosen.

## Expected Failures

The benchmark looks for the limitations of the methods. These are known, and none of them is
corrected with parameters.

**DWA in teams of robots.** The method was made for one robot among obstacles seen by its
sensors. It does not predict motion, so another robot is an obstacle standing still at its
current position. A velocity is admissible if the robot can stop before that position, but
when two robots approach each other both positions change: each one brakes assuming that
the other does not move, and the distance they need is the sum of both. At 0.5 m/s², a
robot at 1 m/s needs 1 m to stop; two of them, face to face, need 2 m. Besides, `alpha = 0.8`
keeps the robot pointed at the goal, and the authors themselves say that "a high heading
weight forces the robot to approach objects very closely before turning away". In numbers:

- Without obstacles, the team meets in the middle and collides: 0.6% of individual success
  and 6.4 robot-robot collisions per episode.
- With obstacles, the robots mostly stop and wait: 15.5%, with 2.2 robot-robot collisions and
  0.1 collisions with static obstacles per episode. Avoiding what stands still, which is what
  the method was made for, works.
- The authors recommend a smaller `alpha` in "wide and populated hallways". It only helps
  together with the removal of the acceleration limit of their robot (table above), and even
  then DWA stays below every other geometric planner and HPSTN.

**RL-RVO with obstacles.** The policy was trained "through the circle scenario only", with up
to ten circular robots and no obstacle (`obs_mode: 0` in `pre_train.txt`). Without obstacles
it reaches 94.9 / 71.1; with them, 82.2 / 26.7, with 0.8 collisions with static obstacles per
episode. The representation of the polygons, which the original observation does not have,
changes where it fails:

| Polygons as | All | Without obstacles | Scattered obstacles | Corridors and walls | Noise (scenario 5) |
|---|---|---|---|---|---|
| edges (benchmark) | 86.9 / 43.3 | 95.3 / 74.3 | 82.4 / 25.0 | 86.2 / 44.0 | 80.7 / 6.7 |
| bounding circles | 80.2 / 47.5 | 95.3 / 74.3 | 86.4 / 43.3 | 44.2 / 20.0 | 96.0 / 73.3 |

Corridors and walls are `NO_COR_env1`, `COR_env1`, `NO_NH_env2`, `NH_env2`, and `NH_env3`. With
the bounding circle of a long wall the robot sees the passage as blocked. The scenarios with
noise are also part of the scattered ones.

**Hybrid-RL: the network needs the PID, and robots still collide or stop.** In the training of the weights, a
robot that arrives leaves the episode, and arriving means being within 0.5 m of the goal. The network
never learned what to do from there on, and it cannot stop. Near the goal (between 0.2 and 1 m) it
commands a median of 0.82 m/s and `w` is limited to 1 rad/s, so the robot turns with a radius of at
least 0.8 m, four times the tolerance: if it misses the 0.2 m circle, it orbits the goal until the end
of the episode. Measured with only the network, in 22 scenarios with 3 episodes each (678 robots), 241
did not arrive: 165 (68%) ended orbiting the goal, with a median turning radius of 0.95 m, 38 collided,
32 were still on the way, and 6 had passed by it and gone away. The PID solves the orbits. Of
the 1230 robots of the benchmark, 125 did not arrive: 57 collided, and the other 68 were all stopped for
more than 2 s at some moment, as in 86% of the episodes (65% with only the PID near the goal).

| | All | Without obstacles | Scattered obstacles | Corridors and walls | Noise (scenario 5) |
|---|---|---|---|---|---|
| Hybrid-RL (benchmark) | 90.3 / 64.2 | 96.9 / 82.9 | 84.1 / 45.0 | 96.0 / 84.0 | 96.0 / 73.3 |
| only the network and the PID near the goal | 91.2 / 67.5 | 96.7 / 80.0 | 86.9 / 55.0 | 94.0 / 80.0 | 92.0 / 46.7 |
| only the network | 64.4 / 13.3 | 70.6 / 20.0 | 57.2 / 0.0 | 72.8 / 36.0 | 73.3 / 0.0 |

The worst scenarios are `NH_R8_env0` and `NH_env4` (60% of the robots arrive in both, and all of them in
no episode). In `NH_R8_env0` the robots collide with each other (1.4 times per episode), which does not
happen without the PID in open space (95% arrive). In the former `NH_env4`, where every robot had a
radius of 0.3 m instead of 0.2 m, what helps are the safe policy and the PID in open space together: 60% arrive,
against 26% with only the first, 6% with only the second, and 10% with neither.

**Deadlocks of DD-AVOCADO.** In the 24 scenarios (5 episodes each) it has **no collision at all**, not even
with communication noise (in 100 episodes of `_high` there are 0.03 per episode): the slack `2 error_max` (0.2 m) is twice the noise of `_high`
([measured below](#why-dd-avocado-resists-the-noise-and-avocado-does-not)). What fails is the arrival, by deadlock: 31% of the episodes have a robot stopped for more than 2 s. With the authors'
values they are 58%, and 86% of the ones without obstacles.

| | All | Without obstacles | Scattered obstacles | Corridors and walls | Noise (scenario 5) |
|---|---|---|---|---|---|
| DD-AVOCADO (benchmark) | 92.5 / 89.2 | 84.1 / 82.9 | 94.3 / 88.3 | 100 / 100 | 100 / 100 |
| with the authors' values | 81.8 / 67.5 | 75.9 / 65.7 | 77.7 / 55.0 | 100 / 100 | 98.0 / 86.7 |

The calibration solves the circles of scenario 0 (all the robots arrived in every episode). Most of
what is left is in the crowd of scenario 1 without obstacles and differential or mixed robots (`NO_NH_env1`
and `NO_env1`, 60% and 20% of the episodes) and in `NH_env4` (20%).

With the authors' values, the symmetry is the main reason. In the circle of scenario E5 of the article, with random goals, as
the article does, the 10 robots arrived in 8 of 8 runs, in at most 16 s; with antipodal goals, in
only 4 of 8, and in more than 58 s. The discs it sees have 0.32 m instead of 0.2 m and lock in a ring,
as the ones of NH-ORCA, and the rectangle leaves only 0.095 m/s to each side. The angular deviation
of the calibration of AVOCADO breaks that symmetry. The adaptation, on the other hand, does not show
with the authors' values: with plain ORCA responsibility the result is the same within chance.

**Heter-CA stops.** Almost every episode (99%) has a robot stopped for more than 2 s. In 7 scenarios
with 2 episodes each (128 robots), of the 75 that did not arrive, 56 were stopped at the end, 13 were
moving, and 6 had collided. The equations have a fixed point: an obstacle exactly at the side
(θ_obs = ±90°) gives `w = 0`, and with `r_obs + r ≥ d_obs` it gives `v = 0` (equation 13), so the
robot stays there forever. Of those 56 robots, 48 were at that point at the end (`K ≥ 1`, obstacle
within 5° of the side, and `|w| < 0.1` rad/s in the last 2 s), 6 were stopped with `K < 1`, and 2 were
still turning.

| | All | Without obstacles | Scattered obstacles | Corridors and walls | Noise (scenario 5) |
|---|---|---|---|---|---|
| Heter-CA | 50.0 / 2.5 | 62.7 / 8.6 | 42.0 / 0.0 | 51.5 / 0.0 | 52.0 / 0.0 |
| with `ignore_robots` | 74.4 / 35.0 | 96.1 / 77.1 | 63.6 / 20.0 | 70.2 / 12.0 | 54.0 / 0.0 |

- *Robots side by side.* Each one is an obstacle in the LiDAR of the other. Discarding those
  readings solves almost all the scenarios without obstacles.
- *Walls.* The size of an obstacle is estimated from its angular width (equation 12). A wall seen
  under 80° has an estimated radius of 0.84 times its distance, so `K ≥ 1` as soon as it is nearer than
  about six radii of the robot, and the robot stops in the middle of a corridor. The article declares
  that the method does not work well among dense and irregular obstacles.
- *A deeper field of view does not help*: with 3 m it sees more walls and gets worse (40.0 / 8.3).
- *Final mode.* Within 1 m of the goal nothing is avoided.

**NH-ORCA and ORCA deadlocks.** Neither guarantees that the goal is reached. Remark 5 of the
NH-ORCA paper says it, and in some circles without obstacles the robots lock in a ring in
which their enlarged discs (1.1 r + E) touch.

**Localization error.** The results with noise in this file were measured before the localization error
existed (exact own position). `--localization-std-levels 0 0 0` reproduces that condition.

**Communication noise.** The radius factor 1.1 enlarges each robot by 0.02 m, less than the
noise of `_medium` (0.05 m) and `_high` (0.10 m), so the planners that rely on the communicated
positions collide: in the three noisy scenarios, ORCA has 81.3 / 60.0 and AVOCADO 88.0 / 66.7 (63.3 /
20.0 with the former `time_horizon_obst` of 3 s).
With a margin of 0.1 m in place of the factor, the authors' values of ORCA reach 100 / 100 in
those scenarios, but S-ORCA and NH-ORCA get worse in the mean of the 24 scenarios (68.8 / 41.7
and 85.3 / 74.2, instead of 92.5 / 79.2 and 94.0 / 82.5). The benchmark keeps the factor.

### Why DD-AVOCADO resists the noise and AVOCADO does not

The main cause is the margin. DD-AVOCADO enlarges every agent by `error_max` (0.1 m) to make room for
the tracking error, and that room also absorbs the error of the communicated positions. Measured on
2026-11-30 with 20 episodes per scenario and `time_horizon_obst` of 3 s
(individual / episode success, in %):

| | No noise (`env5`) | `_medium` (0.05 m) | `_high` (0.10 m) |
|---|---|---|---|
| AVOCADO | 92.0 / 80.0 | 64.5 / 10.0 | 41.0 / 5.0 |
| AVOCADO, every radius enlarged by 0.1 m more | 99.0 / 90.0 | 99.5 / 95.0 | 100 / 100 |
| DD-AVOCADO | 98.5 / 95.0 | 100 / 100 | 99.0 / 95.0 |
| DD-AVOCADO, without the enlargement of the radii | 88.5 / 55.0 | 55.0 / 5.0 | 34.5 / 0.0 |
| DD-AVOCADO, without the rectangle `P_AHV` | 100 / 100 | 98.5 / 90.0 | 95.5 / 80.0 |
| ORCA | 100 / 100 | 86.0 / 55.0 | 64.0 / 15.0 |
| ORCA, every radius enlarged by 0.1 m more | 100 / 100 | 100 / 100 | 99.0 / 90.0 |

Without the enlargement DD-AVOCADO is as fragile as AVOCADO, and with it AVOCADO and ORCA are as robust as
DD-AVOCADO. The margin was not designed for this: it is a side effect of the treatment of the kinematics.
The rectangle `P_AHV` helps less, in the highest noise. The adaptation makes no difference in AVOCADO
(`const_alpha = 0.5`: 90.5 / 70.0, 65.0 / 10.0, and 39.0 / 5.0); in DD-AVOCADO it was not isolated.

### Narrow passage (scenario 4)

The dimensions are the ones of the code of HPSTN. The geometric planners aim straight at the goal and none
of the methods plans a path, so a robot pushed away from the door goes on against the wall and stays there.
In 10 episodes of the new scenario (with `time_horizon_obst` of 3 s), of the robots that neither arrived nor
collided, the ones stopped against the wall were all of NH-ORCA (17), AVOCADO (6), and ORCA (4), and 35 of
the 41 of S-ORCA. The ones of DD-AVOCADO were mostly in the door (36 of 46).

### Other limitations

**S-ORCA outside its kinematic model.** The paper assumes wheels that turn backward. The
robots of the benchmark do not reverse and turn at most at 1.5 rad/s, so S-ORCA is the only
method with kinematic violations.

## How to Change a Value

| What | Where |
|---|---|
| Calibrated values of ORCA, AVOCADO, and DD-AVOCADO | `calibrated` in [`conf/methods/orca.yaml`](./methods/orca.yaml) and [`avocado.yaml`](./methods/avocado.yaml) (DD-AVOCADO uses the second) |
| Any other parameter of a method, in every run | `parameters` in `conf/methods/<name>.yaml` ([fields](./methods/README.md#fields)) |
| Authors' values (defaults of each class) | `src/vo.py`, `src/rvo.py`, `src/orca.py`, `src/avocado.py`, `src/sorca.py`, `src/nhorca.py`, `src/ddavocado.py`, `src/dwa.py`, `src/heterca.py` |
| Radius factor | `RADIUS_FACTOR` in [`src/adapter.py`](../src/adapter.py); `--radius-factor` (`radius_factor` in the run YAML) for a single run |
| RL-RVO (defaults) | `RLRVOConfig` in [`src/nn/rlrvo/rl_rvo_policy.py`](../src/nn/rlrvo/rl_rvo_policy.py) |
| HPSTN | `src/nn/hpstn/models/<checkpoint>/config.yaml` |
| Hybrid-RL (defaults) | `HybridRLConfig` in [`src/nn/hybridrl/hybrid_rl_policy.py`](../src/nn/hybridrl/hybrid_rl_policy.py) |
| Limits and size of the robots, time step | YAMLs of `environments/benchmark/` |

To change a parameter of a method in a single run, without editing any file:

```python
from src.bench import BenchmarkConfig, BenchmarkRunner

config = BenchmarkConfig(
    method="dwa",
    scenarios=("NH_env3",),
    episodes=1,
    max_steps=100,
    goal_tolerance=0.2,
    controller_options={"planner": {"alpha": 0.2, "beta": 0.4, "gamma": 0.4}},
    output_path="output_dir/BENCHMARK/dwa/weights.json",
)
BenchmarkRunner(config).run()
```

Each results file records the configuration of the run, with the calibrated values in
`config.planner_calibration`, the fixed ones of the YAML in `config.planner_parameters`, and the
changes above in `config.controller_options`.
