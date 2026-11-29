# Parameter Values of the Methods

Every parameter each method runs with in the benchmark (the defaults), next to the value the
authors use, when they publish one. The code is the source of these values; this file only
documents them, and [How to Change a Value](#how-to-change-a-value) says where each one is.

The last column of the tables tells where the benchmark value comes from:

| Status | Meaning |
|---|---|
| same | The authors' value. |
| calibrated | Replaced by a value calibrated in the circular scenarios. Only ORCA and AVOCADO have these. |
| adapted | The authors' value, converted to the robot or the simulator of the benchmark. |
| ours | The authors give no value, or the benchmark requires a choice. |

"Not given" means the text does not state the value. The theory behind each method is in
[`src/bench/README.md`](../src/bench/README.md#method-details).

- [Common Settings](#common-settings)
- Geometric planners: [VO](#vo), [RVO](#rvo), [ORCA](#orca), [AVOCADO](#avocado),
  [S-ORCA](#s-orca), [NH-ORCA](#nh-orca), [DWA](#dwa)
- Learned policies: [RL-RVO](#rl-rvo), [HPSTN](#hpstn), [RL-RAW](#rl-raw)
- [Scale of the Horizons](#scale-of-the-horizons)
- [Measured Effect of the Choices](#measured-effect-of-the-choices)
- [Expected Failures](#expected-failures)
- [How to Change a Value](#how-to-change-a-value)

## Common Settings

They are equal for every method and come from the scenarios or from the benchmark command
line (`python -m src.bench.benchmark`).

| Setting | Value | Where |
|---|---|---|
| Time step | 0.1 s | YAMLs |
| Circular robots | radius 0.2 m (0.3 m in scenario 4) | YAMLs |
| Rectangular robots | 0.65 m by 0.4 m; the geometric planners see the bounding disc (0.38 m) | YAMLs |
| Speed limits of omnidirectional robots | 1.5 m/s in each axis | YAMLs |
| Speed limits of differential robots | `v` in [0, 1.5] m/s, `w` in [-1.5, 1.5] rad/s | YAMLs |
| Acceleration limits | none | YAMLs |
| Episode length | 500 steps (50 s) | `--max-steps` |
| Goal tolerance | 0.2 m | `--goal-tolerance` |
| Start displacement | at most 0.05 m, drawn from the episode seed, equal for every method | `--start-jitter` |
| Radius factor of the geometric planners | 1.1, the value of AVOCADO's authors for their method and for their ORCA baseline | `RADIUS_FACTOR` in `src/adapter.py` |
| Communication noise | standard deviation of 0.02, 0.05, and 0.10 m in `_low`, `_medium`, and `_high` | `src/bench/perception.py` |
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
$b_0$ is `base_bias`, $N$ the number of robots, and $(x, y)$ the position of the robot
(equations 42 and 43 of [`docs/ORCA.pdf`](../docs/ORCA.pdf)).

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
| `time_horizon_obst` | 2.5 s (code) | 3 s | calibrated |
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
| `n_linear`, `n_angular` (grid of velocities) | not given | 16, 31 | ours |
| `goal_tolerance` | not given | 0.2 m | ours |
| Motion of the other robots | not predicted | not predicted | same |

`obstacle_range` and `side_clearance` were chosen on the authors' own experiments, outside
the scenarios of the benchmark: with the limits of RHINO, the implementation averages 0.80
and 0.59 m/s in the experiments of Figs. 21 and 22, against 0.72 and 0.65 m/s in the paper.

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

[ZCBao/hpstn](https://github.com/ZCBao/hpstn), checkpoint `O_HPSTN` and its `config.yaml`.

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

### RL-RAW

[Long et al., 2018](https://arxiv.org/abs/1709.10082), and
[rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance), `stage2` weights,
run as in its `circle_test.py`. The paper and the published code differ; the weights come from
the code.

| Parameter | Authors | Benchmark | Status |
|---|---|---|---|
| LiDAR beams and field of view | 512, 180° | 512, 180° | same |
| LiDAR range | 4 m (paper), 6 m (code) | 6 m | same (code) |
| Scans | 3 consecutive, one per step | 3 consecutive, one per step (0.1 s) | same |
| Action | mean of the policy (`circle_test.py`) | mean of the policy | same |
| Limits of `v` | [0, 1] m/s | [0, 1] m/s | same |
| Limits of `w` | [-1, 1] rad/s | [-1, 1] rad/s | same |
| Goal radius | 0.1 m (paper), 0.5 m (code) | 0.2 m, the tolerance of every method | adapted |
| Stop at the goal | training: the robot leaves the episode (`liveflag`); test: `v = 0` | `v = w = 0` | adapted |
| Robot | 0.44 m by 0.38 m (Stage) | the robots of the YAMLs | adapted |

The network cannot stop by itself: `v` is the output of a sigmoid, always positive, and in
training nothing happens after the arrival. The benchmark therefore stops the robot that
reached its goal. Until then only the network drives it; there is no final controller.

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
| **S-ORCA** | **benchmark** (effective radius `r + D`) | 0.4 | 1.06 | 5 | **13.3** | 37.5 |
| RVO | paper, Circle experiment | not given | not given | no horizon | no horizon | 8 |
| **RVO** | **benchmark** | 0.2 | 1.5 | no horizon | no horizon | **75** |
| **VO** | **benchmark** | 0.2 | 1.5 | 5 | **37.5** | unlimited |

With r = 0.2 m (every scenario but the 4th) and v = 1.5 m/s, one second corresponds to 7.5 radii, inside the range of the
published values (2.5 to 14). This is the argument for the calibrated horizons of ORCA and
AVOCADO.

**Declared limitation.** Only ORCA and AVOCADO were converted. NH-ORCA, S-ORCA, RVO, and VO
keep values in seconds and meters. Relative to the size and the speed of the robots, the
horizons of NH-ORCA and VO and the neighbor distances of NH-ORCA, S-ORCA, and RVO are longer
than in the original experiments, which tends to make these methods more conservative. The
distance matters less than the horizon here, because a team has at most 14 robots and each
one considers the 10 nearest.

## Measured Effect of the Choices

All the numbers of this section were measured on 2026-11-29 with the 24 default scenarios of
each method, 5 episodes per scenario, and the [common settings](#common-settings). They are
the mean individual success / the mean episode success, in %. With 5 episodes, differences of
one or two points are within chance.

With the default values:

| VO | RVO | ORCA | AVOCADO | S-ORCA | NH-ORCA | DWA | RL-RVO | HPSTN | RL-RAW |
|---|---|---|---|---|---|---|---|---|---|
| 92.6 / 79.2 | 89.4 / 75.8 | 96.8 / 90.8 | 93.9 / 83.3 | 92.5 / 79.2 | 94.0 / 82.5 | 9.9 / 0.0 | 86.9 / 43.3 | 97.0 / 83.3 | 64.4 / 13.3 |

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
| RL-RAW | goal tolerance of 0.5 m (the authors' code), in place of 0.2 m | 85.6 / 55.0 |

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

**RL-RAW near the goal.** In training, a robot that arrives leaves the episode, and arriving
means being within 0.5 m of the goal (in the code). The network never learned what to do from
there on, and it cannot stop. Near the goal (between 0.2 and 1 m) it commands a median of 0.82
m/s and `w` is limited to 1 rad/s, so the robot turns with a radius of at least 0.8 m, four
times the tolerance: if it misses the 0.2 m circle, it orbits the goal until the end of the
episode. In 8 scenarios with 3 episodes each (228 robots), 92.5% of the robots passed within
0.5 m of the goal, where the training ended, and 63.2% within 0.2 m. Of the 84 that did not
arrive, 80% passed between 0.2 and 0.5 m and 8 collided. The network navigates; what it does
not do is the last 0.3 m.

**NH-ORCA and ORCA deadlocks.** Neither guarantees that the goal is reached. Remark 5 of the
NH-ORCA paper says it, and in some circles without obstacles the robots lock in a ring in
which their enlarged discs (1.1 r + E) touch.

**Communication noise.** The radius factor 1.1 enlarges each robot by 0.02 m, less than the
noise of `_medium` (0.05 m) and `_high` (0.10 m), so the planners that rely on the communicated
positions collide: in the three noisy scenarios, ORCA has 81.3 / 60.0 and AVOCADO 63.3 / 20.0.
With a margin of 0.1 m in place of the factor, the authors' values of ORCA reach 100 / 100 in
those scenarios, but S-ORCA and NH-ORCA get worse in the mean of the 24 scenarios (68.8 / 41.7
and 85.3 / 74.2, instead of 92.5 / 79.2 and 94.0 / 82.5). The benchmark keeps the factor.

**S-ORCA outside its kinematic model.** The paper assumes wheels that turn backward. The
robots of the benchmark do not reverse and turn at most at 1.5 rad/s, so S-ORCA is the only
method with kinematic violations.

## How to Change a Value

| What | Where |
|---|---|
| Calibrated values of ORCA and AVOCADO | `CALIBRATED` in [`src/bench/controllers.py`](../src/bench/controllers.py) |
| Authors' values (defaults of each class) | `src/vo.py`, `src/rvo.py`, `src/orca.py`, `src/avocado.py`, `src/sorca.py`, `src/nhorca.py`, `src/dwa.py` |
| Radius factor | `RADIUS_FACTOR` in [`src/adapter.py`](../src/adapter.py) |
| RL-RVO | `RLRVOConfig` in [`src/nn/rlrvo/rl_rvo_policy.py`](../src/nn/rlrvo/rl_rvo_policy.py) |
| HPSTN | `src/nn/hpstn/models/<checkpoint>/config.yaml` |
| RL-RAW | `RLRAWConfig` in [`src/nn/rlraw/rl_raw_policy.py`](../src/nn/rlraw/rl_raw_policy.py) |
| Limits and size of the robots, time step | YAMLs of `environments/benchmark/` |

To change a parameter of a geometric planner in a single run, without editing any file:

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
`config.planner_calibration` and the changes above in `config.controller_options`.
