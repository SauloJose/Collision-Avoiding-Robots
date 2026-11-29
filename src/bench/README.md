# Benchmark: Methods, Scenarios, and Metrics

This document describes the methods registered in the benchmark runner
(`src/bench/controllers.py` and `src/bench/benchmark.py`): where each one comes from and
with which parameters it runs, which scenarios it supports, how teams that mix
omnidirectional and differential robots are driven, how measurement errors are modeled,
and what each metric means.

Every method follows its authors: the paper's equations, the official code when there is
one, and the authors' parameter values. The exception is the neighborhood, the horizons, and
the angular deviation of `orca` and `avocado`, which are
[calibrated](#calibrated-values-orca-and-avocado) for circular scenarios. What each
implementation had to decide on its own is listed in [Method Details](#method-details).

For command-line usage and output files, see
[`projects/BENCHMARK/README.md`](../../projects/BENCHMARK/README.md). For the contents of
each YAML, see [`environments/README.md`](../../environments/README.md).

## Summary

| Method | Authors | Implementation | Plans in | What it knows about the world |
|---|---|---|---|---|
| `vo` | Fiorini and Shiller, 1998 | `src/vo.py` | omni | Circles, polygons, and the velocity of everything that moves |
| `rvo` | van den Berg, Lin, and Manocha, 2008 | `src/rvo.py`, port of RVO Library 1.1.1 | omni | Same |
| `orca` | van den Berg et al., 2011 | `src/orca.py`, port of RVO2 | omni | Same |
| `avocado` | Martinez-Baselga et al., 2025 | Authors' C++ library through `src/avocado.py` | omni | Same; static circles as circumscribed 16-sided polygons |
| `sorca` | Snape et al., 2010 (ORCA-DD) | `src/sorca.py` | diff | Same, as ORCA |
| `nhorca` | Alonso-Mora et al., 2010 | `src/nhorca.py` | diff | Same, as ORCA |
| `dwa` | Fox, Burgard, and Thrun, 1997 | `src/dwa.py` | diff | Circles and polygons; everything that moves is taken as still |
| `rlrvo` | Han et al., 2022 | Authors' network, `src/nn/rlrvo/` | diff | Circles and wall segments within 4 m, at most five |
| `hpstn` | ZCBao/hpstn | Authors' network, `src/nn/hpstn/` | diff | LiDAR for obstacles, communication for the other robots |
| `rlraw` | Long et al., 2018 | Authors' network, `src/nn/rlraw/` | diff | LiDAR only |

"Plans in" is the kinematics of the commands a method returns: `omni` methods return
`[forward, lateral]` in the robot body frame and `diff` methods return `[v, w]`. Every
robot of a scenario must accept commands in that kinematics; otherwise the runner raises
an explicit error instead of silently switching the controller. The YAMLs that mix both
satisfy this through the [onboard converter](#mixed-kinematics-scenario-1).

The seven geometric planners share one adapter (`src/adapter.py`), which reads the world
through `src/scene.py`. Robots and moving obstacles are discs; a rectangular robot is the
disc of its bounding radius. The planners see those discs **10% larger**
(`RADIUS_FACTOR = 1.1`): the papers only guarantee zero distance between discs, and here a
touch caused by rounding already counts as a collision. The value is the one AVOCADO's
authors use for their method and for their ORCA baseline. The DRL policies see the real
radii.

## Scenario Selection

Without `--scenarios`, each method runs the 24 scenarios of its type. `--environment N` keeps
only the ones of environment `N`.

| Environment | Holonomic (`orca`, `rvo`, `vo`, `avocado`) | Non-holonomic and DRL (`sorca`, `nhorca`, `dwa`, `rlrvo`, `hpstn`, `rlraw`) |
|---|---|---|
| 0 | `NO_H_R{6,8,10,14}_env0`, `H_R{6,8,10,14}_env0` | `NO_NH_R{6,8,10,14}_env0`, `NH_R{6,8,10,14}_env0` |
| 1, one kinematics | `NO_H_env1`, `H_env1` | `NO_NH_env1`, `NH_env1` |
| 1, mixed kinematics | `NO_env1`, `env1`, `NO_C_env1`, `C_env1`, `NO_COR_env1`, `COR_env1` | the same six |
| 2 | `NO_env2`, `H_env2` | `NO_NH_env2`, `NH_env2` |
| 3 | `H_env3` | `NH_env3` |
| 4 | `H_env4` | `NH_env4` |
| 5 | `H_env5`, `H_env5_{low,medium,high}` | `NH_env5`, `NH_env5_{low,medium,high}` |

`--scenarios` accepts any name above, the other YAMLs of `environments/benchmark/cenario*/`
(such as `env6`, the warehouse), or a YAML path, without filtering by method type.

## Mixed Kinematics (Scenario 1)

Each method plans in a single kinematics, but the six mixed YAMLs of scenario 1 and `env6`
have omnidirectional **and** differential robots. Each robot whose kinematics is not the
method's gets an **onboard converter**
([`src/onboard_converter.py`](../onboard_converter.py)), which plays the role of the
low-level velocity controller of a real robot:

```text
method --[command in the method's kinematics]--> converter --[robot command]--> IR-Sim
```

The converter replaces `robot.kf`, IR-Sim's extension point for kinematics, so the team
looks homogeneous to the method (`kinematics`, `velocity`, `vel_min`, and `vel_max` are
those of its own kinematics). Planners, policies, observation adapters, and sensors need
no special case. The motion is still integrated by the kinematics of the YAML, within the
limits of the YAML. The benchmark turns it on by creating the environment with
`IRSimGymEnv(..., command_kinematics="omni" | "diff")`; converters are installed every time
the simulator is created, so each episode starts from a clean state.

| Method type | Converted robots | Conversion |
|---|---|---|
| Holonomic | diff | **Controlled point.** The requested velocity is imposed on a point `LOOKAHEAD = 0.1 m` ahead of the axle: `v = forward`, `w = lateral / LOOKAHEAD`. If `[v, w]` exceeds the limits, both are reduced by the same factor, which preserves the direction of motion. If the point would have to move backward and the robot cannot reverse, the robot turns in place. |
| Non-holonomic and DRL | omni | **Unicycle motion.** The robot moves forward with `v` while its heading is integrated with `w`. IR-Sim's `omni` model has no yaw, so the converter adds it, limited to the largest `w_max` of the differential robots in the scenario. |

Properties, checked by `src/test_onboard_converter.py`:

- A differential robot never leaves its real limits, and its center deviates at most
  `LOOKAHEAD` from the requested straight path, for any requested direction. The geometric
  planners see it with its radius enlarged by that tracking error, as NH-ORCA does with
  its `E`.
- An omnidirectional robot commanded with `[v, w]` moves exactly as IR-Sim's differential
  model would.
- Scenarios without mixed kinematics are not affected in any way.
- Planners see the velocity a converted robot actually executed, not the one they
  requested.

How to read the results of the mixed scenarios:

- `kinematic_violation_rate` (VC) compares the method's own command with the limits of the
  method's kinematics, before any clipping. `kinematic_violation_rate_native` restricts it
  to the robots without a converter.
- `adapter_saturation_rate` is the fraction of non-null converted commands that had to be
  reduced to fit the real robot. It measures the mismatch between the method's motion
  model and the robot, so it is reported apart from the VC. It is always zero for
  non-holonomic methods, because an omnidirectional robot can execute any `[v, w]` within
  the limits.
- For a non-holonomic method, the omnidirectional robots behave as differential ones. They
  keep the limits of their own YAML, so they may also reverse (`vel_min[0] = -1.5`, while
  the differential robots have `0`).

## Error Modeling (Sensors and Communication)

The benchmark separates **controller perception** from **metric evaluation**.
`MetricCollector` (`src/bench/metrics.py`) always queries the true state of `env.sim` to
record collisions, clearance, and arrivals. There are two independent error sources, and
every method receives the ones that correspond to what it senses:

| Error source | Methods |
|---|---|
| Communication noise (state of the other robots and of the moving obstacles) | `vo`, `rvo`, `orca`, `avocado`, `sorca`, `nhorca`, `dwa`, `rlrvo` |
| LiDAR noise | `rlraw` |
| Both | `hpstn` (LiDAR for obstacles, communication for robots) |

### 1. LiDAR noise

Each beam is perturbed with a Gaussian of standard deviation `std` (m) of the scenario
YAML, defined only for scenario 5: `low` 0.01, `medium` 0.05, `high` 0.15. HPSTN reads
IR-Sim's own sensor; if the YAML has none, its adapter creates a noise-free one. RL-RAW
casts its own 512 beams over the true geometry and adds the same `std`, with IR-Sim's
generator. The YAMLs also set `angle_std`, but IR-Sim 2.11 does not use that parameter.

### 2. Communication noise

- **Perceived position:** independent Gaussian noise per axis,
  $\text{pos}_{\text{perceived}} = \text{pos}_{\text{true}} + \mathcal{N}(0, \text{pos\_std}^2)$,
  with `pos_std` given by the scenario suffix: `low = 0.02 m`, `medium = 0.05 m`,
  `high = 0.10 m`, and `0` without a suffix. These values are provisional: they have not
  been calibrated against the LiDAR noise above.
- **Perceived velocity:** finite difference of consecutive perceived positions, smoothed
  by an exponential moving average (`vel_alpha`, default `0.3`; `1.0` disables the
  filter). It starts at zero in each episode.
- **Scope:** each robot has its own noisy view. Its own state and the static obstacles
  (known map) stay exact, and so do the goals, radii, and headings of the others. A
  differential planner knows only the position and velocity of another robot, so it
  assumes that robot is not turning.

`--perception off` disables the communication noise, and `--perception-pos-std` sets it
for every scenario of the run.

### Reproducibility

- The first seed of a scenario is derived from its name (without the noise suffix), so it
  does not depend on the order of the list and the noise variants are paired. The
  perception noise, the start displacement, and the random choices of the planners use
  separate generators, all seeded by the episode.
- **Start displacement.** Starts and goals are fixed in the YAMLs and most methods are
  deterministic, so without it every episode of a scenario would be the same. Each start
  is displaced by a random vector of at most `--start-jitter` (default 0.05 m), the same
  for every method. Goals and headings do not change, and a displacement that would create
  a contact is drawn again. `--start-jitter 0` disables it.
- AVOCADO's library adds its own noise to the perceived velocities with
  `std::random_device`, which cannot be seeded: its runs are not identical to each other.

## Metrics

| Metric | Definition |
|---|---|
| Episode success | Every robot reached its goal (`goal_tolerance`) within the horizon, with no collision. |
| Individual success | Fraction of robots that reached their goal with no collision. |
| Collisions per episode | Unique contact events (a robot-robot contact counts once), split into robot, static, and dynamic. A robot that collides stops for the rest of the episode (IR-Sim's default `collision_mode: stop`). |
| Arrival time / completion time | Mean over the robots / slowest robot. A robot that does not arrive counts with the horizon (`max_steps * step_time`). |
| Distance, speed | Path length until arrival, and path length divided by the active time. |
| Minimum clearance | Smallest shape-to-shape distance of the whole episode (0 = contact). |
| Freeze | Time below `velocity_epsilon` while away from the goal. An episode has a freeze incident if one robot stays frozen for longer than `deadlock_time`. |
| Kinematic violation (VC) | Fraction of decisions, up to arrival, whose command is outside `[vel_min, vel_max]` (or above the acceleration limit, if configured), before any clipping. |
| Decision time | Wall time of one `act()` call for the whole team: median and 95th percentile. |

Rates are fractions without standard deviation; the other metrics are mean and standard
deviation between episodes. The clearance uses exact circles and rectangles. Every method
but `sorca` plans inside the robot limits, so their VC is zero by construction.

---

## Method Details

For each method: what the authors define, with their values, and **what is ours**: the
choices the authors do not make or that the benchmark requires. All the values are
constructor parameters, and `BenchmarkConfig.controller_options["planner"]` overrides
them. `src/test_methods.py` checks each method against its reference.

Common to the planners below: `v_max` is the speed limit of the robots, also used as the
preferred speed, and `dt` is the time step of the YAML.

### Calibrated Values (`orca` and `avocado`)

These two run with values calibrated in the circular scenarios, kept in a single table
(`CALIBRATED` in `src/bench/controllers.py`) and saved in every results file
(`config.planner_calibration`). The defaults of `PyORCA` and `PyAVOCADO` are still the
authors'; S-ORCA and NH-ORCA, which are built on ORCA, are not affected.

| Parameter | `orca`: authors | `orca`: benchmark | `avocado`: authors | `avocado`: benchmark |
|---|---|---|---|---|
| Neighbor distance | 15 m | 3 m | 2.5 m | 2.5 m |
| Maximum number of neighbors | 10 | 10 | 15 | 14 |
| Horizon, agents | 5 s (10 s in `Circle.cc`) | 1 s | 2.5 s | 1 s |
| Horizon, static obstacles | 5 s (10 s in `Circle.cc`) | 1 s | 2.5 s | 3 s |
| Angular bias `b0` | none | 0.10 rad | none | 0.15 rad |
| Angular noise | none | 0.02 rad | none | 0.02 rad |

- **Angular deviation.** The preferred velocity is rotated by `bias + noise`, with
  $\text{bias} = \text{clip}(b_0 / \sqrt{N/10},\ 0.03,\ b_0)$ for a team of $N$ robots. All
  robots deviate to the same side, so the exchange of positions in a circle becomes a
  roundabout. The noise is $0.02 \sin(12.9898\,x + 78.233\,y)$ in `orca` (equations 42 and 43
  of `docs/ORCA.pdf`) and uniform in $[-0.02, 0.02]$, seeded by the episode, in `avocado`.
  ORCA has no such mechanism: AVOCADO's authors report that it deadlocks in every
  cooperative circle because of the symmetry.
- **Scale.** The authors' values belong to robots of other sizes. In radii of the robot
  traveled during one horizon at the preferred speed ($\tau v / r$), the RVO2 examples are at
  2.5 (`Blocks.cc`, r = 2 m) and 6.7 (`Circle.cc`, r = 1.5 m), AVOCADO at 12.5, and NH-ORCA
  at 14. With r = 0.2 m and v = 1.5 m/s, 1 s gives 7.5, inside that range, while the literal
  5 s would give 37.5. The same holds for ORCA's neighbor distance: 7.5 and 10 radii in the
  examples, 15 here, and 75 with the literal 15 m.
- The sensing range of AVOCADO (2.5 m, the limited sensing of its paper), its adaptation
  (`const_alpha = 100`), and its opinion parameters (Table I) are **not** changed.

[`conf/README.md`](../../conf/README.md) lists every parameter of every method next to the
authors' value.

### VO (`vo`)

Fiorini and Shiller, "Motion Planning in Dynamic Environments Using Velocity Obstacles,"
1998 ([DOI](https://doi.org/10.1177/027836499801700706)). At each step the robot takes the
velocities it can reach (RV), removes the velocity obstacles of everything around it, with
the velocity each one has now, and picks one of the remaining *reachable avoidance
velocities* (RAV). Only imminent collisions count, the ones before the horizon `t_h`.

- Heuristics of the paper: `MV`, the highest speed within an angle of the goal direction
  (default), and `TG`, the highest speed on the line to the goal. With `TG` a robot that
  faces a still obstacle slows down and never goes around it.
- Other robots are moving obstacles without reciprocity, which is the difference to RVO.
- **Ours:** `t_h = 5 s` (the horizon of the RVO2 examples), an MV angle of 90°, a polar
  grid of 15 speeds by 181 angles, the choice of the latest collision when no avoidance
  velocity is left, and no acceleration limit because the robots have none (`a_max`). The
  full text of the paper is not openly available; the definitions were checked against the
  [RVO paper](https://gamma-web.iacs.umd.edu/RVO/icra2008.pdf) (section III) and an
  [open-access article](https://www.mdpi.com/1424-8220/23/6/3039) that describes TG and MV.

### RVO (`rvo`)

[van den Berg, Lin, and Manocha, 2008](https://gamma-web.iacs.umd.edu/RVO/icra2008.pdf).
Each robot, independently, takes the velocity of lowest penalty
`w / tc(v') + |v_pref - v'|` among 250 samples of the speed disc. The time to collision
`tc` uses the reciprocal relative velocity `2v' - v_A - v_B` for robots and `v' - v_O` for
obstacles. The preferred velocity is null near the goal (`goal_tolerance`).

- Values of the official example of the
  [RVO Library 1.1.1](https://gamma.cs.unc.edu/RVO2/downloads/): 250 samples, `w = 7.5`,
  neighbors within 15 m, and at most 10. The candidate selection, the first sample
  (`v_pref`), the segment test, and the behavior in contact are ported from its
  `Agent.cpp`.
- **Ours:** static obstacles are penalized as any other object, as in the paper. The
  library only penalizes them when it is too late to brake, because there a roadmap goes
  around them. The samples are seeded by the episode.

### ORCA (`orca`)

[van den Berg et al., "Reciprocal n-Body Collision Avoidance"](https://gamma.cs.unc.edu/ORCA/publications/ORCA.pdf),
2011. Port of the authors' library, [RVO2](https://github.com/snape/RVO2), to Numba: agent
and obstacle half-planes, and the 2-D and 3-D linear programs, in which the obstacle
constraints are never relaxed. The tests compare it with the RVO2 code compiled inside
AVOCADO.

- Defaults of `PyORCA`, from the official examples with obstacles (`Blocks.cc`,
  `Roadmap.cc`): `t_h = t_h_obst = 5 s`, neighbors within 15 m, at most 10, and a
  perturbation of `1e-4` m/s in `v_pref` against perfect symmetry. The preferred speed
  decreases in the last second, as in `Circle.cc`. The paper gives no values.
- The benchmark replaces them by the
  [calibrated values](#calibrated-values-orca-and-avocado).
- **Ours:** a static circle is a disc with full responsibility and a hard constraint
  (RVO2 only has segments), a moving obstacle is a neighbor with full responsibility, and
  a robot whose only admissible velocity is zero stops, even if rounding makes the linear
  program look infeasible.

### S-ORCA (`sorca`)

[Snape et al., 2010](https://gamma.cs.unc.edu/ORCA-DD/ORCA-DD.pdf). ORCA applied to the
*effective center*, `D` ahead of the axle, with an effective radius `r + D`. The chosen
velocity becomes wheel speeds through `u = M(θ)⁻¹ v`.

- Values of the paper: `D = r`, wheel base `2r`, and the speed limit `v_max / √2`, the
  incircle of the attainable set, so the wheels never saturate. The ORCA values are the
  defaults of `PyORCA`, without the calibration.
- **Ours:** the goal of the effective center is the point where it will be when the robot
  center is at the goal (`goal + D (cos θ, sin θ)`).
- The paper assumes wheels free in `[-v_max, v_max]`, that is, a robot that reverses and
  turns at up to `v_max / r`. The robots of the benchmark do not reverse and turn at most
  at 1.5 rad/s: commands beyond that are clipped by the environment and counted in the VC.

### NH-ORCA (`nhorca`)

[Alonso-Mora et al., 2010](https://la.disneyresearch.com/wp-content/uploads/alonsomora10dars_paper1.pdf).
A differential robot follows a holonomic velocity with an error of at most `E`. ORCA is
solved for discs of radius `r + E`, with the solution restricted to the velocities the
robot can follow, and the result is mapped to `[v, w]` by equation 9.

- The set of allowed velocities (Theorem 2), its polygonal approximation `P_AHV,A` inside
  the linear program (Remark 2), the stepwise reduction of `E` when discs would overlap
  (Remark 4), the 3-D program when both regions are infeasible, and `v_opt` as the current
  holonomic velocity, which the robots communicate.
- Values of the experiments: `T = 0.35 s`, `τ = 7 s`, and `E = 1 cm` for e-pucks with a
  radius of 5 cm, that is, `0.2 r`.
- **Ours:** the linear and angular limits are independent, as in IR-Sim (`wheel_base = 0`);
  in the paper they are coupled by the wheels. A robot without reverse has only the
  velocities it follows by turning in place in the backward region. `E` is also reduced
  near obstacles. With noise, the velocity of the others is the perceived one.

### AVOCADO (`avocado`)

[Martinez-Baselga et al., 2025](https://arxiv.org/abs/2407.00507). The planner is the
[authors' library](https://github.com/dmartinezbaselga/AVOCADO), unmodified, driven as in
their `actors.py`: adaptive responsibility (`const_alpha = 100`; the library's default,
0.5, is plain ORCA), `v_pref` straight to the goal, static obstacles as polygons, and
moving obstacles as non-cooperative agents.

- Values of Table I: `a = 0.3`, `b = 0`, `c = 0.7`, `d = 2`, `κ = 14.15`, `ε = 3.22`,
  `δ = 0.57`; sensing range 2.5 m, `t_h = t_h_obst = 2.5 s`, 15 neighbors, and noise of up
  to `5e-4`. The authors tuned Table I with Bayesian optimization.
- The benchmark keeps Table I, the sensing range, the noise, and the adaptation, and replaces
  the number of neighbors and the horizons by the
  [calibrated values](#calibrated-values-orca-and-avocado), with an angular deviation.
- **Ours:** static circles as circumscribed 16-sided polygons and, with communication
  noise, one simulator per robot, because each one perceives a different world.

### DWA (`dwa`)

[Fox, Burgard, and Thrun, 1997](https://www.ri.cmu.edu/pub_files/pub1/fox_dieter_1997_1/fox_dieter_1997_1.pdf).
Circular trajectories, restricted to the admissible velocities (the robot can stop before
the obstacle on that curvature) and to the dynamic window. The chosen one maximizes the
smoothed sum of heading, clearance, and velocity. The heading is the one the robot would
have after braking, so it slows down near the goal. Section 5.3 is also implemented:
rotate-away mode and speed-dependent side clearance.

- Values of the paper: `α = 0.8`, `β = γ = 0.1`, 0.5 m/s², and 60°/s².
- **Ours:** the paper does not give the clearance of a free curvature nor the coefficient
  of the side clearance. With 3 m and 0.2 s, and the limits of the authors' robot, the
  implementation reproduces their experiments of Figs. 21 and 22 (0.80 and 0.59 m/s on
  average, against 0.72 and 0.65 m/s in the paper). The admissibility also discounts what
  the robot travels in the next step.
- The method is meant for one robot among obstacles seen by range sensors and does not
  predict motion: other robots are still obstacles at their current position. The paper
  recommends a smaller `α` in wide and populated environments; the benchmark keeps the
  value of the experiments.

### RL-RVO (`rlrvo`)

[Han et al., 2022](https://doi.org/10.1109/LRA.2022.3161699), checkpoint and network of
[rl_rvo_nav](https://github.com/hanruihua/rl_rvo_nav), run as in its `post_train.py`:
checkpoint of epoch 1000, at most five neighbors within 4 m, own radius inflated by 0.2 m,
increments added to the current velocity, and the original conversion to `[v, w]`. The
observation is a port of `rvo_inter.py`: robots are reciprocal records, circles are plain
ones, and polygon edges are line records clipped to the region, as the authors' line
obstacles. The risk of each record is computed "under the current velocity", as the paper
defines it; the code of the authors uses the velocity requested in the previous step.

- **Ours:** the authors' observation only has circles and lines, so the representation of the
  polygons by their edges is a choice of the benchmark. The angular velocity is limited on
  both sides; the original limits only `w > w_max`.

### HPSTN (`hpstn`)

Network, observation, and action conversion of [ZCBao/hpstn](https://github.com/ZCBao/hpstn),
checkpoint `O_HPSTN` by default. 180-beam LiDAR (180°, 5 m) for obstacles, communication
for at most five neighbors within 5 m, and three frames of history. Rectangular robots are
observed as polygons, as in the authors' environment (the checkpoints were trained with
circular robots only). Robots that arrived (0.1 m) or collided receive a zero command. An
incompatible sensor in the YAML raises an error.

### RL-RAW (`rlraw`)

[Long et al., 2018](https://arxiv.org/abs/1709.10082), network and `stage2` weights of
[rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance), run as in its
`circle_test.py`: the mean of the policy, the last three scans (one per step) of 512 beams
over 180° and 6 m, the goal in the robot frame, the current `[v, w]`, and commands clipped
to `v` in [0, 1] m/s and `w` in [-1, 1] rad/s. No controller other than the network drives
the robot to the goal.

- The network cannot stop by itself: `v` comes from a sigmoid, and in training a robot that
  arrives leaves the episode (`liveflag` in `ppo_stage2.py`). The benchmark stops it: within
  the goal tolerance the command is `[0, 0]` (the authors' test sets only `v` to zero).
- The authors' code accepts an arrival within 0.5 m (0.1 m in the paper). With the 0.2 m of
  the benchmark, a robot that misses the goal circles around it: it is a limitation of the
  method, not of the integration.
- **Ours:** the scan is cast over the true geometry of obstacles and robots, instead of
  Stage, with the noise of the YAML.

## Common Evaluation Limitations

- The benchmark clips every command to the action space before sending it to IR-Sim. The
  kinematic violation metric uses the command *before* clipping, so it may count commands
  the simulator never executed.
- The `stop` collision mode leaves a collided robot as a still obstacle that the
  reciprocal methods still take for a cooperative robot.
- The geometric planners know the map and the radius of everything, while the LiDAR-based
  policies do not.
- The full list of options is available with `python -m src.bench.benchmark --help`.

## Tests

From the repository root:

```powershell
python -m unittest src.test_methods                      # each method against its authors
python -m unittest src.test_onboard_converter            # mixed kinematics
python -m unittest src.bench.test_benchmark              # adapter, scenarios, runner, metrics
python -m unittest src.nn.test_observations              # RL-RAW and HPSTN observations
python -m unittest src.nn.rlrvo.test_rl_rvo_obs src.nn.rlrvo.test_rl_rvo_runner
```
