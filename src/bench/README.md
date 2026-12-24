# HeDCA-Bench: Methods, Scenarios, and Metrics

This folder is [HeDCA-Bench](../../README.md) itself. This document describes the methods
registered in the benchmark runner ([`conf/methods/`](../../conf/methods/README.md)): where
each one comes from and with which parameters it runs, which scenarios it supports, how teams
that mix omnidirectional and differential robots are driven, how measurement errors are
modeled, and what each metric means. The factor that each family of scenarios isolates is in
the [root README](../../README.md#what-hedca-bench-isolates).

Every method follows its authors: the paper's equations, the official code when there is
one, and the authors' parameter values. The exception is the neighborhood, the horizons, and
the angular deviation of `orca`, `avocado`, and `ddavocado`, which are
[calibrated](#calibrated-values-orca-avocado-and-ddavocado) for circular scenarios. What each
implementation had to decide on its own is listed in [Method Details](#method-details).

For command-line usage, configuration files (`--config`, read by `config_file.py`), and output
files, see [`projects/BENCHMARK/README.md`](../../projects/BENCHMARK/README.md). For the contents of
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
| `ddavocado` | Martinez-Baselga et al., 2026 | `src/ddavocado.py`, over `src/avocado.py` and the controller of `src/nhorca.py` | diff | Same, as AVOCADO |
| `dwa` | Fox, Burgard, and Thrun, 1997 | `src/dwa.py` | diff | Circles and polygons; everything that moves is taken as still |
| `heterca` | Chen et al., 2024 | `src/heterca.py` | diff | LiDAR (220°, 1.2 m) for obstacles, communication for the other robots |
| `rlrvo` | Han et al., 2022 | Authors' network, `src/nn/rlrvo/` | diff | Circles and wall segments within 4 m, at most five |
| `hpstn` | ZCBao/hpstn | Authors' network, `src/nn/hpstn/` | diff | LiDAR for obstacles, communication for the other robots |
| `hybridrl` | Fan et al., 2020 | `src/nn/hybridrl/`, over the network of a third-party implementation of Long et al., 2018 | diff | LiDAR only |

"Plans in" is the kinematics of the commands a method returns: `omni` methods return
`[forward, lateral]` in the robot body frame and `diff` methods return `[v, w]`. Every
robot of a scenario must accept commands in that kinematics; otherwise the runner raises
an explicit error instead of silently switching the controller. The YAMLs that mix both
satisfy this through the [onboard converter](#mixed-kinematics-scenario-1).

Each method is one YAML of [`conf/methods/`](../../conf/methods/README.md), read by `methods.py`: it
points to the file and the class and saves the configuration. The code of the runner does not name any
method, except the default of `--method`, so adding one does not change it.

The nine geometric planners share one adapter (`src/adapter.py`), which reads the world
through `src/scene.py`. Robots and moving obstacles are discs; a rectangular robot is the
disc of its bounding radius. The planners see those discs **10% larger**
(`RADIUS_FACTOR = 1.1`): the papers only guarantee zero distance between discs, and here a
touch caused by rounding already counts as a collision. The value is the one AVOCADO's
authors use for their method and for their ORCA baseline. The DRL policies see the real
radii.

## Scenario Selection

The scenarios of a run are listed in [`conf/scenarios.yaml`](../../conf/scenarios.yaml), by
environment, in the order they run; each name is a YAML of `environments/benchmark/cenario<N>/`.
Without `--scenarios`, each method runs the ones whose robots all have the kinematics of its
commands, and the ones that mix kinematics. The kinematics come from the YAML of each scenario,
so the list does not say which method runs what. `--environment N` keeps only the ones listed
under `N`. A new scenario is one more line in that file
([how to add one](../../environments/README.md#add-a-scenario)); the code does not change.

With the file of the repository, each method runs 30 scenarios:

| Environment | Holonomic (`orca`, `rvo`, `vo`, `avocado`) | Non-holonomic and DRL (`sorca`, `nhorca`, `ddavocado`, `dwa`, `heterca`, `rlrvo`, `hpstn`, `hybridrl`) |
|---|---|---|
| 0 | `NO_H_R{6,8,10,14}_env0`, `H_R{6,8,10,14}_env0` | `NO_NH_R{6,8,10,14}_env0`, `NH_R{6,8,10,14}_env0` |
| 1, one kinematics | `NO_H_env1`, `H_env1` | `NO_NH_env1`, `NH_env1` |
| 1, mixed kinematics | `NO_env1`, `env1`, `NO_C_env1`, `C_env1`, `NO_COR_env1`, `COR_env1` | the same six |
| 2 | `NO_env2`, `H_env2` | `NO_NH_env2`, `NH_env2` |
| 3 | `H_env3` | `NH_env3` |
| 4 | `H_env4`, `H_G_env4` | `NH_env4`, `NH_G_env4` |
| 5 | `H_env5`, `H_env5_{low,medium,high}` | `NH_env5`, `NH_env5_{low,medium,high}` |
| 6, mixed kinematics | `env6`, `{AISLE,DOCK,PICK,BLOCK}_env6_medium` (warehouses) | the same five |

`--scenarios` accepts any name of `conf/scenarios.yaml`, the name of any other YAML of
`environments/benchmark/cenario*/` (such as `SO_env2`), or a YAML path, without filtering by
method type.

## Mixed Kinematics (Scenario 1)

Each method plans in a single kinematics, but the six mixed YAMLs of scenario 1 and the five
of scenario 6 have omnidirectional **and** differential robots. Each robot whose kinematics is not the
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

<a id="error-modeling-sensors-and-communication"></a>

## Error Modeling (Sensors, Communication, and Localization)

The benchmark separates **controller perception** from **metric evaluation**.
`MetricCollector` (`src/bench/metrics.py`) always queries the true state of `env.sim` to
record collisions, clearance, and arrivals. There are three independent error sources, and
every method receives the ones that correspond to what it senses:

| Error source | Methods |
|---|---|
| Communication noise (state of the other robots and of the moving obstacles) | `vo`, `rvo`, `orca`, `avocado`, `sorca`, `nhorca`, `ddavocado`, `dwa`, `rlrvo` |
| LiDAR noise | `hybridrl` |
| LiDAR and communication noise | `hpstn`, `heterca` (LiDAR for obstacles, communication for robots) |
| Localization error (the position of the robot itself) | every method |

### 1. LiDAR noise

Each beam is perturbed with a Gaussian of standard deviation `std` (m) of the scenario
YAML, defined only for scenario 5: `low` 0.01, `medium` 0.05, `high` 0.15. HPSTN reads
IR-Sim's own sensor; if the YAML has none, its adapter creates a noise-free one. Hybrid-RL
casts its own 512 beams over the true geometry and adds the same `std`, with IR-Sim's
generator, and so does Heter-CA with its 221 beams (`src/lidar.py`). The YAMLs also set `angle_std`, but IR-Sim 2.11 does not use that parameter.

`--lidar-std-levels LOW MEDIUM HIGH` (`lidar_std_levels` in the
[configuration file](../../projects/BENCHMARK/README.md#noise-levels)) replaces the `std` of the
three levels in the simulation of a run, without changing the YAMLs.

### 2. Communication noise

- **Perceived position:** independent Gaussian noise per axis,
  $\text{pos}_{\text{perceived}} = \text{pos}_{\text{true}} + \mathcal{N}(0, \sigma^2)$,
  with $\sigma$ = `pos_std` given by the scenario suffix: `low = 0.02 m`, `medium = 0.05 m`,
  `high = 0.10 m`, and `0` without a suffix. These values are provisional: they have not
  been calibrated against the LiDAR noise above.
- **Perceived velocity:** finite difference of consecutive perceived positions, smoothed
  by an exponential moving average (`vel_alpha`, default `0.3`; `1.0` disables the
  filter). It starts at zero in each episode.
- **Scope:** each robot has its own noisy view. The static obstacles (known
  map) stay exact, and so do the goals, radii, and headings of the others. A
  differential planner knows only the position and velocity of another robot, so it
  assumes that robot is not turning.

`--perception off` disables the communication noise and the localization error, `--perception-pos-std-levels LOW MEDIUM HIGH`
replaces the three values of the levels (`DEFAULT_POS_STD` in `perception.py`), and
`--perception-pos-std` sets one value for every scenario of the run. In the
[configuration file](../../projects/BENCHMARK/README.md#noise-levels) they are
`perception`, `perception_pos_std_levels`, and `perception_pos_std`.

### 3. Localization error

- **Own position:** at every step, the position a robot has of itself is the true one plus
  $\mathcal{N}(0, \sigma^2)$ per axis, with $\sigma$ = `localization_std` given by the scenario
  suffix: `low = 0.02 m`, `medium = 0.05 m`, `high = 0.10 m`, and `0` without a suffix. The values
  repeat those of the communication, because the position a robot communicates is its
  localization; they were not measured on a real robot.
- **Effect:** the robot misplaces itself in relation to its goal, to the map (geometric planners),
  and to the other robots. For the distance to another robot the two errors add up:
  $\sqrt{\sigma_{pos}^2 + \sigma_{loc}^2}$ per axis, 1.41 times the communication noise with the
  default levels.
- **What stays exact:** the heading and the velocity of the robot itself (odometry), and the LiDAR,
  which measures from where the robot really is. In HPSTN, the readings move together with the
  believed position, so the obstacles keep their place in relation to the robot; Hybrid-RL only
  uses its position to know where the goal is.
- **Limits of the model:** the error is drawn again at every step, with no bias and no correlation
  in time. A real localization drifts slowly, which filters less and may be worse for the methods.
- **Metrics:** arrival and collisions use the true position.

`--localization-std-levels LOW MEDIUM HIGH` (`DEFAULT_LOCALIZATION_STD` in `perception.py`) and
`--localization-std` (every scenario) work as the two options of the communication. With
`--localization-std-levels 0 0 0` the own position is exact, as in the results from before this error
existed; the noise of the others does not change, because the two have separate generators.

### Reproducibility

- The first seed of a scenario is derived from its name (without the noise suffix), so it
  does not depend on the order of the list and the noise variants are paired. The
  perception noise, the localization error, the start displacement, and the random choices of the planners use
  separate generators, all seeded by the episode.
- **Start displacement.** Starts and goals are fixed in the YAMLs and most methods are
  deterministic, so without it every episode of a scenario would be the same. Each start
  is displaced by a random vector of at most `--start-jitter` (default 0.05 m), the same
  for every method. Goals and headings do not change, and a displacement that would create
  a contact is drawn again. `--start-jitter 0` disables it.
- AVOCADO's library, which DD-AVOCADO also uses, adds its own noise to the perceived velocities
  with `std::random_device`, which cannot be seeded: their runs are not identical to each other.

## Metrics

With a sequence of goals ([waypoints](../../docs/waypoints.md)), "the goal" below is the **last**
one: a robot arrives only after passing through the others, in order, each within
`goal_tolerance`. Without waypoints, the goal of the YAML.

| Metric | Definition |
|---|---|
| Episode success | Every robot reached its goal (`goal_tolerance`) within the horizon, with no collision. |
| Individual success | Fraction of robots that reached their goal with no collision. |
| Collisions per episode | Unique contact events (a robot-robot contact counts once), split into robot, static, and dynamic. A robot that collides stops for the rest of the episode (IR-Sim's default `collision_mode: stop`). |
| Arrival time / completion time | Mean over the robots / slowest robot. A robot that does not arrive counts with the horizon (`max_steps * step_time`). |
| Distance, speed | Path length until arrival, and path length divided by the active time. |
| Minimum clearance | Smallest shape-to-shape distance of the whole episode (0 = contact). |
| Freeze | Time below `velocity_epsilon` while away from the goal. An episode has a freeze incident (FI) if one robot stays frozen for longer than `deadlock_time`. **It is not a deadlock rate**: it also counts robots that stopped after colliding and robots that waited and arrived. |
| Kinematic violation (VC) | Fraction of decisions, up to arrival, whose command is outside `[vel_min, vel_max]` (or above the acceleration limit, if configured), before any clipping. |
| Decision time | Wall time of one `act()` call for the whole team: median and 95th percentile. The simulation of the LiDAR (`hybridrl`, `heterca`) is not included. |

Rates are fractions without standard deviation; the other metrics are mean and standard
deviation between episodes. The clearance uses exact circles and rectangles. Every method
but `sorca` plans inside the robot limits, so their VC is zero by construction.

---

## Method Details

For each method: what the authors define, with their values, and **what is ours**: the
choices the authors do not make or that the benchmark requires. All the values are
constructor parameters; the YAML of the method sets them for every run, and
`BenchmarkConfig.controller_options["planner"]` for a single one. `src/test_methods.py` checks each method against its reference.

Common to the planners below: `v_max` is the speed limit of the robots, also used as the
preferred speed, and `dt` is the time step of the YAML (0.1 s), or the one of `--steptime`
(given in ms) when it is used.

### Calibrated Values (`orca`, `avocado`, and `ddavocado`)

These three run with values calibrated in the circular scenarios, kept in the table
of each YAML (`calibrated` in [`conf/methods/`](../../conf/methods/README.md)) and saved in every
results file (`config.planner_calibration`). The defaults of `PyORCA`, `PyAVOCADO`, and `PyDDAVOCADO` are still
the authors'. `ddavocado` uses the table of `avocado`, the method it extends; S-ORCA and NH-ORCA,
which are built on ORCA, are not affected.

| Parameter | `orca`: authors | `orca`: benchmark | `avocado`: authors | `avocado` and `ddavocado`: benchmark |
|---|---|---|---|---|
| Neighbor distance | 15 m | 3 m | 2.5 m | 2.5 m |
| Maximum number of neighbors | 10 | 10 | 15 | 14 |
| Horizon, agents | 5 s (10 s in `Circle.cc`) | 1 s | 2.5 s | 1 s |
| Horizon, static obstacles | 5 s (10 s in `Circle.cc`) | 1 s | 2.5 s | 1.5 s |
| Angular bias `b0` | none | 0.10 rad | none | 0.15 rad |
| Angular noise | none | 0.02 rad | none | 0.02 rad |

- **Angular deviation.** The preferred velocity is rotated by `bias + noise`, with
  $\text{bias} = \text{clip}(b_0 / \sqrt{N/10},\ 0.03,\ b_0)$ for a team of $N$ robots. All
  robots deviate to the same side, so the exchange of positions in a circle becomes a
  roundabout. The noise is $0.02 \sin(12.9898\,x + 78.233\,y)$ in `orca` and uniform in $[-0.02, 0.02]$,
  seeded by the episode, in `avocado` and `ddavocado`.
  ORCA has no such mechanism: AVOCADO's authors report that it deadlocks in every
  cooperative circle because of the symmetry.
- **Scale.** The authors' values belong to robots of other sizes. In radii of the robot
  traveled during one horizon at the preferred speed ($\tau v / r$), the RVO2 examples are at
  2.5 (`Blocks.cc`, r = 2 m) and 6.7 (`Circle.cc`, r = 1.5 m), AVOCADO at 12.5, and NH-ORCA
  at 14. With r = 0.2 m and v = 1.5 m/s, 1 s gives 7.5, inside that range, while the literal
  5 s would give 37.5. The same holds for ORCA's neighbor distance: 7.5 and 10 radii in the
  examples, 15 here, and 75 with the literal 15 m.
- **Horizon of the static obstacles of AVOCADO.** It is the only value chosen in all the scenarios (24 at the time),
  for `avocado` and `ddavocado` together, with episode seeds other than the ones of the benchmark
  ([measurements](../../conf/README.md#horizon-of-the-static-obstacles)).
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
  [calibrated values](#calibrated-values-orca-avocado-and-ddavocado).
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
  [calibrated values](#calibrated-values-orca-avocado-and-ddavocado), with an angular deviation.
- **Ours:** static circles as circumscribed 16-sided polygons and, with communication
  noise, one simulator per robot, because each one perceives a different world.

### DD-AVOCADO (`ddavocado`)

[Martinez-Baselga et al., 2026](https://doi.org/10.3390/robotics15040072), "Adaptive Optimal
Collision Avoidance of Dynamic Agents for Differential-Drive Robots". AVOCADO with discs enlarged
by the largest tracking error, `r_r + r_i + 2 error_max`, and the solution restricted to `P_AHV`, a
rectangle of holonomic velocities that the robot follows with at most that error. The result is
mapped to `[v, w]` by the controller of NH-ORCA. The authors published no code.

- The opinions and the half-planes come from the authors' AVOCADO library, unmodified, which
  exposes them (`getAgentORCALine`, `getAlpha`). The linear program is solved again with the
  sides of `P_AHV` as hard constraints, by the port of the same programs (`src/orca.py`).
- Values: `error_max = 0.1 m` and `T = 0.35 s`, of the hardware experiments of the article, and, as
  in `avocado`, Table I with the [calibrated values](#calibrated-values-orca-avocado-and-ddavocado).
- **Ours:** the choice of the rectangle inside the admissible set (largest area), the robot without
  reverse, independent limits of `v` and `w` (`wheel_base = 0`, as in NH-ORCA), and the measured
  velocities as current ones.
- [`conf/README.md`](../../conf/README.md#dd-avocado) explains how it works, what differs from the
  article, and what the article leaves open.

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
  the robot travels in the next step. Only forward motion is planned: a negative `v_min` is
  an error (`v_min` is 0 in every scenario of the method).
- The method is meant for one robot among obstacles seen by range sensors and does not
  predict motion: other robots are still obstacles at their current position. The paper
  recommends a smaller `α` in wide and populated environments; the benchmark keeps the
  value of the experiments.

### Heter-CA (`heterca`)

[Chen et al., 2024](https://doi.org/10.1109/TMC.2023.3279906). Reactive laws for robots of different
sizes and limits. The robots that will cross the path are predicted from the communicated
position, heading, and speed (Algorithm 2), the obstacles come from the LiDAR (Algorithm 3), the
nearest one is avoided (Algorithm 4), and within `d_max` of the goal the robot ignores everything
(Algorithm 1). The authors published no code.

- Values of the article: field of view of 220° and 1.2 m, LiDAR of 1° per beam and 3.5 m,
  `N_sep = 4`, `δ = π/2`, and errors of 0.4 mm (position) and -10 mm (range).
- **Ours:** what the article does not give (`λ = 0.5`, `d_max` from Equation 38, `ε_g`, `θ_thr`, and
  the tolerance of "parallel") and the signs and distances that its equations leave ambiguous.
- Each robot has its own `v_max` and `w_max`, which is what the method is about. In the benchmark
  they are equal.
- Moving obstacles do not communicate, so they are only seen by the LiDAR, as still ones.
- [`conf/README.md`](../../conf/README.md#heter-ca) explains how it works, what differs from the
  article, and how close the implementation is to its experiments.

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

[Zhou et al., 2026](https://doi.org/10.1109/TASE.2026.3702740), network, observation, and action conversion of
[ZCBao/hpstn](https://github.com/ZCBao/hpstn), checkpoint `O_HPSTN` by default. 180-beam LiDAR (180°, 5 m) for obstacles, communication
for at most five neighbors within 5 m, and three frames of history. Rectangular robots are
observed as polygons, as in the authors' environment (the checkpoints were trained with
circular robots only). Robots that arrived (0.1 m) or collided receive a zero command. An
incompatible sensor in the YAML raises an error.

### Hybrid-RL (`hybridrl`)

[Fan et al., 2020](https://doi.org/10.1177/0278364920916531), "Distributed multi-robot collision
avoidance via deep reinforcement learning for navigation in complex scenarios" (preprint:
[arXiv:1808.03841](https://arxiv.org/abs/1808.03841)). It continues the policy of
[Long et al., 2018](https://arxiv.org/abs/1709.10082), which "may wander around its goal", with a
hybrid control: at each step the robot uses a PID, the network, or a conservative version of the
network, according to the nearest LiDAR reading and the distance to the goal.

- **Network.** The authors published neither code nor weights. The `stage2` weights are the ones of
  [rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance), a third-party
  implementation of Long et al. whose author states not to belong to the group of the paper. They run
  as in its `circle_test.py`: the mean of the policy, the last three scans (one per step) of 512 beams
  over 180° and 6 m, the goal in the robot frame, the current `[v, w]`, and commands clipped to `v` in
  [0, 1] m/s and `w` in [-1, 1] rad/s.
- **Hybrid control (Algorithm 2, complete).** The PID drives the robot when the goal is nearer than
  every reading or when nothing is within `r_safe = 0.8` m; the conservative policy (Algorithm 3), when
  something is within `r_risk = 0.1` m; the network, in all the other cases. Table 2 prints the two
  radii exchanged: with them as printed, the network would never be used.
- **Ours:** the law of the PID, which the article does not give (`v = 1.5 d cos α`, `w = 2.5 α`,
  proportional); the scan cast over the true geometry of obstacles and robots, instead of Stage, with
  the noise of the YAML; and `v = w = 0` within the goal tolerance.
- [`conf/README.md`](../../conf/README.md#hybrid-rl) explains how it works, what differs from the
  article, and what each choice changes.

## Common Evaluation Limitations

- The benchmark clips every command to the action space before sending it to IR-Sim. The
  kinematic violation metric uses the command *before* clipping, so it may count commands
  the simulator never executed.
- The `stop` collision mode leaves a collided robot as a still obstacle that the
  reciprocal methods still take for a cooperative robot.
- The geometric planners know the map and the radius of everything, while the LiDAR-based
  policies do not.
- The full list of options is available with `python -m src.bench.benchmark --help`, and
  [`projects/BENCHMARK/configs/default.yaml`](../../projects/BENCHMARK/configs/default.yaml) has
  all of them with their defaults, ready to be copied and loaded with `--config`.

## Tests

From the repository root:

```powershell
python -m unittest src.test_methods                      # each method against its authors
python -m unittest src.test_onboard_converter            # mixed kinematics
python -m unittest src.bench.test_benchmark              # registration, adapter, scenarios, runner, config files, metrics
python -m src.bench.check_methods                        # runs a few steps of every registered method
python -m unittest src.nn.test_observations              # Hybrid-RL (observation and sub-policies) and HPSTN
python -m unittest src.nn.rlrvo.test_rl_rvo_obs src.nn.rlrvo.test_rl_rvo_runner
```

[`docs/testing.md`](../../docs/testing.md) explains what each one checks, what a failure means, and
how to make short runs of the benchmark without touching its results.
