# How the Benchmark Works

This folder is [HeDCA-Bench](../../README.md) itself. This page explains how a run goes through the
code, how the scenarios are chosen, how teams that mix omnidirectional and differential robots are
driven, how the errors of measurement are modeled, and what each metric means.

| For | See |
|---|---|
| Commands, options, configuration files, and output files | [`projects/BENCHMARK/README.md`](../../projects/BENCHMARK/README.md) |
| Each method: how it works, its values, and what is ours | [`docs/methods.md`](../../docs/methods.md) |
| The contents of each scenario | [`environments/README.md`](../../environments/README.md) |

- [A run in the code](#a-run-in-the-code)
- [Scenario selection](#scenario-selection)
- [Mixed kinematics](#mixed-kinematics)
- [Error modeling](#error-modeling)
- [Reproducibility](#reproducibility)
- [Metrics](#metrics)
- [Paired comparison](#paired-comparison)
- [Limitations of the evaluation](#limitations-of-the-evaluation)

## A Run in the Code

```text
command_line.main              reads the options (config_file.py): one BenchmarkConfig per method
  BenchmarkRunner.run          benchmark.py
    load_policy                network of a learned method, once per run (controllers.py)
    for each scenario          its YAML, its seeds, and the kinematics of the commands (scenarios.py)
      IRSimGymEnv              the world (src/gymnasium_env.py), with the onboard converters
      PerceptionNoise          what each robot perceives (perception.py)
      create_controller        the planner or the policy, from conf/methods/ (methods.py, controllers.py)
      for each episode
        controller.sense       simulates the LiDAR of the method, if it has one of its own
        controller.act         the method converts what it perceives and decides: the decision time
        env.step               the commands are clipped to the limits, and the simulator moves the robots
        MetricCollector        measures the true state (metrics.py)
      summarize_episodes       aggregates of the scenario (metrics.py)
    BenchmarkSummary           JSON and CSVs (report.py)
  format_summary_table, write_report   table of the terminal and report (report.py)
```

| Module | Contents |
|---|---|
| [`command_line.py`](command_line.py) | Options of the command line, `main` |
| [`config_file.py`](config_file.py) | Reads the same options from a YAML (`--config`) |
| [`benchmark.py`](benchmark.py) | `BenchmarkConfig` (a run and its options) and `BenchmarkRunner` (scenarios and episodes) |
| [`scenarios.py`](scenarios.py) | The list of scenarios, their files, their kinematics, and their seeds |
| [`methods.py`](methods.py) | Reads the methods of [`conf/methods/`](../../conf/methods/README.md) |
| [`controllers.py`](controllers.py) | Builds a planner or a policy and drives the team with it |
| [`perception.py`](perception.py) | Communication noise and localization error |
| [`metrics.py`](metrics.py) | Metrics of each episode and aggregates of each scenario |
| [`report.py`](report.py) | Table, report, JSON, and CSVs |
| [`progress.py`](progress.py) | Progress bar and remaining time |
| [`waypoint_monitor.py`](waypoint_monitor.py) | Draws the routes and prints the arrivals, for the test projects; a run of the benchmark does not use it |
| [`check_methods.py`](check_methods.py) | Runs a few steps of every registered method |
| [`compare_methods.py`](compare_methods.py) | Compares two methods episode by episode, from the JSONs of their runs ([how](#paired-comparison)) |

The code of the runner does not name any method, except the default of `--method`: adding one is
[a YAML](../../conf/methods/README.md#add-a-method). A method only decides. The noise, the conversion of
commands, the limits, and the metrics belong to the benchmark and to the simulator.

## Scenario Selection

The scenarios of a run are listed in [`conf/scenarios.yaml`](../../conf/scenarios.yaml), by environment, in
the order they run; each name is a YAML of `environments/benchmark/cenario<N>/`. Without `--scenarios`,
each method runs the ones whose robots all have the kinematics of its commands, and the ones that mix
kinematics. The kinematics come from the YAML of each scenario, so the list does not say which method
runs what. `--environment N` keeps only the ones listed under `N`.

With the file of the repository, each method runs 30 scenarios:

| Environment | Holonomic (`orca`, `rvo`, `vo`, `avocado`) | Non-holonomic and learned (`sorca`, `nhorca`, `ddavocado`, `dwa`, `heterca`, `rlrvo`, `hpstn`, `hybridrl`) |
|---|---|---|
| 0 | `NO_H_R{6,8,10,14}_env0`, `H_R{6,8,10,14}_env0` | `NO_NH_R{6,8,10,14}_env0`, `NH_R{6,8,10,14}_env0` |
| 1, one kinematics | `NO_H_env1`, `H_env1` | `NO_NH_env1`, `NH_env1` |
| 1, mixed kinematics | `NO_env1`, `env1`, `NO_C_env1`, `C_env1`, `NO_COR_env1`, `COR_env1` | the same six |
| 2 | `NO_env2`, `H_env2` | `NO_NH_env2`, `NH_env2` |
| 3 | `H_env3` | `NH_env3` |
| 4 | `H_env4`, `H_G_env4` | `NH_env4`, `NH_G_env4` |
| 5 | `H_env5`, `H_env5_{low,medium,high}` | `NH_env5`, `NH_env5_{low,medium,high}` |
| 6, mixed kinematics | `env6`, `{AISLE,DOCK,PICK,BLOCK}_env6_medium` (warehouses) | the same five |

`--scenarios` accepts any of these names, the name of any other YAML of `environments/benchmark/` (such as
`SO_env2`), or the path of a YAML, without filtering by method type. A scenario given by its path has the
same seeds and the same noise as by its name. A new scenario is one more line of `conf/scenarios.yaml`
([how to add one](../../environments/README.md#add-a-scenario)).

## Mixed Kinematics

Each method plans in a single kinematics, but the six mixed YAMLs of scenario 1 and the five of scenario 6
have omnidirectional **and** differential robots. Each robot whose kinematics is not the method's gets an
**onboard converter** ([`src/onboard_converter.py`](../onboard_converter.py)), which plays the role of the
low-level velocity controller of a real robot:

```text
method --[command in the method's kinematics]--> converter --[robot command]--> IR-Sim
```

The converter replaces `robot.kf`, the extension point of IR-Sim for kinematics, so the team looks
homogeneous to the method (`kinematics`, `velocity`, `vel_min`, and `vel_max` are those of its own
kinematics). Planners, policies, observations, and sensors need no special case. The motion is still
integrated by the kinematics of the YAML, within the limits of the YAML. The benchmark turns it on with
`IRSimGymEnv(..., command_kinematics="omni" | "diff")`, and the converters are installed every time the
simulator is created, so each episode starts from a clean state.

| Method type | Converted robots | Conversion |
|---|---|---|
| Holonomic | diff | **Controlled point.** The requested velocity is imposed on a point `LOOKAHEAD = 0.1 m` ahead of the axle: `v = forward`, `w = lateral / LOOKAHEAD`. If `[v, w]` exceeds the limits, both are reduced by the same factor, which preserves the direction of motion. If the point would have to move backward and the robot cannot reverse, the robot turns in place. |
| Non-holonomic and learned | omni | **Unicycle motion.** The robot moves forward with `v` while its heading is integrated with `w`. The `omni` model of IR-Sim has no yaw, so the converter adds it, limited to the largest `w_max` of the differential robots in the scenario. |

Properties, checked by `tests/test_onboard_converter.py`:

- A differential robot never leaves its real limits, and its center deviates at most `LOOKAHEAD` from the
  requested straight path, for any requested direction. The geometric planners see it with its radius
  enlarged by that tracking error, as NH-ORCA does with its `E`.
- An omnidirectional robot commanded with `[v, w]` moves exactly as the differential model of IR-Sim would.
- Scenarios without mixed kinematics are not affected.
- Planners see the velocity a converted robot executed, not the one they requested.

Two rates of the results depend on the converter:

- `kinematic_violation_rate` (VC) compares the method's own command with the limits of the method's
  kinematics, before any clipping. `kinematic_violation_rate_native` restricts it to the robots without a
  converter.
- `adapter_saturation_rate` is the fraction of non-null converted commands that had to be reduced to fit the
  real robot. It measures the mismatch between the motion model of the method and the robot, so it is reported
  apart from the VC. It is always zero for non-holonomic methods, because an omnidirectional robot can execute
  any `[v, w]` within the limits.

For a non-holonomic method, the omnidirectional robots behave as differential ones, with the limits of their
own YAML: they may also reverse (`vel_min[0] = -1.5`, while the differential robots have `0`).

## Error Modeling

What the controllers perceive has errors, and what the metrics measure does not: `MetricCollector` always
reads the true state of the simulator. There are three independent sources, and each method receives the ones
that correspond to what it senses:

| Source | Methods | `_low` | `_medium` | `_high` |
|---|---|---|---|---|
| [LiDAR](#lidar): range of each beam | `hpstn`, `heterca`, `hybridrl` | 0.01 m | 0.05 m | 0.15 m |
| [Communication](#communication): position of the other robots and of the moving obstacles | every method but `hybridrl` | 0.02 m | 0.05 m | 0.10 m |
| [Localization](#localization): position of the robot itself | every method | 0.02 m | 0.05 m | 0.10 m |

The values are standard deviations, given by the suffix of the scenario: the noisy versions of scenario 5 and
the `_medium` warehouses of scenario 6. A scenario without a suffix has no error. They were not measured on a
real robot, and the levels of the LiDAR were not calibrated with the others. The
[options of the run](../../projects/BENCHMARK/README.md#noise-levels) change them or apply one source alone.

### LiDAR

Each beam receives a Gaussian error with the standard deviation `std` of the `lidar2d` of the YAML. HPSTN reads
the sensor of IR-Sim; if the YAML has none, its observation adds a noise-free one. Hybrid-RL (512 beams) and
Heter-CA (221 beams) cast their own beams over the true geometry (`src/lidar.py`) and add the same `std`, with the
generator of IR-Sim. The YAMLs also set `angle_std`, but IR-Sim 2.11 does not use it.

### Communication

- **Perceived position:** the true one plus $\mathcal{N}(0, \sigma^2)$ per axis, with $\sigma$ = `pos_std`.
- **Perceived velocity:** finite difference of consecutive perceived positions, smoothed by an exponential
  moving average (`vel_alpha`, default `0.3`; `1.0` disables the filter). It starts at zero in each episode.
- **Scope:** each robot has its own noisy view. The static obstacles (known map) stay exact, and so do the
  goals, the radii, and the headings of the others. A differential planner knows only the position and the
  velocity of another robot, so it assumes that the robot is not turning.

### Localization

- **Own position:** at every step, the position a robot has of itself is the true one plus
  $\mathcal{N}(0, \sigma^2)$ per axis, with $\sigma$ = `localization_std`. The values repeat those of the
  communication, because the position a robot communicates is its localization.
- **Effect:** the robot misplaces itself in relation to its goal, to the map (geometric planners), and to the
  other robots. For the distance to another robot the two errors add up:
  $\sqrt{\sigma_{pos}^2 + \sigma_{loc}^2}$ per axis, 1.41 times the communication noise with the default levels.
- **What stays exact:** the heading and the velocity of the robot itself (odometry), and the LiDAR, which
  measures from where the robot really is. In HPSTN, the readings move together with the believed position, so
  the obstacles keep their place in relation to the robot; Hybrid-RL only uses its position to know where the
  goal is.
- **Limits of the model:** the error is drawn again at every step, with no bias and no correlation in time. A
  real localization drifts slowly, which filters less and may be worse for the methods.

## Reproducibility

- The first seed of a scenario is derived from its name (without the noise suffix), so it does not depend on
  the order of the list, and the noise variants are paired. The communication noise, the localization error,
  the start displacement, and the random choices of the planners use separate generators, all seeded by the
  episode.
- **Start displacement.** Starts and goals are fixed in the YAMLs and most methods are deterministic, so
  without it every episode of a scenario would be the same. Each start is displaced by a random vector of at
  most `--start-jitter` (default 0.05 m), the same for every method. Goals and headings do not change, and a
  displacement that would create a contact is drawn again. `--start-jitter 0` disables it.
- The library of AVOCADO, which DD-AVOCADO also uses, adds its own noise to the perceived velocities with
  `std::random_device`, which cannot be seeded: two runs of these methods are not identical.
- **One computer for each comparison.** The other methods repeat a run exactly on the same computer. Windows and
  Linux round the last digit differently: most episodes still agree to the sixth decimal place, but some decisions
  (the linear program of last resort of NH-ORCA, the order of the obstacles in HPSTN) can turn on that digit, and
  then the episode ends differently. The decision times also depend on the computer.

## Metrics

With a sequence of goals ([waypoints](../../docs/waypoints.md)), "the goal" below is the **last** one: a robot
arrives only after passing through the others, in order, each within `goal_tolerance`.

| Metric | Definition |
|---|---|
| Episode success | Every robot reached its goal (`goal_tolerance`) within the horizon, with no collision. |
| Individual success | Fraction of robots that reached their goal with no collision. |
| Collisions per episode | Unique contact events (a robot-robot contact counts once), split into robot, static, and dynamic. A robot that collides stops for the rest of the episode (`collision_mode: stop`, the default of IR-Sim). |
| Arrival time / completion time | Mean over the robots / slowest robot. A robot that does not arrive counts with the horizon (`max_steps * step_time`). |
| Distance, speed | Path length until arrival, and path length divided by the active time. |
| Minimum clearance | Smallest shape-to-shape distance of the whole episode (0 = contact), with exact circles, rectangles, and polygons. |
| Freeze | Time below `velocity_epsilon` while away from the goal. An episode has a freeze incident (FI) if one robot stays frozen for longer than `deadlock_time`. **It is not a deadlock rate**: it also counts robots that stopped after colliding and robots that waited and arrived. |
| Kinematic violation (VC) | Fraction of decisions, up to arrival, whose command is outside `[vel_min, vel_max]` (or above the acceleration limit, if configured), before any clipping. |
| Decision time | Wall time of one `act()` call for the whole team, on one core: median and 95th percentile. It includes the conversion of what the robots perceive into the input of the method, but not the simulation of the LiDAR, which a real robot receives from its sensor. |

Rates are fractions without standard deviation; the other metrics are mean and standard deviation between
episodes. Every method but `sorca` plans inside the robot limits, so their VC is zero by construction.

## Paired Comparison

Two methods that ran the same scenario with the same seed had the same start, so their episodes are compared in
pairs. The runs are not repeated: only their JSONs are read.

```bash
python -m src.bench.compare_methods orca avocado                         # the default results of each method
python -m src.bench.compare_methods orca avocado --scenarios H_env4 env1
python -m src.bench.compare_methods ~/runs/a.json ~/runs/b.json          # any two runs
```

| Question | Answer |
|---|---|
| How certain is each success rate? | Wilson interval, 95% |
| Does one method solve more episodes? | Exact McNemar test: only the episodes that a single method solved count, and at least six of them are needed for p < 0.05 |
| Is the difference still there after testing many scenarios? | Correction of Holm over the scenarios compared, in the last table |
| How much do the arrival time, the minimum clearance, and the individual success differ? | Mean of A - B, with a 95% bootstrap interval, and the Wilcoxon signed-rank test (not corrected) |

The arrival time uses only the episodes that both methods solved, because a robot that does not arrive counts with
the horizon. Holonomic and non-holonomic methods share only the mixed scenarios: `H_env4` and `NH_env4` have
different seeds and are not paired. The program warns if the two runs had different options, such as the noise or
the start displacement. A small p says that there is a difference, not that it is large: read the interval too.

## Limitations of the Evaluation

- The benchmark clips every command to the action space before sending it to IR-Sim. The kinematic violation uses
  the command *before* the clipping, so it may count commands that the simulator never executed.
- A robot that collided stays as a still obstacle, which the reciprocal methods still take for a cooperative
  robot.
- The geometric planners know the map and the radius of everything; the policies that use the LiDAR do not.
- The decision time compares implementations, not algorithms. The heavy calculations of every method are compiled
  (Numba, C++, or PyTorch), but not to the same degree: RL-RVO, for example, builds its observation in Python and
  runs its network once for each robot.
- Every method runs on one core. PyTorch would use all of them, so `load_policy` limits it to one thread: the times
  become comparable, and the networks, which are small, also get faster. Other programs that run at the same time
  still increase the decision time.
- The limitations of each method are in [`docs/methods.md`](../../docs/methods.md#known-limitations).
