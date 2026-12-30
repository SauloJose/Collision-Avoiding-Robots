# HeDCA-Bench runner

The command line of [HeDCA-Bench](../../README.md). Unlike the other folders of `projects/`,
which are test projects that run one method by itself, this one produces the results of the
benchmark: it runs one or more registered methods on IR-Sim scenarios with deterministic seeds and
exports tables, CSVs, and JSON. These two commands are equivalent (from the repository root):

```bash
python projects/BENCHMARK/entry.py --method orca --environment 1
python -m src.bench.benchmark --method orca --environment 1
```

A run reads its options from [`configs/default.yaml`](configs/default.yaml), next to `entry.py`,
or from the YAML given with `--config`; options typed on the command line replace the ones of the
file (see [Configuration files](#configuration-files)).

How a run works, how the scenarios are chosen, the error models, and the definition of each metric are in
[`src/bench/README.md`](../../src/bench/README.md); the methods and their values, in
[`docs/methods.md`](../../docs/methods.md).

## Choosing methods and scenarios

Registered methods: `orca`, `rvo`, `vo`, `avocado` (holonomic), `sorca`, `nhorca`, `ddavocado`,
`dwa`, `heterca` (non-holonomic), and `rlrvo`, `hpstn`, `hybridrl` (DRL). Each one is a YAML of
[`conf/methods/`](../../conf/methods/README.md), and a new YAML there is a new option of `--method`.
`python -m src.bench.check_methods` lists them with their configuration and tests each one.

```bash
# One method on the 30 default scenarios of its type
python -m src.bench.benchmark --method avocado --episodes 30

# Several methods in sequence, only on environment 1
python -m src.bench.benchmark --many-methods orca nhorca dwa --environment 1

# Only the warehouses (env6 and its four _medium layouts), 50 episodes per method
python -m src.bench.benchmark --many-methods orca avocado sorca nhorca ddavocado dwa heterca hpstn hybridrl --environment 6 --episodes 50

# Specific scenarios (names or YAML paths)
python -m src.bench.benchmark --method dwa --scenarios NH_R14_env0 C_env1
```

| Option | Scenarios executed |
|---|---|
| (none) | The scenarios of [`conf/scenarios.yaml`](../../conf/scenarios.yaml) for the method's type (30 today) |
| `--environment N [N ...]` | Only the ones listed under `N` in that file (0 to 6), already filtered for the method's type |
| `--scenarios name ...` | Exactly the listed names or YAML paths, without filtering |

To add a scenario, or to leave one out of the default run, edit `conf/scenarios.yaml`
([how](../../environments/README.md#add-a-scenario)); the code does not change.

`--environment` (formerly `--cenario`, still accepted) and `--scenarios` are mutually exclusive. The
scenarios that mix kinematics are run by every method, through the
[onboard converter](../../src/bench/README.md#mixed-kinematics), with no extra option.

## Options

The defaults are the built-in ones, which `configs/default.yaml` repeats: a run without `--config`
reads that file, so a value changed there changes the default. Every option is also a key of the
[configuration files](#configuration-files).

| Option | Default | Meaning |
|---|---|---|
| `--config` | `configs/default.yaml` | YAML with options of this table, read in place of `default.yaml` |
| `--method`, `--many-methods` | `hpstn` (`DEFAULT_METHOD` in `src/bench/methods.py`) | Method or methods to run |
| `--episodes` | `10` | Episodes per scenario |
| `--max-steps` | `500` | Steps per episode; the horizon is `--max-steps` times the step time |
| `--robot-v-max`, `--robot-w-max` | the ones of the YAML | Speed limits (m/s) of every robot and (rad/s) of the differential ones. The file name gets `_vmax<value>` and `_wmax<value>` |
| `--steptime` | `step_time` of the YAML (`100 ms`, 10 Hz, in every benchmark scenario) | Simulation step time (ms) for every scenario of the run, e.g. `--steptime 50` for 20 Hz (see [Changing the step time](#changing-the-step-time)) |
| `--seed` | `0` | Base seed |
| `--start-jitter` | `0.05` | Maximum displacement (m) of each start, drawn from the episode seed and equal for every method (see [Reproducibility](../../src/bench/README.md#reproducibility)); `0` disables it |
| `--goal-tolerance` | `0.2` | Distance (m) at which a robot has arrived; with [waypoints](../../docs/waypoints.md), also the distance at which it moves on to its next goal |
| `--velocity-epsilon`, `--deadlock-time` | `0.01`, `2.0` | Speed (m/s) and duration (s) that define a freeze (a stop, not a deadlock: see [Metrics](../../src/bench/README.md#metrics)) |
| `--contact-tolerance` | `1e-8` | Distance (m) between two bodies at or below which they collide |
| `--acceleration-limits A B` | off | Acceleration limits checked by the kinematic violation metric |
| `--warmup-steps` | `5` | Inferences of a DRL method discarded before the first episode of each scenario, outside the decision time |
| `--stop-on-collision`, `--no-stop-on-collision` | off | End the episode at the first collision |
| `--radius-factor` | `1.1` (`RADIUS_FACTOR` of `src/adapter.py`) | Factor of the radii the geometric planners see; the DRL methods see the real ones |
| `--checkpoint` | per method | Checkpoint of the DRL methods |
| `--device` | `cpu` | `cpu`, `cuda`, or `cuda:N`, only for the DRL methods |
| `--perception {auto,off}` | `auto` | Communication noise and localization error from the scenario suffix, or both disabled |
| `--perception-pos-std-levels L M H` | `0.02 0.05 0.10` | Position noise (m) of the communication in the scenarios `_low`, `_medium`, `_high` (see [Noise levels](#noise-levels)) |
| `--perception-pos-std` | per suffix | Position noise (m) applied to **all** scenarios of the run, in place of the levels |
| `--localization-std-levels L M H` | `0.02 0.05 0.10` | Error (m) of the position each robot has of itself in the scenarios `_low`, `_medium`, `_high`; `0 0 0`: exact |
| `--localization-std` | per suffix | The same error (m) applied to **all** scenarios of the run, in place of the levels |
| `--perception-vel-alpha` | `0.3` | Smoothing of the estimated velocity (`1` = no filter) |
| `--lidar-std-levels L M H` | the scenario YAMLs' (`0.01 0.05 0.15`) | Range noise (m) of the LiDARs in the scenarios `_low`, `_medium`, `_high` (see [Noise levels](#noise-levels)) |
| `--render`, `--no-render` | off | Open the simulation window |
| `--render-interval` | `0.05` | Pause (s) between two frames of the window |
| `--show-lidar`, `--no-show-lidar` | per method | Draw the LiDAR in the window (default: `draw_lidar` of the YAML of the method; off for `orca`, `nhorca`, `avocado`, `ddavocado`, `rlrvo`) |
| `--output` | see below | Output path |
| `--report` | `projects/BENCHMARK/results/benchmark_data.txt` | Text file of the full report of the run (see [Output](#output)) |

The parameters of each method are not options of the run: they are in its YAML of
[`conf/methods/`](../../conf/methods/README.md).

The `--no-` forms only matter to turn off an option that a [configuration file](#configuration-files)
turns on.

### Configuration files

A run reads its options from a YAML, as a ROS 2 node reads its parameters from a
`--params-file`. Without `--config`, the runner reads [`configs/default.yaml`](configs/default.yaml),
in the folder of `entry.py`, which has every option with its default: edit it to change the
plain run. `--config` reads another YAML **in its place**; the keys that file leaves out take the
built-in defaults, so the simplest way to make one is to copy `default.yaml`.

```bash
# configs/default.yaml (from the repository root or from projects/BENCHMARK)
python projects/BENCHMARK/entry.py
cd projects/BENCHMARK; python entry.py

# configs/steptime_20hz.yaml, or any YAML by its path
python entry.py --config steptime_20hz
python entry.py --config ~/runs/my_run.yaml

# The same, with one episode: an option typed on the command line replaces the one of the file
python entry.py --config steptime_20hz --episodes 1
```

```yaml
# Example: a copy of default.yaml saved as configs/steptime_20hz.yaml, with these keys changed
many_methods: [orca, nhorca, dwa]
environment: [0, 1]
episodes: 30
steptime: 50                        # ms
max_steps: 1000                     # keeps the horizon of 50 s
output: ~/runs/20hz/results.json    # results_orca…, results_nhorca…, results_dwa… in ~/runs/20hz
report: ~/runs/20hz/report.txt
```

| Rule | Detail |
|---|---|
| Keys | The long name of the option without the dashes, with `_` or `-` (`max_steps` or `max-steps` for `--max-steps`). An unknown key is an error, with the list of valid ones. |
| Values | Read as if they had been typed on the command line: the same types and choices. Options that take several values take a list (`environment: [0, 1]`) or a single value (`environment: 6`); flags take `true` or `false`. |
| Paths | `output`, `report`, and the YAML paths of `scenarios` start at the repository root when they are relative, wherever the command runs. The path of `--config` starts at the folder where the command runs. `~` is the home folder, on Windows too. |
| `null`, key left out | The built-in default (the one of the table of [Options](#options)). |
| Priority | Command line, then the file, then the built-in defaults. |
| Groups | `--method`/`--many-methods` and `--environment`/`--scenarios` are mutually exclusive. A file cannot set both options of a pair, and one of them typed on the command line replaces the pair of the file (`--method avocado` overrides `many_methods`, and `--scenarios` overrides `environment`). |
| `--config` | A name without a folder is a file of `configs/` (`--config fast` and `--config fast.yaml` are `configs/fast.yaml`); anything else is a path. A file cannot load another one. |
| No `default.yaml` | The run takes the built-in defaults. |

`python -m src.bench.benchmark` reads the same folder. The outputs record the path of the file
that was read and the values the run used, wherever they came from (see [Output](#output)). A test
(`ConfigFileTests` in [`tests/test_benchmark.py`](../../tests/test_benchmark.py)) checks that
`default.yaml` has every option, with the default of the code, so a new option goes in it too. The
reading is in [`src/bench/config_file.py`](../../src/bench/config_file.py).

### Noise levels

The scenarios ending in `_low`, `_medium`, and `_high` (the noisy versions of scenario 5 and the
warehouse layouts of scenario 6) have three noises, set per level. What each one does is in
[Error modeling](../../src/bench/README.md#error-modeling).

| Noise | Option | Default `[low, medium, high]` (m) | Who sees it |
|---|---|---|---|
| Communication: position of the other robots | `perception_pos_std_levels` | `[0.02, 0.05, 0.10]`, `DEFAULT_POS_STD` of `src/bench/perception.py` | Every method but `hybridrl` |
| Localization: position of the robot itself | `localization_std_levels` | `[0.02, 0.05, 0.10]`, `DEFAULT_LOCALIZATION_STD` of `src/bench/perception.py` | Every method |
| LiDAR: range of each beam | `lidar_std_levels` | `[0.01, 0.05, 0.15]`, the `std` of the `lidar2d` of the scenario YAMLs | `hpstn`, `heterca`, `hybridrl` |

`lidar_std_levels` replaces the `std` of the LiDARs that have noise in the YAML, in the
simulation of the run, without changing the files; `null` keeps the YAMLs'. The `angle_std` of the
YAMLs has no effect: IR-Sim 2.11 stores it but adds only the range noise. `perception: off` turns
off the communication noise and the localization error, not the LiDAR's; `perception_pos_std` and
`localization_std` replace the levels of each one with one value for every scenario. The JSON records
the three noises (`config.perception_level_std`, `config.localization_level_std`,
`config.lidar_level_std`, `config.perception_pos_std_by_scenario`, and
`config.localization_std_by_scenario`).

```bash
# One source at a time
python -m src.bench.benchmark --method hpstn --scenarios NH_env5_high --perception off          # LiDAR only
python -m src.bench.benchmark --method hpstn --scenarios NH_env5 --perception-pos-std 0.10      # communication only
python -m src.bench.benchmark --method hpstn --scenarios NH_env5 --localization-std 0.05        # localization only
# The noisy scenarios with the own position exact
python -m src.bench.benchmark --method orca --environment 5 --localization-std-levels 0 0 0
```

### Changing the step time

`--steptime` (in milliseconds) replaces the `step_time` of the YAML in every scenario of the run,
without changing the files. It changes the simulation and everything that reads the step time from
it: the `dt` of the planners that take it from the scenario, the velocity estimate of the
perception, and the times of the metrics. The JSON records it in seconds, as `config.step_time`.

```bash
# 20 Hz, keeping the horizon of 50 s
python -m src.bench.benchmark --method orca --environment 0 --steptime 50 --max-steps 1000
```

`--max-steps` counts steps, so a shorter step time also shortens the episode: with
`--steptime 50`, the default 500 steps last 25 s. The DRL methods (`rlrvo`, `hpstn`, `hybridrl`)
were trained with a step time of 100 ms.

## Output

For each method, the terminal shows a progress bar with the [remaining time](#remaining-time) and, at
the end, a summary table. The full report (the tables and the per-scenario breakdown of every method
of the run) goes to `projects/BENCHMARK/results/benchmark_data.txt`, or to the file of `--report`
(`report:` in the YAML), independently of `--output`. It is written when each method finishes, and the
first one **replaces** the report of the previous run in that file: copy it, or give each run its own
`--report`, to keep it.

The data files go to `output_dir/BENCHMARK/<method>/`, which is not versioned, or next to the path of
`--output` (`output:` in the YAML). That path names a file, not a folder: `--output ~/runs/run1.json`
gives `~/runs/run1_<method><tags>.json` and the CSVs next to it, one set per method.

| File | Contents |
|---|---|
| `results_<method><tags>.json` | Configuration, aggregates, and every episode and robot. **Overwritten** by the next run with the same tags. |
| `results_<method><tags>_summary_<date>_<time>.csv` | One row per scenario, with the [main settings](#configuration-of-the-run-in-the-outputs) in the last columns |
| `results_<method><tags>_episodes_<date>_<time>.csv` | One row per episode, with the same last columns |

The tags separate runs that must not overwrite each other: `_cuda…` (device),
`_envN`, `_pstd<value>`, `_locstd<value>`, `_noperc` (`--perception off`), `_jit<value>`
(`--start-jitter`), `_steptime<value>ms` (`--steptime`), and `_partial` (`--scenarios`, which without
`--output` always writes to the same partial files). The other options have no tag (the noise
levels, the tolerances, `--radius-factor`, ...): to keep the default files, give such a run its own
`--output`.

`python -m src.bench.compare_methods A B` compares the JSONs of two methods episode by episode, with statistical
tests ([how](../../src/bench/README.md#paired-comparison)).

While a method is running, the scenarios that have finished are in
`results_<method><tags>.incomplete.json`. The final files are written, and that one is
removed, when the last scenario finishes: an interrupted run does not lose what was ready.

The JSON records the configuration of the run. `config.planner_parameters` and
`config.planner_calibration` have the `parameters` and the `calibrated` values of the YAML of the
method, and `config.checkpoint` the checkpoint used by a DRL method.

In the mixed scenarios, the JSON also has `robot_kinematics` (the kinematics of each
robot in the YAML), `kinematic_adapter: true`, `adapter_saturation_rate`, and
`kinematic_violation_rate_native`. The last two are the CSV columns
`adapter_saturation_rate_pct` and `kinematic_violation_rate_native_pct`, empty in the
other scenarios.

### Configuration of the run in the outputs

Every output shows the configuration file of the run and its main settings, with the values the run
used (a value typed on the command line replaces the one of the file here too):

```text
=== BENCHMARK SUMMARY — Method: ORCA | Device: CPU | Total Time: 1.88s ===
Config file: .../projects/BENCHMARK/configs/fast.yaml
Settings: episodes: 2 | max_steps: 10 | steptime: 50 | seed: 0 | start_jitter: 0.05 | goal_tolerance: 0.2
          velocity_epsilon: 0.01 | deadlock_time: 2.0 | stop_on_collision: false | perception: auto
          perception_pos_std: null | perception_pos_std_levels: [0.02, 0.05, 0.1] | lidar_std_levels: [0.01, 0.05, 0.3]
          radius_factor: 1.1
```

| Output | Where |
|---|---|
| Terminal and report | The two lines above, under the title of the table of each method |
| JSON | `config.config_file`, next to every other value of the configuration in `config` |
| CSVs | Last columns of every row: `config_file` and `config_<key>` (`config_episodes`, `config_steptime`, ...) |

The keys are the ones of the [configuration files](#configuration-files); the noise levels are
`[low, medium, high]`, and `yaml` means the value of the scenario YAMLs. `Config file: none` (empty
`config_file`) means that no file was read. The list is `run_settings` in
[`src/bench/report.py`](../../src/bench/report.py).

## Remaining Time

```text
Benchmark [======------------------] 600/2400  25.0% | ETA 21m 40s (max 1h 12m) | H_R14_env0 ep 100
```

`ETA` is the expected time until all the episodes of all the scenarios of the method finish, and
`max` is its upper estimate. Both are updated after each episode and appear after the first one
(`--` before it). With `--many-methods` they refer to the current method.

The cost of an episode has three parts, measured in the episodes that already finished
([`src/bench/progress.py`](../../src/bench/progress.py)):

| Part | What it includes |
|---|---|
| Setup | Reset of the environment, once per episode |
| Inference | The decision of the whole team, at each step |
| Reading | The rest of the step: sensors of the whole team, simulation, and metrics |

| Value | Times used | Steps of each episode left |
|---|---|---|
| `ETA` | the mean ones | the mean of the episodes of the scenario. Scenarios that did not begin: the mean of the others and of one more that takes `--max-steps` |
| `max` | the slowest reading and the slowest inference (means of an episode), and the slowest setup | `--max-steps` |

A scenario that already has episodes uses its own times. For the others, inference and reading are
taken per robot and multiplied by the robots of the scenario, read from its YAML. The LiDARs of IR-Sim
dominate the scenarios whose YAML has them (4 and the noisy ones of 5), so they are timed apart: three
readings of the whole team in each of those scenarios, before the first episode. The reading of a step
is not timed: it is the time of the episode minus the decision times, which the metrics already store.
The first five decisions of each scenario are left out (compilation).

The additional scenario of `--max-steps` stands for the ones in which a method deadlocks, which come
last in the list: without it they would never be expected, and the start of a run would be too
optimistic. Its weight decreases as the scenarios finish.

The estimate supposes that the load of the machine does not change. `max` is not an absolute limit: a
scenario that was not reached yet may be slower, per robot, than all the ones before it.

## Use from Python

```python
from pathlib import Path

from src.bench.benchmark import BenchmarkConfig, BenchmarkRunner

config = BenchmarkConfig(
    method="orca",
    scenarios=("NO_C_env1", "C_env1"),
    episodes=1,
    controller_options={"planner": {"t_h": 2.0}},  # overrides one parameter of the planner
    output_path=Path("~/tests/example.json"),
)
summary = BenchmarkRunner(config).run()
print(summary.scenarios["C_env1"]["individual_success_rate"])
```

The defaults of `BenchmarkConfig` are the built-in ones of the table of [Options](#options); it does not
read `default.yaml`. `controller_options["planner"]` replaces parameters of the method, and
`controller_options["radius_factor"]` the factor applied to the radii that the geometric planners see. The
run writes the JSON and the CSVs, but no report.
