# Testing HeDCA-Bench

How to check the code after installing it, after changing a method, and before a long run. There
are three levels:

| Level | Command | What it answers | Time |
|---|---|---|---|
| [Unit tests](#1-unit-tests) | `python -m unittest <module>` | Does each method follow its article, and does the benchmark measure what it says? | about 1 min in all |
| [Method check](#2-checking-the-registered-methods) | `python -m src.bench.check_methods` | Does every registered method run in the benchmark? | about 15 s |
| [Short run](#3-short-runs-of-the-benchmark) | `python -m src.bench.benchmark --config <file>` | What does a change do to the metrics, on a few scenarios? | seconds to minutes |

The unit tests and the method check write only to temporary folders. The short runs write where
their configuration file says, so [section 3](#3-short-runs-of-the-benchmark) explains how to keep
them away from `output_dir/` and `projects/BENCHMARK/results/`, where the results of the benchmark
are. The times were measured on a laptop, on the CPU.

## Before You Start

- Run every command from the root of the repository: the tests import the code as `src.…`.
- Activate the environment of the [installation](../README.md#installation). The tests need the
  same packages as the benchmark.
- **Without the AVOCADO library** (`pip install ./extras/pyavocado`, which needs a C++ compiler),
  some tests cannot run:
  - `src.test_methods` skips the tests of AVOCADO and DD-AVOCADO, and the comparison of ORCA with
    its C++ code. It ends with `OK (skipped=21)`.
  - `src.bench.test_benchmark` (11 errors) and `src.test_onboard_converter` (14 errors) stop with
    `ModuleNotFoundError: No module named 'avocado'` in the cases that run those two methods.
  - `check_methods` reports `avocado` and `ddavocado` as `FAILED`.

  These errors come from the installation, not from the code.

## 1. Unit Tests

```powershell
# Everything: 200 tests (about 1 min)
python -m unittest src.test_methods src.test_onboard_converter src.bench.test_benchmark src.nn.test_observations src.nn.rlrvo.test_rl_rvo_obs src.nn.rlrvo.test_rl_rvo_runner
```

Name the modules: `python -m unittest discover` finds no test, because `src/` has no
`__init__.py`.

| Module | Tests | What it checks | Time |
|---|---|---|---|
| `src.test_methods` | 77 | Each geometric planner against its article: reproduced figures and tables, the authors' values, and the equations. One class per method (below). | 30 s |
| `src.bench.test_benchmark` | 72 | The registration of the methods by YAML, the adapter between IR-Sim and the planners, the scenarios and the list of `conf/scenarios.yaml`, the sequences of goals ([waypoints](waypoints.md)), the runner and its output files, the configuration files, the remaining time, and the metrics. | 32 s |
| `src.test_onboard_converter` | 9 | Teams with mixed kinematics: the conversion of the commands, and every method in every mixed scenario. | 12 s |
| `src.nn.test_observations` | 16 | The observations and sub-policies of Hybrid-RL, and the observations of HPSTN. | 12 s |
| `src.nn.rlrvo.test_rl_rvo_obs`, `src.nn.rlrvo.test_rl_rvo_runner` | 26 | The observation, the actions, and the checkpoints of RL-RVO. | 4 s |

The classes of `src.test_methods`:

| Method | Class |
|---|---|
| VO | `VOTests` |
| RVO | `RVOTests` |
| ORCA | `ORCATests`, and `ORCAReferenceTests`, which compares it with RVO2 in C++ (needs AVOCADO) |
| S-ORCA | `SORCATests` |
| NH-ORCA | `NHORCATests` |
| AVOCADO | `AVOCADOTests` (needs AVOCADO) |
| DD-AVOCADO | `DDAVOCADOTests` (needs AVOCADO) |
| DWA | `DWATests` |
| Heter-CA | `HeterCATests` |

To run part of a module:

```powershell
python -m unittest src.test_methods.DWATests                             # one class
python -m unittest src.test_methods.DWATests.test_reverse_is_rejected    # one test
python -m unittest -k corridor src.test_methods                          # the tests whose name contains "corridor"
python -m unittest -v src.test_methods.HeterCATests                      # prints the name of each test
```

### When a Test Fails

The name of a test says what it checks, so it is the first clue. Some failures mean that a rule of
the benchmark was broken, not that the code has a bug:

| Test | It fails when | What to do |
|---|---|---|
| `test_values_are_the_authors`, `test_weights_are_the_authors`, `test_table_1_and_adaptation_are_the_defaults` | a default of a method is no longer the one of its article | If the change is intended, record it as "ours" in [`conf/README.md`](../conf/README.md) and in [`method-parameters.md`](method-parameters.md), then update the test. |
| `test_only_orca_and_the_avocado_methods_use_calibrated_values` | another method gets a `calibrated` table | The same: every calibration is listed and justified in `conf/README.md`. |
| `test_benchmark_code_does_not_name_the_methods` | `src/bench/benchmark.py`, `controllers.py`, or `methods.py` names a method | Put what is specific to a method in its YAML ([`conf/methods/README.md`](../conf/methods/README.md)). |
| `test_default_file_has_every_option` | [`projects/BENCHMARK/configs/default.yaml`](../projects/BENCHMARK/configs/default.yaml) lacks an option or has an unknown one | Keep every key. To use the built-in default, write `null` instead of deleting the key. |
| `test_every_benchmark_yaml_is_consistent`, with "write a sequence of goals as [[[x, y, theta], ...]]" | a robot of a scenario has a `goal` with two levels, of which IR-Sim keeps only the first goal | Write the sequence with three levels ([waypoints](waypoints.md#the-yaml-needs-three-levels)). |
| `test_a_sequence_of_goals_needs_three_levels_in_the_yaml`, `test_the_episode_ends_only_at_the_last_goal` | a new version of IR-Sim changed how it reads or keeps the goals (`robot._goal`, read only in `src/scene.py`) | Adapt `final_goal`, `goals_left`, and `advance_goals` in `src/scene.py`, and the YAML form in [`waypoints.md`](waypoints.md). |

## 2. Checking the Registered Methods

```powershell
python -m src.bench.check_methods              # every method of conf/methods (about 15 s)
python -m src.bench.check_methods dwa heterca  # only these
```

For each method, the check:
- prints the configuration read from its YAML: file, class, `parameters`, `calibrated`, and
  checkpoint;
- runs 1 episode of 5 steps in three scenarios: one without objects (`NO_H_R6_env0` or
  `NO_NH_R6_env0`), one with LiDAR noise (`H_env5_high` or `NH_env5_high`), and the mixed team
  `C_env1`;
- writes to a temporary folder that is deleted at the end;
- answers `OK` or `FAILED:` with the error. The exit code is 1 if any method failed.

Run it after the installation, after editing a `conf/methods/<name>.yaml`, and after adding a
method. It checks that a method runs, not that it is right: that is the job of the unit tests.

## 3. Short Runs of the Benchmark

To see what a change does to the metrics before a full run, run the benchmark on one or two
scenarios with a few episodes. Two rules keep the results of the benchmark intact:

1. **Use a configuration file of your own.** Do not edit `projects/BENCHMARK/configs/default.yaml`
   for a test: it is the configuration of the plain run. A file given with `--config` is read *in
   its place*. The keys it leaves out take the built-in defaults, not the values of `default.yaml`.
2. **Send the outputs out of the result folders.** Without `output` and `report`, the run writes
   to `output_dir/BENCHMARK/<method>/` and replaces the report
   `projects/BENCHMARK/results/benchmark_data.txt` (see [Output](../projects/BENCHMARK/README.md#output)).

For example, a file outside the repository, `D:/tests/dwa_smoke.yaml`:

```yaml
method: dwa
scenarios: [NH_R14_env0]
episodes: 1
output: D:/tests/dwa_smoke/results.json   # results_dwa.json and two CSVs in D:/tests/dwa_smoke
report: D:/tests/dwa_smoke/report.txt
```

```powershell
python -m src.bench.benchmark --config D:/tests/dwa_smoke.yaml
# The command line replaces the options of the file
python -m src.bench.benchmark --config D:/tests/dwa_smoke.yaml --episodes 3 --render
```

[`conf/scenarios.yaml`](../conf/scenarios.yaml) lists the names of the scenarios, and
`environment: [N]` takes the ones listed under `N`. The keys of the file are described in
[Configuration files](../projects/BENCHMARK/README.md#configuration-files).

### Trying Another Value of a Parameter

There are two ways, and neither changes the defaults.

**From Python, with `controller_options`.** Nothing has to be cleaned up afterwards, and only the
file of `output_path` is written: there is no report.

```python
from src.bench import BenchmarkConfig, BenchmarkRunner

BenchmarkRunner(BenchmarkConfig(
    method="dwa",
    scenarios=("NH_R14_env0",),
    episodes=1,
    goal_tolerance=0.2,
    velocity_epsilon=0.01,
    deadlock_time=2.0,
    controller_options={"planner": {"obstacle_range": 5.0}},
    output_path="D:/tests/dwa_range5/results.json",
)).run()
```

Some defaults of `BenchmarkConfig` differ from the ones of the command line, so the example sets
them (see [Use from Python](../projects/BENCHMARK/README.md#use-from-python)).

**With a temporary copy of the YAML of the method.** Use it to compare the two values side by side
from the command line:

1. Copy `conf/methods/dwa.yaml` to `conf/methods/dwa_test.yaml`.
2. In the copy, change `label` (for example, to `DWA-test`) and set the value under `parameters`.
3. Add `many_methods: [dwa, dwa_test]` to your configuration file, in place of `method`. Both
   methods then run on the same scenarios and seeds.

The copy is a new method. While it exists, `check_methods` and the tests of the benchmark run it
too. **Delete it when you are done.**

### Cleaning Up

- Delete the method YAMLs and the configuration files you created inside the repository.
- Run `git status`: it should list only the changes you mean to keep.
- The output folders are outside the repository: keep them or delete them.

## 4. Watching a Method

- `--render` (or `render: true`) opens the window during a short run.
- The test projects of `projects/` run one method in IR-Sim, with a window. They use the scenarios
  of the benchmark or the test worlds of `environments/teste/` (`--teste`). See
  [Test projects](../README.md#test-projects).
- `python environments/benchmark/test.py --environment <scenario YAML>` opens a scenario without
  controllers and saves a picture of its start in `output_dir/print_scenarios/<name>/`.

## Before a Full Run

1. Run all the unit tests: every one passes.
2. Run `python -m src.bench.check_methods`: every method is `OK`.
3. Make a short run of each method you changed, with the outputs outside the result folders.
4. Run `git status`:
   - no temporary file is left;
   - every value you changed is recorded in `conf/README.md` and in `method-parameters.md`.
