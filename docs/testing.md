# Testing HeDCA-Bench

How to check the code after installing it, after changing a method, and before a long run:

| Level | Command | What it answers | Time |
|---|---|---|---|
| [Unit tests](#1-unit-tests) | `python -m unittest discover tests` | Does each method follow its article, and does the benchmark measure what it says? | about 70 s |
| [Method check](#2-checking-the-registered-methods) | `python -m src.bench.check_methods` | Does every registered method run in the benchmark? | about 15 s |
| [Short run](#3-short-runs-of-the-benchmark) | `python -m src.bench.benchmark --config <file>` | What does a change do to the metrics, on a few scenarios? | seconds to minutes |

The unit tests and the method check write only to temporary folders. A short run writes where its configuration
file says; [section 3](#3-short-runs-of-the-benchmark) explains how to keep it away from `output_dir/` and
`projects/BENCHMARK/results/`, where the results of the benchmark are. The times are of a laptop, on the CPU;
the first run after the installation, or after a change in a compiled function, takes some 25 s more, while
Numba compiles.

## Before You Start

- Run every command from the root of the repository, in the environment of the
  [installation](../README.md#installation). The tests need no other package.
- **Without the AVOCADO library** (`pip install ./extras/pyavocado`, which needs a C++ compiler), the tests that
  run AVOCADO and DD-AVOCADO are skipped in `tests.test_methods` and stop with
  `ModuleNotFoundError: No module named 'avocado'` in the other modules, and `check_methods` reports the two
  methods as `FAILED`. These errors come from the installation, not from the code.

## 1. Unit Tests

```bash
python -m unittest discover tests                                          # everything
python -m unittest tests.test_methods                                      # one module
python -m unittest tests.test_methods.DWATests                             # one class
python -m unittest tests.test_methods.DWATests.test_reverse_is_rejected    # one test
python -m unittest -k corridor tests.test_methods                          # the tests whose name contains "corridor"
```

`-v` prints the name of each test.

| Module | What it checks | Time |
|---|---|---|
| `tests.test_methods` | Each geometric planner against its article: figures, tables, equations, and the authors' values. One class per method; `ORCAReferenceTests` compares ORCA with the C++ code of its authors. | 10 s |
| `tests.test_benchmark` | The registration of the methods, the adapter between IR-Sim and the planners, the environment, the scenarios, the runner and its files, the configuration files, the remaining time, and the metrics. | 35 s |
| `tests.test_onboard_converter` | Teams with mixed kinematics: the conversion of the commands, and every method in every mixed scenario. | 15 s |
| `tests.test_observations` | Hybrid-RL (observation and hybrid control) and HPSTN (observation, actions, reward, and training). | 5 s |
| `tests.test_rl_rvo_obs`, `tests.test_rl_rvo_policy` | The observation, the actions, and the checkpoints of RL-RVO. | 1 s |
| `tests.test_compare_methods` | The paired comparison of two runs: the statistics, the pairing, and the warnings. | 1 s |
| `tests.test_projects` | The scenario options of the test projects, one step of the project of each method, and a README in every project. | 6 s |

### When a Test Fails

The name of a test says what it checks. Some failures mean that a rule of the benchmark was broken, not that the
code has a bug:

| Test | It fails when | What to do |
|---|---|---|
| `test_values_are_the_authors`, `test_weights_are_the_authors`, `test_table_1_and_adaptation_are_the_defaults` | a default of a method is no longer the one of its article | If the change is intended, record it in the table of the method in [`docs/methods.md`](methods.md), then update the test. |
| `test_only_orca_and_the_avocado_methods_use_calibrated_values` | another method gets a `calibrated` table | The same: every calibration is listed and justified in [`docs/methods.md`](methods.md#calibrated-values). |
| `test_benchmark_code_does_not_name_the_methods` | a module of `src/bench/` names a method | Put what is specific to a method in its YAML ([`conf/methods/README.md`](../conf/methods/README.md)). |
| `test_default_file_has_every_option` | [`projects/BENCHMARK/configs/default.yaml`](../projects/BENCHMARK/configs/default.yaml) lacks an option or has an unknown one | Keep every key. To use the built-in default, write `null` instead of deleting the key. |
| `test_every_benchmark_yaml_is_consistent` | a scenario breaks a convention: names, colors, limits, overlaps, or a sequence of goals with two levels | Follow the message; the sequence needs [three levels](waypoints.md#the-yaml-needs-three-levels). |
| `test_a_sequence_of_goals_needs_three_levels_in_the_yaml`, `test_the_episode_ends_only_at_the_last_goal` | a new version of IR-Sim changed how it reads or keeps the goals (`robot._goal`, read only in `src/scene.py`) | Adapt `final_goal`, `goals_left`, and `advance_goals` in `src/scene.py`, and the YAML form in [`waypoints.md`](waypoints.md). |

## 2. Checking the Registered Methods

```bash
python -m src.bench.check_methods              # every method of conf/methods
python -m src.bench.check_methods dwa heterca  # only these
```

For each method, the check:

- prints the configuration read from its YAML: file, class, `parameters`, `calibrated`, and checkpoint;
- runs 1 episode of 5 steps in three scenarios: one without objects (`NO_H_R6_env0` or `NO_NH_R6_env0`), one with
  LiDAR noise (`H_env5_high` or `NH_env5_high`), and the mixed team `C_env1`;
- writes to a temporary folder that is deleted at the end;
- answers `OK` or `FAILED:` with the error. The exit code is 1 if any method failed.

Run it after the installation, after editing a `conf/methods/<name>.yaml`, and after adding a method. It checks
that a method runs, not that it is right: that is the job of the unit tests.

## 3. Short Runs of the Benchmark

To see what a change does to the metrics before a full run, use one or two scenarios with a few episodes. Two
rules keep the results of the benchmark intact:

1. **Use a configuration file of your own.** `projects/BENCHMARK/configs/default.yaml` is the configuration of the
   plain run. A file given with `--config` is read *in its place*: the keys it leaves out take the built-in
   defaults, not the values of `default.yaml`.
2. **Send the outputs out of the result folders.** Without `output` and `report`, the run writes to
   `output_dir/BENCHMARK/<method>/` and replaces the report `projects/BENCHMARK/results/benchmark_data.txt`
   ([Output](../projects/BENCHMARK/README.md#output)).

For example, a file outside the repository, `~/tests/dwa_smoke.yaml`:

```yaml
method: dwa
scenarios: [NH_R14_env0]
episodes: 1
output: ~/tests/dwa_smoke/results.json   # results_dwa.json and two CSVs in ~/tests/dwa_smoke
report: ~/tests/dwa_smoke/report.txt
```

```bash
python -m src.bench.benchmark --config ~/tests/dwa_smoke.yaml
# The command line replaces the options of the file
python -m src.bench.benchmark --config ~/tests/dwa_smoke.yaml --episodes 3 --render
```

[`conf/scenarios.yaml`](../conf/scenarios.yaml) lists the names of the scenarios, and `environment: [N]` takes the
ones listed under `N`. The keys of the file are in
[Configuration files](../projects/BENCHMARK/README.md#configuration-files).

### Trying Another Value of a Parameter

There are two ways, and neither changes the defaults.

**From Python, with `controller_options`.** Nothing has to be cleaned up afterwards, and only the files of
`output_path` are written: there is no report.

```python
from src.bench.benchmark import BenchmarkConfig, BenchmarkRunner

BenchmarkRunner(BenchmarkConfig(
    method="dwa",
    scenarios=("NH_R14_env0",),
    episodes=1,
    controller_options={"planner": {"obstacle_range": 5.0}},
    output_path="~/tests/dwa_range5/results.json",
)).run()
```

**With a temporary copy of the YAML of the method**, to compare the two values side by side from the command line:

1. Copy `conf/methods/dwa.yaml` to `conf/methods/dwa_test.yaml`.
2. In the copy, change `label` (for example, to `DWA-test`) and set the value under `parameters`.
3. Add `many_methods: [dwa, dwa_test]` to your configuration file, in place of `method`. Both methods then run on
   the same scenarios and seeds.

The copy is a new method: while it exists, `check_methods` and the tests of the benchmark run it too. **Delete it
when you are done.**

## 4. Watching a Method

- `--render` (or `render: true`) opens the window during a short run.
- A [test project](../projects/README.md) runs one method in one scenario, with a window.
- `python environments/benchmark/test.py --environment <scenario YAML>` opens a scenario without controllers and
  saves a picture of its start in `output_dir/print_scenarios/<name>/`.

## Before a Full Run

1. Run all the unit tests: every one passes.
2. Run `python -m src.bench.check_methods`: every method is `OK`.
3. Make a short run of each method you changed, with the outputs outside the result folders.
4. Run `git status`: no temporary file is left, and every value you changed is recorded in
   [`docs/methods.md`](methods.md).
