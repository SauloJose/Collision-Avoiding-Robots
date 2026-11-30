# Benchmark runner

Runs one or more registered methods on IR-Sim scenarios with deterministic seeds and
exports tables, CSVs, and JSON. `entry.py` forwards to `src/bench/benchmark.py`, so
these two commands are equivalent (from the repository root):

```powershell
python projects\BENCHMARK\entry.py --method orca --environment 1
python -m src.bench.benchmark --method orca --environment 1
```

The sources and parameters of each method, how the scenarios are chosen, how
mixed-kinematics teams are driven, the error models, and the metric definitions are in
[`src/bench/README.md`](../../src/bench/README.md).

## Choosing methods and scenarios

Registered methods: `orca`, `rvo`, `vo`, `avocado` (holonomic), `sorca`, `nhorca`, `ddavocado`,
`dwa`, `heterca` (non-holonomic), and `rlrvo`, `hpstn`, `hybridrl` (DRL). Each one is a YAML of
[`conf/methods/`](../../conf/methods/README.md), and a new YAML there is a new option of `--method`.
`python -m src.bench.check_methods` lists them with their configuration and tests each one.

```powershell
# One method on the 24 default scenarios of its type
python -m src.bench.benchmark --method avocado --episodes 30

# Several methods in sequence, only on environment 1
python -m src.bench.benchmark --many-methods orca nhorca dwa --environment 1

# Specific scenarios (names or YAML paths)
python -m src.bench.benchmark --method dwa --scenarios NH_R14_env0 C_env1
```

| Option | Scenarios executed |
|---|---|
| (none) | The 24 default scenarios of the method's type |
| `--environment N [N ...]` | Only environment `N` (0 to 5), already filtered for the method's type |
| `--scenarios name ...` | Exactly the listed names or YAML paths, without filtering |

`--environment` (formerly `--cenario`, still accepted) and `--scenarios` are mutually exclusive.
In environment 1, the selection
includes the mixed-kinematics scenarios (`env1`, `C_env1`, `COR_env1`, and their `NO_`
versions); they and `env6` (`--scenarios env6`) are run by every method through the
[onboard converter](../../src/bench/README.md#mixed-kinematics-scenario-1), with no
extra option.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--method`, `--many-methods` | `hpstn` (`DEFAULT_METHOD` in `src/bench/methods.py`) | Method or methods to run |
| `--episodes` | `10` | Episodes per scenario |
| `--max-steps` | `500` | Steps per episode (`0.1 s` each in the benchmark YAMLs) |
| `--seed` | `0` | Base seed |
| `--start-jitter` | `0.05` | Maximum displacement (m) of each start, drawn from the episode seed and equal for every method (see [Reproducibility](../../src/bench/README.md#reproducibility)); `0` disables it |
| `--goal-tolerance` | `0.2` | Distance (m) at which a robot has arrived |
| `--velocity-epsilon`, `--deadlock-time` | `0.01`, `2.0` | Speed (m/s) and duration (s) that define a freeze |
| `--acceleration-limits A B` | off | Acceleration limits checked by the kinematic violation metric |
| `--stop-on-collision` | off | End the episode at the first collision |
| `--checkpoint` | per method | Checkpoint of the DRL methods |
| `--device` | `cpu` | `cpu`, `cuda`, or `cuda:N`, only for the DRL methods |
| `--perception {auto,off}` | `auto` | Communication noise from the scenario suffix, or disabled |
| `--perception-pos-std` | per suffix | Position noise (m) applied to **all** scenarios of the run |
| `--perception-vel-alpha` | `0.3` | Smoothing of the estimated velocity (`1` = no filter) |
| `--render` | off | Open the simulation window |
| `--show-lidar`, `--no-show-lidar` | per method | Draw the LiDAR in the window (default: `draw_lidar` of the YAML of the method; off for `orca`, `nhorca`, `avocado`, `ddavocado`, `rlrvo`) |
| `--output` | see below | Output path |

## Output

The run shows a progress bar and prints a summary table and a per-scenario breakdown at
the end. Files go to `output_dir/BENCHMARK/<method>/`, which is not versioned:

| File | Contents |
|---|---|
| `results_<method><tags>.json` | Configuration, aggregates, and every episode and robot. **Overwritten** by the next run with the same tags. |
| `results_<method><tags>_summary_<date>_<time>.csv` | One row per scenario |
| `results_<method><tags>_episodes_<date>_<time>.csv` | One row per episode |

The tags separate runs that must not overwrite each other: `_cuda…` (device),
`_envN`, `_pstd<value>`, `_noperc` (`--perception off`), `_jit<value>`
(`--start-jitter`), and `_partial` (`--scenarios`, which without `--output` always writes to
the same partial files).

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

## Use from Python

```python
from pathlib import Path

from src.bench import BenchmarkConfig, BenchmarkRunner

config = BenchmarkConfig(
    method="orca",
    scenarios=("NO_C_env1", "C_env1"),
    episodes=1,
    max_steps=500,
    goal_tolerance=0.2,
    velocity_epsilon=0.01,
    deadlock_time=2.0,
    controller_options={"planner": {"t_h": 2.0}},  # overrides one parameter of the planner
    output_path=Path("output_dir/BENCHMARK/orca/example.json"),
)
summary = BenchmarkRunner(config).run()
print(summary.scenarios["C_env1"]["individual_success_rate"])
```

The defaults of `BenchmarkConfig` differ from the command line (`episodes=50`,
`goal_tolerance=0.5`, `velocity_epsilon=0.02`, `deadlock_time=10.0`), so set them
explicitly when the results must be comparable. `controller_options["planner"]` replaces
constructor parameters of the geometric planners, and `controller_options["radius_factor"]`
the factor applied to the radii they see.

To add a method, see [`conf/methods/README.md`](../../conf/methods/README.md#add-a-method): it takes
the file of the method and one YAML.
