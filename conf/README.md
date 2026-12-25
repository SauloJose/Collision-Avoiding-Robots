# Configuration of HeDCA-Bench

What the benchmark runs is described by YAMLs, not by code:

| Path | Contents |
|---|---|
| [`methods/`](methods/README.md) | One YAML per method: its file, its kinematics, and its values. The file name is the name used in `--method` |
| [`scenarios.yaml`](scenarios.yaml) | The scenarios that a run executes, by environment ([how to add one](../environments/README.md#add-a-scenario)) |
| [`../projects/BENCHMARK/configs/`](../projects/BENCHMARK/configs/default.yaml) | The options of a run: episodes, seeds, noise levels, outputs ([configuration files](../projects/BENCHMARK/README.md#configuration-files)) |

Every value of every method, next to the one of its authors and with the reason of each choice, is in
[`docs/methods.md`](../docs/methods.md).

## How to Change a Value

| What | Where |
|---|---|
| Calibrated values of ORCA, AVOCADO, and DD-AVOCADO | `calibrated` in [`methods/orca.yaml`](methods/orca.yaml) and [`methods/avocado.yaml`](methods/avocado.yaml) (DD-AVOCADO uses the second) |
| Any other parameter of a method, in every run | `parameters` in `methods/<name>.yaml` ([fields](methods/README.md#fields)) |
| Authors' values | The defaults of each class: `src/<method>.py`, `RLRVOConfig` in [`rl_rvo_policy.py`](../src/nn/rlrvo/rl_rvo_policy.py), `HybridRLConfig` in [`hybrid_rl_policy.py`](../src/nn/hybridrl/hybrid_rl_policy.py), and `src/nn/hpstn/models/<checkpoint>/config.yaml` |
| Radius factor | `RADIUS_FACTOR` in [`src/adapter.py`](../src/adapter.py); `--radius-factor` in a single run |
| Noise levels | [Options of the run](../projects/BENCHMARK/README.md#noise-levels) |
| Limits and size of the robots, time step | YAMLs of `environments/benchmark/`; `--steptime` in a single run |

When a value of a method changes, update its table in [`docs/methods.md`](../docs/methods.md) too.

### In a Single Run

`controller_options["planner"]` replaces parameters of a method without editing any file:

```python
from src.bench.benchmark import BenchmarkConfig, BenchmarkRunner

config = BenchmarkConfig(
    method="dwa",
    scenarios=("NH_env3",),
    episodes=1,
    controller_options={"planner": {"alpha": 0.2, "beta": 0.4, "gamma": 0.4}},
    output_path="D:/tests/dwa_weights.json",
)
BenchmarkRunner(config).run()
```

Each results file records what the run used: the calibrated values in `config.planner_calibration`, the
`parameters` of the YAML in `config.planner_parameters`, and the changes above in
`config.controller_options`.
