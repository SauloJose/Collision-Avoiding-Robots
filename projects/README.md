# Test Projects

Each folder of `projects/` runs one method of [HeDCA-Bench](../README.md) in one scenario of IR-Sim, with a
window, to check its code and watch how it behaves. The method and its values are the ones of the benchmark.

The results of HeDCA-Bench do not come from here, but from [`BENCHMARK/`](BENCHMARK/README.md), its command line,
which runs the methods with fixed seeds and records the metrics.

| Project | Method | Default scenario |
|---|---|---|
| [`VO_proj`](VO_proj/README.md) | VO | `environments/teste/`, one robot among 22 obstacles |
| [`RVO_proj`](RVO_proj/README.md) | RVO | `NO_env2` |
| [`ORCA_proj`](ORCA_proj/README.md) | ORCA | `env4` |
| [`AVOCADO`](AVOCADO/README.md) | AVOCADO | `env2` |
| [`S-ORCA_proj`](S-ORCA_proj/README.md) | S-ORCA | `environments/teste/`, circle of 100 robots |
| [`NH_ORCA_proj`](NH_ORCA_proj/README.md) | NH-ORCA | `NO_NH_env2` |
| [`DD_AVOCADO`](DD_AVOCADO/README.md) | DD-AVOCADO | `NO_NH_env2` |
| [`DWA`](DWA/README.md) | DWA | `NH_env4` |
| [`Heter_CA`](Heter_CA/README.md) | Heter-CA | `NO_NH_env2` |
| [`RL_RVO_proj`](RL_RVO_proj/README.md) | RL-RVO | `NO_NH_env2` |
| [`HPSTN_proj`](HPSTN_proj/README.md) | HPSTN, and its training (`entryGym.py`) | `world_ro` |
| [`HYBRID_RL_proj`](HYBRID_RL_proj/README.md) | Hybrid-RL | `NO_NH_env2` |
| [`waypoints`](waypoints/README.md) | A team that follows a sequence of goals | `env6`; `WP_env6`, with six waypoints per robot, is in its own folder |
| [`basic_proj`](basic_proj/README.md) | None: preview of the worlds | `world_ro` |

## Options

The projects share one command line (`src/planner_entry.py`), and `--help` lists all of it. They run from any
folder.

```bash
python projects/ORCA_proj/entry.py                                  # the default scenario
python projects/ORCA_proj/entry.py --benchmark H_env3 --seed 3      # a scenario of the benchmark
python projects/ORCA_proj/entry.py --path ~/worlds/my_world.yaml    # any YAML
python projects/ORCA_proj/entry.py -n 10 --object-type static       # a test scenario
python projects/ORCA_proj/entry.py --no-render --max-steps 500      # without a window
```

| Option | Meaning |
|---|---|
| `--benchmark NAME` | A scenario of the benchmark, by its [name](../environments/README.md#naming) |
| `--path YAML` | Any IR-Sim YAML; a relative path starts at the root of the repository |
| `--world NAME` | One of the [shared worlds](../environments/README.md#shared-worlds) |
| `--teste`, `--congested`, `-n`, `--env-format`, `--robot-group`, `--kinematics`, `--object-type`, `--wide` | A [test scenario](../environments/README.md#test-scenarios) of `environments/teste/` |
| `--max-steps`, `--seed`, `--arrival-threshold`, `--start-jitter` | The episode. The starts are not displaced unless `--start-jitter` is given |
| `--robot-v-max`, `--robot-w-max` | Speed limits of the robots (m/s; rad/s, diff only), in place of the ones of the YAML. The `--v-max` of a method only limits what the planner asks for |
| `--no-render`, `--render-interval`, `--no-show-lidar` | The window |
| `--radius-factor`, and the ones of each method | Values of the planner, in place of the ones of the benchmark |
| `--checkpoint`, `--device` | Weights and device of a learned method |

The robots must have the kinematics of the method. A team that mixes omnidirectional and differential robots
runs through the [onboard converter](../src/bench/README.md#mixed-kinematics), as in the benchmark. The
communication noise and the localization error exist only in the benchmark; the noise of the LiDAR is in the YAML.

## Add a Test Project

A method registered in [`conf/methods/`](../conf/methods/README.md#add-a-method) needs only an `entry.py` that
calls `planner_main`:

```python
"""Run My Method (differential-drive robots) in IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner_entry import planner_main

# (option, parameter of the constructor, type, help)
OPTIONS = (("--gain", "gain", float, "Gain of the controller."),)

if __name__ == "__main__":
    planner_main("my_method", __doc__, OPTIONS, default_world="NH_env3")
```

`planner_main` reads the options, builds the world and the method as the benchmark does, runs one episode, and
prints how it ended:

| Argument | Meaning |
|---|---|
| `method` | Name of a YAML of `conf/methods/` |
| `description` | Text of `--help` |
| `options` | Parameters of the method that can be changed on the command line |
| `default_world` | Scenario of a run without options: a name or the path of a YAML |
| `num_robots`, `kinematics`, `wide` | Defaults of the options of the test scenarios, and the scenario of a project without `default_world` |
| `max_steps`, `show_lidar` | Defaults of `--max-steps` and `--show-lidar` |
| `after_step` | For drawings and messages: receives the array with the commands and returns the function called after each step, `callback(sim, step)`. Examples: [`DWA/entry.py`](DWA/entry.py) and [`waypoints/entry.py`](waypoints/entry.py) |

To train a policy, use `IRSimGymEnv` with an observation adapter and a reward function, as
`HPSTN_proj/entryGym.py` does ([Gymnasium interface](../docs/gymnasium-irsim-concepts.md#a-specialized-observation)).
