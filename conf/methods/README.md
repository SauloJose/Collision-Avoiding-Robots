# Methods of HeDCA-Bench

Each `<name>.yaml` of this folder is one method of [HeDCA-Bench](../../README.md): it points to
the file of the method and saves its configuration. The file name is the name used in `--method`.
The benchmark reads this folder, so its code does not change when a method is added. What each value
means and where it comes from is in [`docs/methods.md`](../../docs/methods.md).

## Add a Method

1. **Write the controller** in `src/`, for example `src/my_method.py`:

   ```python
   import numpy as np


   class PyMyMethod:
       def __init__(self, dt, v_max, w_max, gain=1.0):
           self.v_max, self.w_max, self.gain = v_max, w_max, gain

       def reset(self, seed=None):
           """Start of an episode."""

       def compute_control(self, i, positions, thetas, velocities, commands, goals, radii, obstacles):
           """[v, w] of robot i."""
           return np.array([0.0, 0.0])
   ```

   A differential method (`diff`) has `compute_control`; a holonomic one (`omni`) has
   `compute_velocity` and `compute_velocities`. The arguments are explained in
   [`src/README.md`](../../src/README.md#planner-interfaces).

2. **Copy** [`_template.yaml`](./_template.yaml) to `my_method.yaml` and fill it in:

   ```yaml
   label: My Method
   file: src/my_method.py
   class: PyMyMethod
   kinematics: diff
   scenario:
     dt: time_step
     v_max: v_max
     w_max: w_max
   calibrated:
     gain: 2.0
   ```

3. **Check** it. This runs a few steps without objects, with noise, and in a mixed team:

   ```powershell
   python -m src.bench.check_methods my_method
   ```

4. **Run** it like any other method, with `--render` to watch it:

   ```powershell
   python -m src.bench.benchmark --method my_method --environment 1
   ```

5. **Document and test** it: a section with its values in [`docs/methods.md`](../../docs/methods.md),
   and a class in `tests/test_methods.py` that compares it with its authors.

The scenarios, the conversion of commands in mixed teams, the noise, and the metrics come from the
fields of the YAML, so a [test project](../../projects/README.md#add-a-test-project) is optional. The
tests of the benchmark run every planner of this folder, the new one included, in scenarios with and
without obstacles and in mixed teams.

## Fields

| Field | Required | Meaning |
|---|---|---|
| `label` | yes | Name in the messages. |
| `file` | yes | File of the method, relative to the root of the repository. |
| `class` | planners | Class in that file. |
| `loader` | learned methods | Function in that file (see [below](#learned-methods)). Give `class` or `loader`, not both. |
| `kinematics` | yes | Kinematics of the commands: `omni` = `[forward, lateral]`, `diff` = `[v, w]`. It also chooses which scenarios of [`conf/scenarios.yaml`](../scenarios.yaml) the method runs: the ones whose robots have this kinematics (`H_` or `NH_`), and the mixed ones. |
| `draw_lidar` | no (`true`) | Draw the LiDAR with `--render`. |
| `scenario` | no (`dt`, `v_max`) | Constructor parameters that come from the scenario, `parameter: value`. |
| `parameters` | no | Parameters with a fixed value: of the constructor (planners) or given to the `loader` (learned methods). The others keep the default of the class. |
| `calibrated` | no | Values calibrated by us, in place of the authors'. Either a table or the name of another method, to use its table (`ddavocado.yaml` uses the one of `avocado`). |
| `checkpoint` | no | Default checkpoint of a learned method; `--checkpoint` replaces it. |

The values accepted in `scenario`:

| Value | What it is |
|---|---|
| `time_step` | Time step of the YAML of the scenario (s) |
| `v_max`, `w_max` | Lowest speed and turn limits of the team |
| `v_min` | Highest minimum speed of the team (0 = no reverse) |
| `v_max_per_robot`, `w_max_per_robot` | The limits of each robot, as an array |
| `goal_tolerance` | Distance at which a robot has arrived (`--goal-tolerance`) |

When `scenario` is given, it replaces the default: list `dt` and `v_max` too if the class needs them.
A name that the class does not accept, an unknown field, or a parameter given twice is an error, never
ignored. A file whose name starts with `_` is not a method (template or draft).

## Change a Calibrated Value

Edit the `calibrated` table of the YAML. The methods that have one:

| Method | Table |
|---|---|
| `orca` | [`orca.yaml`](./orca.yaml) |
| `avocado` | [`avocado.yaml`](./avocado.yaml) |
| `ddavocado` | the one of `avocado` |

To calibrate another method, add the table to its YAML. To return to the authors' values, remove the
table: they are the defaults of the classes. Update the table of the method in
[`docs/methods.md`](../../docs/methods.md) too. To try a value without editing anything, see
[In a single run](../README.md#in-a-single-run).

## Learned Methods

A learned method points to a function instead of a class. It receives `options` (`checkpoint`,
`device`, `arrival_threshold`, and the `parameters` of the YAML), is called once per run, and returns
a `PolicySetup`:

```python
from src.bench.methods import PolicySetup


def load(options):
    policy = MyPolicy(options["checkpoint"], device=options["device"], **options["parameters"])
    return PolicySetup(
        make_policy=lambda env, options: policy,  # object with act(observation) -> (N, 2)
        observation_adapter=MyObservationAdapter(),  # None: the observation of IRSimGymEnv
    )
```

`make_policy` is called once per scenario; a policy that depends on the team is built there
(`src/nn/rlrvo/method.py`). With communication noise or localization error, `options["perception"]` has the
`PerceptionNoise`, and an observation adapter with a `perception` attribute receives it. A method that
does not use the other robots takes its own position from `perception.localize`. The work of the adapter is
part of the decision time; one that simulates its own LiDAR does it in an optional `sense(sim)`, which is
not (`src/nn/hybridrl/hybrid_rl_observation.py`). The network goes to
`options["device"]` through `resolve_device` (`src/nn/device.py`), which refuses a GPU that is not
available. The existing ones are `src/nn/hpstn/method.py`, `src/nn/hybridrl/method.py`, and
`src/nn/rlrvo/method.py`. In the last two, `parameters` are the fields of `HybridRLConfig` and
`RLRVOConfig`; the configuration of HPSTN comes with the checkpoint.
