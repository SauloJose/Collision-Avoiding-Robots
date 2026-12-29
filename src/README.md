# Source Modules

The methods of [HeDCA-Bench](../README.md), what connects them to IR-Sim, and the benchmark itself.

| Module | Main names | Purpose |
|---|---|---|
| [`vo.py`](vo.py), [`rvo.py`](rvo.py), [`orca.py`](orca.py), [`avocado.py`](avocado.py) | `PyVO`, `PyRVO`, `PyORCA`, `PyAVOCADO` | [Holonomic planners](#holonomic-planners) |
| [`sorca.py`](sorca.py), [`nhorca.py`](nhorca.py), [`ddavocado.py`](ddavocado.py), [`dwa.py`](dwa.py), [`heterca.py`](heterca.py) | `PySORCA`, `PyNHORCA`, `PyDDAVOCADO`, `PyDWA`, `PyHeterCA` | [Differential planners](#differential-planners) |
| [`nn/hpstn/`](nn/hpstn/README.md), [`nn/rlrvo/`](nn/rlrvo/README.md), [`nn/hybridrl/`](nn/hybridrl/) | `HPSTNPolicy`, `RLRVOPolicy`, `HybridRLPolicy` | Learned methods: network, observation, and `method.py`, which the benchmark loads. HPSTN also has its training |
| [`nn/device.py`](nn/device.py) | `resolve_device` | CPU or GPU of a network; a GPU that is not available is an error |
| [`scene.py`](scene.py) | `read_obstacles`, `Obstacles`, `goal`, `velocity` | Reads the IR-Sim world: robots, goals, static circles, polygons, and moving obstacles |
| [`adapter.py`](adapter.py) | `IRSimAdapter` | [Calls a planner](#ir-sim-adapter) with the state of IR-Sim and returns the commands |
| [`onboard_converter.py`](onboard_converter.py) | `install_onboard_converters` | Lets one method drive a team that mixes omnidirectional and differential robots ([how](bench/README.md#mixed-kinematics)) |
| [`lidar.py`](lidar.py) | `WorldLidar` | LiDAR over the true geometry of the world, with the noise of the YAML (Heter-CA and Hybrid-RL) |
| [`gymnasium_env.py`](gymnasium_env.py) | `IRSimGymEnv` | An IR-Sim YAML as a Gymnasium environment ([interface](../docs/gymnasium-irsim-concepts.md)) |
| [`gymnasium_runner.py`](gymnasium_runner.py) | `run_gymnasium_policy` | The loop of one episode, for the test projects |
| [`planner_entry.py`](planner_entry.py), [`world_utils.py`](world_utils.py) | `planner_main`, `add_environment_arguments` | Command line of the [test projects](../projects/README.md), and its options that choose the scenario |
| [`bench/`](bench/README.md) | `BenchmarkConfig`, `BenchmarkRunner` | The benchmark: scenarios, noise, metrics, and reports |

A new method is its file here and one YAML in [`conf/methods/`](../conf/methods/README.md#add-a-method); no other
file changes. Where each method comes from, its values, and what each implementation decides are in
[`docs/methods.md`](../docs/methods.md).

## Planner Interfaces

Every planner has `reset(seed)`, called at the start of an episode, and one of the two interfaces below.

### Holonomic Planners

```python
import numpy as np

from src.orca import PyORCA

planner = PyORCA(dt=0.1, v_max=1.0)
velocities = planner.compute_velocities(
    positions=np.array([[1.0, 1.0], [3.0, 3.0]]),  # (N, 2)
    velocities=np.zeros((2, 2)),                    # (N, 2), world frame
    goals=np.array([[9.0, 9.0], [1.0, 1.0]]),       # (N, 2)
    radii=np.array([0.3, 0.3]),                     # (N,)
)
```

The result is an `(N, 2)` array of velocities in the world frame. `compute_velocity(index, ...)` decides for a
single robot, with the same arguments. The optional last argument is an `Obstacles` tuple (`scene.py`) with
static circles, polygons in counter-clockwise order (two vertices make a segment), and moving obstacles.

### Differential Planners

```python
import numpy as np

from src.nhorca import PyNHORCA

planner = PyNHORCA(dt=0.1, v_max=1.5, w_max=1.5)
control = planner.compute_control(  # [v, w] of one robot
    0,                                   # index of the robot
    np.array([[1.0, 1.0], [3.0, 3.0]]),  # positions (N, 2)
    np.array([0.8, -2.3]),               # headings (N,)
    np.zeros((2, 2)),                    # velocities (N, 2)
    np.zeros((2, 2)),                    # current commands [v, w] (N, 2)
    np.array([[9.0, 9.0], [1.0, 1.0]]),  # goals (N, 2)
    np.array([0.3, 0.3]),                # radii (N,)
)
```

S-ORCA uses the current commands of all the robots, DWA uses the ones of the robot itself, and NH-ORCA uses the
velocities: those are the holonomic velocities decided in the previous step, which
`PyNHORCA.current_velocities` keeps. DD-AVOCADO uses the measured velocities of everyone, and Heter-CA the
linear speed of the commands.

Two methods of the interface are optional. `compute_controls(...)`, without the index, decides for the whole team
in one call (DD-AVOCADO: a single simulator of the library). `sense(sim)` reads the LiDAR of the planner
(Heter-CA) and is called once per step, before the decisions.

## IR-Sim Adapter

`IRSimAdapter` connects any of those planners to IR-Sim and finds out its type from the interface:

```python
from src.adapter import IRSimAdapter
from src.gymnasium_env import IRSimGymEnv
from src.orca import PyORCA

env = IRSimGymEnv("environments/benchmark/cenario3/H_env3.yaml")
env.reset(seed=7)
adapter = IRSimAdapter(PyORCA(dt=0.1, v_max=1.5))
adapter.reset(seed=7)              # at the start of every episode
commands = adapter.act(env.sim)    # (N, 2)
```

`IRSimAdapter(planner, obstacle_source=source)` replaces the true obstacles by the ones that each robot identifies,
for example with its LiDAR. `source` has `reset()`, `sense(sim)`, and `observe(index, positions, radii, obstacles)`,
which returns the `Obstacles` of robot `index`. The default, `None`, keeps the true state.

- The commands are `[forward, lateral]` in the body frame of the robot or `[v, w]`, as the planner asked for them:
  who clips them to the limits is the loop of the episode.
- The static obstacles are read once per episode, and the moving ones at every step.
- `radius_factor` (default `1.1`) enlarges the discs the planner sees, and a robot with an onboard converter is
  further enlarged by its tracking error.
- `perception` accepts a `PerceptionNoise` (`bench/perception.py`) with the noisy view of each robot.

The defaults of the classes are the values of the authors. To get a planner exactly as the benchmark runs it, with
the YAML of `conf/methods/`, use `create_controller(name, env, options)` of `bench/controllers.py`.

## Dependencies

- The searches of VO, RVO, ORCA, and DWA and the geometry of HPSTN are compiled by Numba, so the first run is slower.
- S-ORCA and NH-ORCA are built on ORCA, and DD-AVOCADO on AVOCADO and NH-ORCA.
- AVOCADO and DD-AVOCADO need the compiled library (`pip install ./extras/pyavocado`), and the learned methods need
  PyTorch. Both are imported only when one of these methods runs.
