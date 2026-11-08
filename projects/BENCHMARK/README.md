# Benchmark runner

The benchmark runs a registered controller on one or more IR-Sim YAML
scenarios, repeats each scenario with deterministic seeds, and returns JSON
statistics both per scenario and per robot.

```powershell
python -m projects.BENCHMARK.benchmark --method rlrvo --scenarios env2 env5 --episodes 20 --max-steps 1000
```

Available built-in methods are `orca`, `rvo`, `sorca`, `nhorca`, `vo`, `dwa`,
and `rlrvo`. ORCA/RVO/VO require homogeneous omnidirectional robots; S-ORCA and
NH-ORCA require homogeneous differential-drive robots; DWA requires exactly
one differential-drive robot. RL-RVO supports both kinematics if its checkpoint
is available. The runner reports an explicit compatibility error instead of
silently switching a controller or kinematics.

HPSTN is not registered yet: its specialized observations and normalized-action
conversion are not integrated with this runner's native-command metrics.

To select a method or metric configuration in Python:

```python
from projects.BENCHMARK import BenchmarkConfig, BenchmarkRunner

config = BenchmarkConfig(
    method="rlrvo",
    scenarios=("env6",),
    episodes=20,
    max_steps=1000,
    checkpoint=None,  # use the RL-RVO default checkpoint
    acceleration_limits=(1.0, 2.0),  # optional linear/angular or x/y acceleration
)
summary = BenchmarkRunner(config).run()
print(summary.scenarios["env6"])
```

Custom methods can implement `act(sim, observation) -> commands`, returning one
two-component command per robot, and `reset()`. Register a factory with
`register_method(name, factory)` from `projects.BENCHMARK.controllers`.

The result includes:

- success rate, collision events by partner category, and kinematic violation rate;
- freeze time and fraction of episodes with a freeze longer than the configured threshold;
- minimum shape-to-shape clearance, mean arrival time, and time to the last robot;
- mean path distance per robot and decision-time median/p95;
- per-robot means as well as each episode's raw statistics.

Kinematic violations are counted on controller commands before clipping to the
simulator's velocity limits. Acceleration is checked only when limits are
configured through `acceleration_limits` (CLI: `--acceleration-limits 1.0 2.0`)
or exposed by the robot. Robots that do not reach their goal use the configured
time horizon as a censored arrival time for the reported mean arrival/completion
times. Collision counts are contact transitions, with robot-robot events
counted once for each involved robot.
