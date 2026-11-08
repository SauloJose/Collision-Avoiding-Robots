# Benchmark runner

The benchmark runs a registered controller on one or more IR-Sim YAML
scenarios, repeats each scenario with deterministic seeds, and returns JSON
statistics both per scenario and per robot.

The original `env1` and `env6` remain heterogeneous. Scenarios `env2` through
`env5` now also have paired versions: `H_envN` uses omnidirectional green
robots, while `NH_envN` uses differential-drive blue robots. Their layouts,
goals, and obstacles match the corresponding original scenario.

```powershell
python projects\BENCHMARK\entry.py --method orca --scenarios H_env2 H_env5 --episodes 20
python projects\BENCHMARK\entry.py --method nhorca --scenarios NH_env2 NH_env5 --episodes 20
```

Available built-in methods are `orca`, `rvo`, `sorca`, `nhorca`, `vo`, `dwa`,
and `rlrvo`. ORCA/RVO/VO require homogeneous omnidirectional robots; S-ORCA and
NH-ORCA require homogeneous differential-drive robots; DWA requires exactly
one differential-drive robot. RL-RVO supports both kinematics if its checkpoint
is available. The runner reports an explicit compatibility error instead of
silently switching a controller or kinematics.

HPSTN is not registered yet: its specialized observations and normalized-action
conversion are not integrated with this runner's native-command metrics. Its
current limitations and sensing/action details are documented in
[`src/bench/README.md`](../../src/bench/README.md). It can be run directly on a
compatible differential-drive scenario such as `NH_env5`:

```powershell
python src/nn/hpstn/test.py --benchmark NH_env5 --checkpoint O_HPSTN --episodes 1
```

To select a method or metric configuration in Python:

```python
from src.bench import BenchmarkConfig, BenchmarkRunner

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
`register_method(name, factory)` from `src.bench.controllers`.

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
