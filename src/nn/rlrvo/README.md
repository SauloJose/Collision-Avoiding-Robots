# RL-RVO

This module runs the pretrained RL-RVO policy from
[hanruihua/rl_rvo_nav](https://github.com/hanruihua/rl_rvo_nav) through the
repository's `IRSimGymEnv` adapter and IR-Sim.

The reusable implementation, policy architecture, tests, and checkpoints are
kept in this directory. The project-specific entrypoint only forwards to this
implementation. Other projects can import `RLRVOPolicy` and `RLRVOConfig`
from `src.nn.rlrvo`, or use the lower-level observation helpers.
The reusable class and inference logic live under `src/nn/rlrvo/`;
`projects/RL_RVO_proj/entry.py` selects the YAML/checkpoint and runs the
policy: it is a test project of [HeDCA-Bench](../../../README.md), to check the
code and watch the policy on a scenario, and the results of the benchmark come
from [`projects/BENCHMARK`](../../../projects/BENCHMARK/README.md)
(`--method rlrvo`). RL-RVO currently provides pretrained inference, not a training
entrypoint. See the [project architecture guide](../../../projects/README.md#add-a-reusable-planner-or-policy)
when adding another reusable method.

Run from the repository root:

```powershell
python projects\RL_RVO_proj\entry.py --no-render --max-steps 1000
```

The default test world is
`environments\benchmark\cenario2\NO_NH_env2.yaml`;
the checkpoint is `src\nn\rlrvo\checkpoints\pre_train.pt`, which has the same weights as
`pre_train_1000.pt`, the one of the authors' test script. Select alternatives
with `--config` and `--checkpoint`. The window opens by default; use `--no-render`
to run headless.

## Checkpoint observation and action contract

The pretrained architecture uses a 6-value self state followed by up to five
8-value RVO neighbor records within a 4 m center-distance region. The self
state order is `[vx, vy, vxd, vyd, theta, radius]`. Each neighbor record is
`[vp_x, vp_y, left_x, left_y, right_x, right_y, distance, risk]`, where `distance` is
measured from the center of the robot to the surface of the neighbor and `risk` is computed
for the current velocity of the robot, as the paper defines it (the original code uses the
velocity requested in the previous step). The most dangerous record is the last one of the
sequence.
The RNN accepts variable-length neighbor sequences; the runner does not pad
short sequences. If there are no neighbors, it supplies the single all-zero
record used by the original implementation. Inputs are rounded to two decimal
places, and inference uses the original near-deterministic standard-deviation
factor (`1e-5`).

The policy supports only robots that accept differential-drive commands. It
computes a holonomic velocity in the world frame and converts it into `[v, omega]`
with the original omni-to-diff conversion (`omni_to_diff`, heading-correction time
`--tau`, 0.2 s by default). Speed is capped at 1.5 m/s by default (configurable with
`--v-max`). Commands are then clipped to the robot's IR-Sim action limits.

Worlds with omnidirectional robots are refused. The exception is the mixed-kinematics
scenarios of the benchmark, in which those robots receive an
[onboard converter](../../bench/README.md#mixed-kinematics-scenario-1) and accept
`[v, omega]`.

The RVO features and the neighbor selection are ports of `rl_rvo_nav`'s
`rvo_inter.config_vo_inf`: the other robots are reciprocal records, circular obstacles are
plain velocity obstacles, and the edges of polygons use the authors' line obstacles, clipped
to the 4 m region (the original observation has circles and lines, but no polygons). With communication noise, the policy receives the perceived state of the
other robots and of the moving obstacles, and its own position with the localization error.

The robot's own radius is inflated by 0.2 m (`--radius-margin`), as in the authors' test
world; the neighbors keep their physical radius. The angular velocity is limited here on both
sides (the original limits only `w > w_max`).

Run the tests from the repository root:

```powershell
python -m unittest src.nn.rlrvo.test_rl_rvo_obs src.nn.rlrvo.test_rl_rvo_runner
```
