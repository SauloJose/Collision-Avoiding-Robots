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
policy. RL-RVO currently provides pretrained inference, not a training
entrypoint. See the [project architecture guide](../../../projects/README.md#add-a-reusable-planner-or-policy)
when adding another reusable method.

Run from the repository root:

```powershell
python projects\RL_RVO_proj\entry.py --no-render --max-steps 1000
```

The default test world is
`environments\teste\homo\circular\holonomic\objects\none\homo_env_10.yaml`;
the checkpoint is `src\nn\rlrvo\checkpoints\pre_train.pt`. Select alternatives
with `--config` and `--checkpoint`. Use `--render` to open the IR-Sim window.

## Checkpoint observation and action contract

The pretrained architecture uses a 6-value self state followed by up to five
8-value RVO neighbor records within a 4 m center-distance region. The self
state order is `[vx, vy, vxd, vyd, theta, radius]`. Each neighbor record is
`[vp_x, vp_y, left_x, left_y, right_x, right_y, distance, risk]`. Neighbor
records are ordered by descending collision risk, then ascending distance.
The RNN accepts variable-length neighbor sequences; the runner does not pad
short sequences. If there are no neighbors, it supplies the single all-zero
record used by the original implementation. Inputs are rounded to two decimal
places, and inference uses the original near-deterministic standard-deviation
factor (`1e-5`).

The policy supports both omni and differential-drive robots. It computes
holonomic velocities in the world frame and converts them to IR-Sim's
forward/lateral body-frame command; differential-drive robots use the
omni-to-diff kinematic conversion. Speed is capped at 1 m/s by default
(configurable with `--v-max`): by vector magnitude for omni robots and by
forward linear speed for differential-drive robots. Commands are then clipped
to the selected robot's IR-Sim action limits.

The original policy's RVO features and neighbor selection are based on
`rl_rvo_nav`'s `rvo_inter.config_vo_inf` implementation. The generic
`IRSimGymEnv` observation represents obstacles by center, velocity, and radius;
for comparable scenarios, prefer circular obstacles as in the original
checkpoint's training setup.
