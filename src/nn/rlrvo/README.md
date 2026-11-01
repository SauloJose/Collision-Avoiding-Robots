# RL-RVO

This module runs the pretrained RL-RVO policy from
[hanruihua/rl_rvo_nav](https://github.com/hanruihua/rl_rvo_nav) through the
repository's `IRSimGymEnv` adapter and IR-Sim.

The reusable implementation, policy architecture, tests, and checkpoints are
kept in this directory. The project-specific entrypoint only forwards to this
implementation, so other projects can import
`src.nn.rlrvo.rl_rvo_runner.run_trained_policy` or its observation helpers.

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
state order is `[vx, vy, theta, vxd, vyd, radius]`. Each neighbor record is
`[vp_x, vp_y, left_x, left_y, right_x, right_y, distance, risk]`. Neighbor
records are ordered by descending collision risk, then ascending distance.
The RNN accepts variable-length neighbor sequences; the runner does not pad
short sequences. If there are no neighbors, it supplies the single all-zero
record used by the original implementation. Inputs are rounded to two decimal
places, and inference uses the original near-deterministic standard-deviation
factor (`1e-5`).

The policy returns a 2D velocity increment. The runner adds it to the current
world-frame velocity and clips the resulting IR-Sim command to the selected
robot's velocity limits. Holonomic velocity in IR-Sim is already in the world
frame; differential-drive velocity is converted from forward speed and
heading before it is provided to the policy.

The original policy's RVO features and neighbor selection are based on
`rl_rvo_nav`'s `rvo_inter.config_vo_inf` implementation. The generic
`IRSimGymEnv` observation represents obstacles by center, velocity, and radius;
for comparable scenarios, prefer circular obstacles as in the original
checkpoint's training setup.
