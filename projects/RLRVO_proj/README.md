# RL-RVO: implementation status

RL-RVO is intended to combine reinforcement learning with Reciprocal Velocity
Obstacles, but this project currently contains no RL-RVO network, policy,
inference implementation, or trainer. The entrypoints intentionally report
that these operations are unavailable; they do not start a simulated or
placeholder training run.

```powershell
python projects\RLRVO_proj\entry.py
python projects\RLRVO_proj\entryGym.py
```

Both commands exit with an explicit message describing the missing
implementation. Do not interpret this as a usable RL baseline yet.

The reusable IR-Sim/Gymnasium adapter is available in
`src\gymnasium_env.py` (`IRSimGymEnv`). Once an RL-RVO policy and its
observation/action contract are implemented, this wrapper can provide the
Gymnasium environment interface; the policy may require a project-specific
observation adapter, as HPSTN does.
