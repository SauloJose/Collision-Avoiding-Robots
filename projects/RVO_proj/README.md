# RVO: Reciprocal Velocity Obstacles

This project uses Reciprocal Velocity Obstacles (RVO), where moving agents
share responsibility for avoiding one another. The implementation distinguishes
reciprocal agents from non-reciprocal/static obstacles, samples feasible
velocities, scores collision risk and goal progress, and provides a
priority-based batch planner for multi-robot teams.

The planner is `PyRVO` in `src/rvo.py`. `entry.py` connects it to IR-Sim through
`IRSimAdapter` in `src/adapter.py` using `Mode.RVO`.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\RVO_proj\entry.py
```

The current scenario is
`environments\teste\homo\circular\holonomic\objects\none\homo_env_50.yaml` (50
holonomic robots and no separate obstacles). The runner selects the world and
parameters via constants near the top of `entry.py`, not CLI arguments. Change
`ENVIRONMENT_PATH` or its component constants to choose another YAML file;
ensure it uses holonomic robots. Tune `MAX_STEPS`, `DT`, `V_MAX`, `A_MAX`,
`T_H`, `D_MAX`, and `N_SAMPLES` in that same file.

RVO is a classical planner and does not require policy training; its
entrypoint uses the shared `IRSimGymEnv` episode lifecycle.
