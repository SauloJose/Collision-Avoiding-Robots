# NH-ORCA: ORCA for non-holonomic robots

NH-ORCA adapts reciprocal collision avoidance to differential-drive robots.
It computes a holonomic collision-free velocity using ORCA with the robot's
radius enlarged by a tracking-error bound `E`, then projects that velocity
onto a feasible polygon of commands trackable by the non-holonomic robot.
The projection maps the result to linear and angular velocity commands while
bounding the trajectory-tracking error.

The implementation is `PyNHORCA` in `src/nhorca.py`. `entry.py` passes the
planner to the shared `IRSimAdapter` in `src/adapter.py` with `Mode.NH`.
NH-ORCA is distinct from S-ORCA: this entrypoint keeps goals in the real
world frame and does not shift the effective center.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\NH-ORCA_proj\entry.py
```

The default is 50 differential-drive robots in
`environments\circular\homo\non_holonomic\objects\none\homo_env_50.yaml`.
Scenario selection and parameters are constants at the top of `entry.py`;
there is currently no world-path CLI option. Update `ENV_NAME` (or its path
components) to load another compatible YAML world. Key parameters include
`E_TRACK`, `T_MANEUVER`, `N_RAYS`, `P_AHV_MODE`, `W_MAX`, `WHEEL_BASE`, `T_H`,
and `MAX_NEIGHBORS`.

NH-ORCA runs as a direct IR-Sim planner. It does not need Gymnasium or RL
training.
