# NH-ORCA: ORCA for non-holonomic robots

NH-ORCA adapts reciprocal collision avoidance to differential-drive robots.
It computes a holonomic collision-free velocity using ORCA with the robot's
radius enlarged by a tracking-error bound `E`, then projects that velocity
onto a feasible polygon of commands trackable by the non-holonomic robot.
The projection maps the result to linear and angular velocity commands while
bounding the trajectory-tracking error.

The implementation is `PyNHORCA` in `src/nhorca.py`. `entry.py` passes the
planner to `IRSimAdapter` in `src/adapter.py` with `Mode.NH`, then advances the
world through the shared `IRSimGymEnv` runner.
NH-ORCA is distinct from S-ORCA: this entrypoint keeps goals in the real
world frame and does not shift the effective center.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\NH-ORCA_proj\entry.py
```

The default is 50 differential-drive robots in
`environments\teste\homo\circular\non_holonomic\objects\none\homo_env_50.yaml`.
Scenario selection and parameters are constants at the top of `entry.py`;
there is currently no world-path CLI option. Update `ENV_NAME` (or its path
components) to load another compatible YAML world. Key parameters include
`E_TRACK`, `T_MANEUVER`, `N_RAYS`, `P_AHV_MODE`, `W_MAX`, `WHEEL_BASE`, `T_H`,
and `MAX_NEIGHBORS`.

NH-ORCA is a classical planner and does not require policy training.

## Original research and related software

- [Original NH-ORCA paper](https://doi.org/10.1007/978-3-642-32723-0_15):
  Alonso-Mora et al., “Optimal Reciprocal Collision Avoidance for Multiple
  Non-Holonomic Robots,” 2013.
- [ORCA authors' project page and software](https://gamma.cs.unc.edu/ORCA/)
  links to the original [RVO2 repository](https://github.com/snape/RVO2), the
  holonomic ORCA implementation on which NH-ORCA is based. This project
  implements the non-holonomic extension independently in Python.
- [NH-ORCA-python](https://github.com/dongfangliu/NH-ORCA-python) is a related
  third-party implementation for two-wheeled robots, not an official
  Alonso-Mora et al. repository; its README cites the 2010 differential-drive
  paper.
