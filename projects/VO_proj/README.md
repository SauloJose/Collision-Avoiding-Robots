# VO: Velocity Obstacles

This project implements the classical Velocity Obstacles (VO) approach. For
each robot, it builds collision cones from the relative positions and
velocities of nearby robots and obstacles, samples reachable candidate
holonomic velocities, and selects a safe candidate close to the preferred
goal-directed velocity. Unlike reciprocal methods, VO assigns avoidance
responsibility to the controlled robot rather than assuming both agents share
it.

The planner is `PyVO` in `src/vo.py`. `entry.py` reads robot and obstacle data
from IR-Sim, calls the planner for each robot, and sends holonomic velocity
commands through the shared `IRSimGymEnv` step loop.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\VO_proj\entry.py
```

The current default world is
`environments\teste\homo\linear\holonomic\objects\mixed\homo_env_1.yaml`. This runner
uses constants near the top of `entry.py`, not command-line scenario options.
To select another world, change `ENV_NAME` (or the environment path components)
and make sure the robot kinematics are holonomic. Parameters such as `DT`,
`A_MAX`, `V_MAX`, `N_SAMPLES`, `T_H`, `D_MAX`, `MAX_STEPS`, and
`ARRIVAL_THRESHOLD` are also configured in that file.

VO is a non-learning planner: there is no `entryGym.py` or training stage for
this project.
