# ORCA: Optimal Reciprocal Collision Avoidance

ORCA constructs reciprocal collision-avoidance half-planes for nearby agents
and obstacles, then solves a low-dimensional linear program to choose the
feasible velocity closest to each robot's goal-directed preferred velocity.
For robot pairs, the implementation assigns half of the avoidance correction
to each agent; static obstacles receive the full correction. It also supports
static polygon edges, neighbor filtering, and acceleration/speed constraints.

The core implementation is `PyORCA` in `src/orca.py`; `src/adapter.py`
translates IR-Sim robot and obstacle state into the planner's NumPy interface.
`projects\ORCA_proj\entry.py` runs the multi-robot simulation.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\ORCA_proj\entry.py
```

The default world is
`environments\circular\homo\holonomic\objects\none\homo_env_50.yaml`. The
scenario and planner settings are constants in `entry.py`; there is currently
no `--world` CLI option. To run a different scenario, change `ENV_NAME` (or
the corresponding path constants) and check that the world uses holonomic
robots. The principal tuning parameters are `T_H`, `D_MAX`, `MAX_NEIGHBORS`,
`V_MAX`, `A_MAX`, `BASE_BIAS`, and `SAFETY_MARGIN`.

`test.py` is a separate IR-Sim object-inspection utility; it is not the ORCA
controller test suite:

```powershell
python projects\ORCA_proj\test.py
```

ORCA runs directly in IR-Sim and has no Gymnasium training entrypoint.
