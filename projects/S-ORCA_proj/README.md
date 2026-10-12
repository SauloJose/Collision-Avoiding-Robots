# S-ORCA: ORCA for differential-drive robots

S-ORCA adapts ORCA to differential-drive robots by shifting each robot's
effective collision center forward along its heading and enlarging the
effective radius. ORCA is solved in that transformed space; the selected
Cartesian velocity is converted back into wheel velocities. This project uses
the `PySORCA` implementation in `src/sorca.py` and the `Mode.DIFF` integration
in `src/adapter.py`.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\S-ORCA_proj\entry.py
```

The default is 100 differential-drive robots in
`environments\circular\homo\non_holonomic\objects\none\homo_env_100_wide.yaml`.
The runner does not currently accept command-line options; change the scenario
constants in `entry.py` to choose another YAML world. Use a differential-drive
world. `D_SCALE` controls the effective-center shift as a multiple of robot
radius; `T_H`, `D_MAX`, `MAX_NEIGHBORS`, `V_MAX`, `A_MAX`, and `BASE_BIAS`
control the ORCA layer and should be tuned for the selected scenario.

This is a classical collision-avoidance planner, not an RL policy; no Gymnasium
training is required.
