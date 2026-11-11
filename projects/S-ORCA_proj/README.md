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
`environments\teste\homo\circular\non_holonomic\objects\none\homo_env_100_wide.yaml`.
The runner does not currently accept command-line options; change the scenario
constants in `entry.py` to choose another YAML world. Use a differential-drive
world. `D_SCALE` controls the effective-center shift as a multiple of robot
radius; `T_H`, `D_MAX`, `MAX_NEIGHBORS`, `V_MAX`, `A_MAX`, and `BASE_BIAS`
control the ORCA layer and should be tuned for the selected scenario.

This is a classical collision-avoidance planner, not an RL policy; it uses the
shared `IRSimGymEnv` episode lifecycle and requires no training.

## Original research and software

- [Original S-ORCA paper and authors' project page](https://gamma.cs.unc.edu/ORCA-DD/):
  Snape et al., “Smooth and Collision-Free Navigation for Multiple Robots
  Under Differential-Drive Constraints,” IROS 2010.
- The authors' [RVO2 repository](https://github.com/snape/RVO2) provides the
  open-source ORCA software underlying the method. This project implements
  the differential-drive extension independently in Python; it does not
  require or wrap the RVO2 library.
- [NH-ORCA-python](https://github.com/dongfangliu/NH-ORCA-python) is a related
  third-party implementation for two-wheeled robots that cites the 2010
  differential-drive paper; it is not an official repository from the paper's
  authors.
