# DWA: Dynamic Window Approach

This project runs a Dynamic Window Approach (DWA) controller for a
differential-drive robot using IR-Sim. At each simulation step, the controller
samples linear/angular velocity commands that are reachable under the
acceleration limits, predicts the resulting trajectories over a finite horizon,
rejects trajectories that collide with static or moving obstacles, and scores
the remaining trajectories for goal heading, forward speed, and obstacle
clearance. The first command of the best trajectory is sent to IR-Sim.

The controller is implemented in `src/dwa.py`; `entry.py` connects it to
`IRSimGymEnv` and draws its selected predicted trajectory as a red dashed line.

## Run

From the repository root:

```powershell
pip install -r requirements.txt
pip install -r projects\DWA\requirements.txt
python projects\DWA\entry.py
```

The current scenario is
`environments\teste\homo\linear\non_holonomic\objects\mixed\homo_env_1.yaml`.
The entrypoint currently selects the world and settings using constants near
the top of `entry.py`, not command-line options. To use another world, update
`ENVIRONMENT_PATH` (or the components used to build it) and confirm that the
world contains a differential-drive robot. You can adjust `MAX_STEPS`,
`RENDER_TIME`, `ARRIVAL_THRESHOLD`, and `SHOW_PREDICTED_TRAJECTORY` there as
well.

## Controller limitations

The `DWA.step` interface currently controls robot 0 only and rejects a robot
whose kinematics are not differential-drive. It returns a stop command if no
collision-free sampled trajectory is found. This is a classical online controller. It uses the shared Gymnasium simulator
interface and does not require policy training.

## Original paper and reference implementation

- [Original DWA paper](https://doi.org/10.1109/100.580977): Fox, Burgard, and
  Thrun, “The Dynamic Window Approach to Collision Avoidance,” IEEE Robotics
  & Automation Magazine, 1997.
- [PythonRobotics DWA example](https://github.com/AtsushiSakai/PythonRobotics/tree/master/PathPlanning/DynamicWindowApproach)
  is a separate educational/reference implementation, not the original
  authors' repository. The controller in this project is implemented
  independently in `src/dwa.py`.
