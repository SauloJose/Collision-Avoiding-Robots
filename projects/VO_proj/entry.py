import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# GLOBAL CONTROL AND SIMULATION PARAMETERS
ENVIRONMENT_FORMAT = "linear"
ROBOT_GROUP = "homo"
ROBOT_KINEMATICS = "holonomic"
OBJECT_TYPE = "mixed"
ENVIRONMENT_FILE = f"{ROBOT_GROUP}_env_1.yaml"
ENV_NAME = str(
    ROOT_DIR
    / "environments"
    / "teste"
    / ROBOT_GROUP
    / ENVIRONMENT_FORMAT
    / ROBOT_KINEMATICS
    / "objects"
    / OBJECT_TYPE
    / ENVIRONMENT_FILE
)

# VO PLANNER AND KINEMATIC PARAMETERS
DT = 0.1                 # Time step (s)
A_MAX = 1.5              # Maximum acceleration (m/s^2)
V_MAX = 1.5              # Maximum speed (m/s)
N_SAMPLES = 50           # Number of velocity-space samples
T_H = 2.0                # Collision-avoidance time horizon (s)
D_MAX = 3.0              # Maximum obstacle consideration distance (m)

# SIMULATION LOOP PARAMETERS
MAX_STEPS = 1500         # Maximum number of simulation steps
RENDER_TIME = 0.05       # Render interval per frame (s)
ARRIVAL_THRESHOLD = 0.2  # Goal-arrival distance tolerance (m)


# Path setup
import irsim
from src.vo import PyVO

# Create the environment
env = irsim.make(ENV_NAME)
env.set_title("VO Simulation - The robot uses VO to avoid all obstacles")

# Instantiate the VO planner
vo_planner = PyVO(
    dt=DT,
    a_max=A_MAX,
    v_max=V_MAX,
    n_samples=N_SAMPLES
)

# Initialize the velocity dictionary dynamically
num_robots = len(env.robot_list)
current_velocities = {idx: np.zeros(2) for idx in range(num_robots)}

for i in range(MAX_STEPS):
    robot_list = env.robot_list
    new_velocities = {}
    
    # 1. Calculate new velocities for each robot
    for idx, robot in enumerate(robot_list):
        pos_a = robot.state[0:2].flatten()
        goal_a = robot.goal[0:2].flatten()
        radius_a = robot.radius
        v_a = current_velocities[idx]
        
        # 1a. Collect the other robots in the simulation
        obstacles = [
            {
                'pos': other.state[0:2].flatten(),
                'v': current_velocities[other_idx],
                'radius': other.radius
            }
            for other_idx, other in enumerate(robot_list) if other_idx != idx
        ]
        
        # 1b. Collect environment obstacles (static and dynamic objects from YAML)
        for obs in getattr(env, 'obstacle_list', []):
            obs_pos = obs.state[0:2].flatten()
            obs_radius = getattr(obs, 'radius', 0.3)
            
            # Extract obstacle velocity (zero for static obstacles)
            if hasattr(obs, 'velocity') and obs.velocity is not None:
                obs_v = np.asarray(obs.velocity)[0:2].flatten()
            elif hasattr(obs, 'vel') and obs.vel is not None:
                obs_v = np.asarray(obs.vel)[0:2].flatten()
            elif hasattr(obs, 'state') and obs.state.size >= 4:
                obs_v = obs.state[2:4].flatten()
            else:
                obs_v = np.zeros(2)

            obstacles.append({
                'pos': obs_pos,
                'v': obs_v,
                'radius': obs_radius
            })
        
        # VO computes an ideal collision-free velocity with respect to all objects
        v_new = vo_planner.select_velocity(
            pos_a=pos_a,
            v_a=v_a,
            radius_a=radius_a,
            obstacles=obstacles,
            pos_goal=goal_a,
            t_h=T_H,
            d_max=D_MAX
        )
        
        # Handle invalid numerical results
        if np.any(np.isnan(v_new)) or np.any(np.isinf(v_new)):
            v_new = np.zeros(2)
            
        new_velocities[idx] = v_new
    
    # 2. Apply the calculated velocities to the robots
    actions = []
    for idx in range(num_robots):
        current_velocities[idx] = new_velocities[idx]
        actions.append(new_velocities[idx].reshape(2, 1))
    
    env.step(action=actions)
    env.render(RENDER_TIME)
    
    # 3. Check actual arrival and collision status
    arrived = [
        np.linalg.norm(r.state[0:2].flatten() - r.goal[0:2].flatten()) < ARRIVAL_THRESHOLD
        for r in env.robot_list
    ]
    
    if all(arrived):
        print(f"All robots reached their goals in {i} steps!")
        break
        
    if env.done():
        print(f"Collision detected at step {i}!")
        break

env.end()
print("\nSimulation finished!")