from pathlib import Path

import irsim
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
NUM_ROBOTS = 2
ENVIRONMENT_FORMAT = "linear"
ROBOT_GROUP = "homo"
ROBOT_KINEMATICS = "holonomic"
OBJECT_TYPE = "static"
ENVIRONMENT_VARIANT = "_square"
ENVIRONMENT_FILE = f"{ROBOT_GROUP}_env_{NUM_ROBOTS}{ENVIRONMENT_VARIANT}.yaml"
ENVIRONMENT_PATH = (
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
env = irsim.make(str(ENVIRONMENT_PATH))

print("=" * 60)
print("DIR(env) entries containing 'obs'/'obj'/'land':")
print([a for a in dir(env) if any(k in a.lower() for k in ("obs", "obj", "land", "wall"))])
print()

print("=" * 60)
print("env.obstacle_list :", getattr(env, "obstacle_list", "NOT FOUND"))
print("len               :", len(getattr(env, "obstacle_list", [])))
print()

for name in ("obs_list", "obstacles", "object_list", "obstacle_list"):
    val = getattr(env, name, None)
    if val is not None:
        print(f"env.{name} -> len = {len(val)}")
        for i, o in enumerate(val):
            print(f"  [{i}] type       = {type(o).__name__}")
            print(f"      state      = {getattr(o, 'state', None)}")
            print(f"      radius     = {getattr(o, 'radius', None)}")
            print(f"      vertices   = {getattr(o, 'vertices', None)}")
            print(f"      center     = {getattr(o, 'center', None)}")
            print(f"      shape      = {getattr(o, 'shape', None)}")
            print(f"      kinematics = {getattr(o, 'kinematics', None)}")
        print()

print("=" * 60)
print("env.robot_list len:", len(getattr(env, "robot_list", [])))
env.end()