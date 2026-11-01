# Environment catalog

IR-Sim YAML environments are split into benchmark scenarios and test
scenarios:

```text
environments/
├── benchmark/
│   ├── bench/
│   └── worlds/
└── teste/
    ├── homo/<layout>/<kinematics>/objects/<type>/
    └── heter/<layout>/<kinematics>/objects/<type>/
```

`benchmark/worlds/` contains the shared worlds used by HPSTN and the preview
in `projects/basic_proj/entry.py`. `benchmark/bench/` is reserved for
benchmark assets. Test scenarios are grouped first by robot homogeneity:
`homo_env_*.yaml` files belong under `teste/homo/`, and heterogeneous
`heter_env_*.yaml` files belong under `teste/heter/`. Within each group, keep
the layout, kinematics, and object categories:

- Layouts include `circular`, `random`, `dense`, `narrow`, `linear`, and
  `custom`.
- Kinematics are `holonomic`, `non_holonomic`, or `mixed`.
- Object categories are `none`, `static`, `dynamic`, or `mixed`.

For example:

```text
teste/homo/circular/holonomic/objects/none/homo_env_10.yaml
teste/heter/random/mixed/objects/static/heter_env_10.yaml
```

`utils/gerador_yaml.py` writes new test scenarios into this hierarchy. It
supports circular, random, dense, and narrow layouts; static, dynamic, and
mixed obstacles; circles and squares; and homogeneous or mixed robot teams.
Robot types and radii can each be specified as one value or as a repeated
sequence. Placement spacing is based on the largest robot radius.

Examples (run from the repository root):

```powershell
python utils\gerador_yaml.py --layout circular --num-robots 10 --num-obstacles 10 --obstacle-mode static --obstacle-shape square
python utils\gerador_yaml.py --layout random --num-robots 20 --seed 7
python utils\gerador_yaml.py --layout dense --num-robots 10 --num-obstacles 20 --obstacle-mode static
python utils\gerador_yaml.py --layout random --num-robots 10 --num-obstacles 12 --obstacle-mode dynamic
python utils\gerador_yaml.py --layout narrow --num-robots 10
python utils\gerador_yaml.py --layout random --num-robots 10 --robot-types omni diff --num-obstacles 8 --obstacle-mode static
python utils\gerador_yaml.py --layout random --num-robots 10 --robot-types omni diff --robot-radii 0.18 0.3 0.45 --num-obstacles 8 --obstacle-mode static
```

`--world-size` accepts a square side length or separate width and height, for
example `--world-size 30 20`. Random layouts use `--seed` for reproducible
coordinates. Pass `--output` to select an explicit YAML path or
`--name-suffix` to distinguish generated variants. Running the script without
arguments retains the original circular batch generation.

`_wide`, `_small`, and `_alternate` suffixes distinguish existing layouts with
the same format and robot count but different world dimensions or trajectories.
Project entrypoints select a test YAML using `ROBOT_GROUP`, `ENVIRONMENT_FORMAT`,
`ROBOT_KINEMATICS`, `OBJECT_TYPE`, and `ENVIRONMENT_FILE`; update these values
to choose another file without hard-coding its full path.
