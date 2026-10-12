# Environment catalog

Store reusable IR-Sim YAML scenarios by their geometry and contents:

```text
<layout>/<heter|homo>/<holonomic|non_holonomic|mixed>/objects/<none|static|dynamic|mixed>/
```

- `layout` describes robot placement and environment geometry: `circular`, `random`, `dense`, `narrow`, `linear`, or `custom`.
- The robot group is `homo` for homogeneous robots or `heter` for heterogeneous robots.
- Kinematics are `holonomic`, `non_holonomic`, or `mixed` when both are present.
- Object categories are `none`, `static`, `dynamic`, or `mixed` when static and dynamic objects coexist.
- Use planner-independent file names, for example `homo_env_10.yaml` or `heter_env_10.yaml`.

`utils/gerador_yaml.py` generates IR-Sim YAMLs with adjustable robot and obstacle counts. Supported robot layouts are circular and random; `dense` combines random robot placement with a regular obstacle grid, and `narrow` generates the four static walls of a narrow crossing. Obstacles can be static, dynamic, or mixed, and static obstacles can be circles or squares. Robot types and radii accept either one value for every robot or a sequence that repeats to create heterogeneous teams. Placement spacing is based on the largest robot radius. Output folders and the `homo`/`heter`, kinematics, and object categories are selected from the generated content.

`paper_figures/fig4/` and `paper_figures/fig10/` contain isolated, hand-positioned reconstructions of the eight scenarios in the supplied paper figures. They do not replace or overwrite the generated catalog above. The coordinates are transcribed approximately from the provided raster figures; the original numeric scenario files were not supplied. Figure 10 includes its depicted obstacle arrangement, but not its colored trajectory traces, which require running the paper's controller.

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

`--world-size` accepts a square side length or separate width and height, for example `--world-size 30 20`. Random layouts use `--seed` for reproducible coordinates. Pass `--output` to select an explicit YAML path or `--name-suffix` to distinguish generated variants. Running the script without arguments retains the original circular batch generation.

`_wide`, `_small`, and `_alternate` suffixes distinguish pre-existing layouts with the same format and robot count but different world dimensions or trajectories.

Project entrypoints define `ENVIRONMENT_FORMAT`, `ROBOT_GROUP`, `ROBOT_KINEMATICS`, `OBJECT_TYPE`, and `ENVIRONMENT_FILE`, then compose the full path from those choices. Change these values to select a different YAML without hard-coding its full path. For generated count-based names, `ENVIRONMENT_FILE` can be set to `f"{ROBOT_GROUP}_env_{NUM_ROBOTS}.yaml"`.
