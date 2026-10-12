# Environment catalog

Store reusable IR-Sim YAML scenarios by their geometry and contents:

```text
<format>/<heter|homo>/<holonomic|non_holonomic>/objects/<none|static|dynamic|mixed>/
```

- `format` describes the layout, such as `circular`, `square`, `narrow`, `cross`, `linear`, or `custom`.
- The robot group is `homo` for homogeneous robots or `heter` for heterogeneous robots.
- Kinematics are either `holonomic` or `non_holonomic`.
- Object categories are `none`, `static`, `dynamic`, or `mixed` when static and dynamic objects coexist.
- Use planner-independent file names, for example `homo_env_10.yaml` or `heter_env_10.yaml`.

The circular generator creates `homo` environments and chooses the holonomic category for `omni` robots and the non-holonomic category for other kinematics. Pass `output_path` to `generate_env_yaml` to choose another destination explicitly.

`_wide`, `_small`, and `_alternate` suffixes distinguish pre-existing layouts with the same format and robot count but different world dimensions or trajectories.

Project entrypoints define `ENVIRONMENT_FORMAT`, `ROBOT_GROUP`, `ROBOT_KINEMATICS`, `OBJECT_TYPE`, and `ENVIRONMENT_FILE`, then compose the full path from those choices. Change these values to select a different YAML without hard-coding its full path. For generated count-based names, `ENVIRONMENT_FILE` can be set to `f"{ROBOT_GROUP}_env_{NUM_ROBOTS}.yaml"`.
