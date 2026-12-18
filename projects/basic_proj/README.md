# Basic project: preview IR-Sim environments

> **Test project of [HeDCA-Bench](../../README.md).** It opens the worlds in IR-Sim without any controller, to inspect them. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

This project previews the layouts in `environments/benchmark/worlds/`. It does
not implement a navigation controller: IR-Sim advances the world's configured
behaviors (if any) so the scenario can be inspected visually.

Run commands from the repository root:

```powershell
python projects\basic_proj\entry.py --list
python projects\basic_proj\entry.py
python projects\basic_proj\entry.py --scenario world-co --steps 500
```

The available `--scenario` values are `world`, `world-r`, `world-c`,
`world-ro`, `world-co`, and `world-do`; the default is `world-ro`. The `--steps` option
sets the maximum number of rendered simulation steps. Close the IR-Sim window
to end the preview.

To inspect a different YAML layout, add it to the `SCENARIOS` dictionary in
`entry.py`, pointing to a YAML path relative to `environments/benchmark/`. This entrypoint
only chooses among registered paper-figure scenarios; it does not currently
accept an arbitrary YAML path as a command-line argument.
