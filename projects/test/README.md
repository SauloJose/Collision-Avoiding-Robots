# Test utilities

`orca_behavior_world.py` is an exploratory IR-Sim inspection script. It loads
the fixed world
`environments\teste\homo\linear\holonomic\objects\static\homo_env_2_square.yaml`,
prints information about obstacle and robot objects exposed by IR-Sim, and
closes the simulator. It does not execute ORCA, move robots with a controller,
or run a formal test suite.

Run it from the repository root:

```powershell
pip install -r requirements.txt
python projects\test\orca_behavior_world.py
```

To inspect another world, edit `ENVIRONMENT_PATH` in the script. This folder
does not have an `entry.py` or a Gymnasium training entrypoint.
