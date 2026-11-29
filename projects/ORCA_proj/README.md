# ORCA: Optimal Reciprocal Collision Avoidance

ORCA builds, for each neighbor, the half-plane of velocities that takes half of the effort
of avoiding it, and picks the velocity of the intersection closest to the preferred one
with a 2-D linear program. Static obstacles are hard constraints, for which the robot takes
the whole effort; if the program is infeasible, a 3-D program gives the velocity that
violates the constraints of the other robots the least.

`PyORCA` in `src/orca.py` is a Numba port of the authors' RVO2 library, checked against the
original C++ in `src/test_methods.py`. The parameters are the ones of the official examples;
see [`src/bench/README.md`](../../src/bench/README.md#orca-orca).

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\ORCA_proj\entry.py
```

The default scenario is `environments\benchmark\cenario4\env4.yaml`. Choose another one,
always with holonomic robots, with `--world`, `--benchmark`, `--path`, or the
`--teste`/`--congested` options:

```powershell
python projects\ORCA_proj\entry.py --benchmark H_env3
python projects\ORCA_proj\entry.py --path environments\benchmark\cenario0\H_R14_env0.yaml
python projects\ORCA_proj\entry.py --congested --num-robots 20 --no-render
```

The planner runs with the same values as in the benchmark; `--t-h`, `--t-h-obst`,
`--d-max`, `--max-neighbors`, `--v-max`, and `--radius-factor` change them, and `--help`
lists all the options.

`test.py` is a separate IR-Sim object-inspection utility; it is not the ORCA
controller test suite:

```powershell
python projects\ORCA_proj\test.py
```

The entrypoint runs the planner through the shared `IRSimGymEnv` episode lifecycle. ORCA
does not require policy training.

## Original project and references

- [RVO2 official repository](https://github.com/snape/RVO2) — the authors' library, of which
  `src/orca.py` is a port (Copyright 2008 University of North Carolina at Chapel Hill, Apache
  License 2.0).
- [van den Berg et al., “Reciprocal n-Body Collision Avoidance,” 2011](https://gamma.cs.unc.edu/ORCA/publications/ORCA.pdf).
- [ORCA project and publications](https://gamma.cs.unc.edu/ORCA/) — the
  authors' project page.
