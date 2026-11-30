# Gymnasium and IR-Sim Documentation

This documentation includes:

1. [Gymnasium and IR-Sim: Concepts and Integration](gymnasium-irsim-concepts.md) — explains the roles of Gymnasium and IR-Sim, how their APIs connect, the generic observation/action contract, installation, validation, planner use, and benchmarking.
2. [HPSTN implementation and usage](../src/nn/hpstn/README.md) — documents its policy, observation adapter, training, and inference.
3. [Benchmark: methods, scenarios, and metrics](../src/bench/README.md) — documents the sources and parameters of each method, how mixed-kinematics teams are driven, the error models, and the metrics.
4. [Parameter values](../conf/README.md) — compares the default values of every method with the ones of the authors, and shows the measured effect of each choice.
5. [Environment catalog](../environments/README.md) — documents the contents and naming of every scenario.

Use the concepts guide for the shared simulator interface, the HPSTN guide for
method-specific details, and the benchmark guide to run and interpret comparisons.

`ORCA.pdf` and `RL_Projects.pdf` are study notes and may not match the current code. In `ORCA.pdf`, the goal of the S-ORCA effective center (Eq. 56) must be `goal + D (cos θ, sin θ)`, and the angular bias of the preferred velocity (section 7.1, Eqs. 42 and 43) is used by ORCA, with 0.10 rad, and by AVOCADO and DD-AVOCADO, with 0.15 rad, but not by S-ORCA and NH-ORCA.
