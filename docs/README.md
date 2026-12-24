# HeDCA-Bench Documentation

The documentation of [HeDCA-Bench](../README.md) includes:

1. [HeDCA-Bench: methods, scenarios, and metrics](../src/bench/README.md) — documents the sources and parameters of each method, how mixed-kinematics teams are driven, the error models, and the metrics.
2. [HeDCA-Bench runner](../projects/BENCHMARK/README.md) — documents the commands, the options, the configuration files, and the output files of a run.
3. [Parameter values](../conf/README.md) — compares the default values of every method with the ones of the authors, and explains the choices and the known limitations.
   [Configured parameters of the methods](method-parameters.md) is its summary in tables: every value, whether it is the authors' or adjusted for the benchmark, and where it is set.
4. [Environment catalog](../environments/README.md) — documents the contents and naming of every scenario.
5. [Test projects](../projects/README.md) — explains that the folders of `projects/` are for testing the code, one method at a time, and how to add one.
6. [Gymnasium and IR-Sim: Concepts and Integration](gymnasium-irsim-concepts.md) — explains the roles of Gymnasium and IR-Sim, how their APIs connect, the generic observation/action contract, installation, validation, planner use, and benchmarking.
7. [HPSTN implementation and usage](../src/nn/hpstn/README.md) — documents its policy, observation adapter, training, and inference.
8. [Testing HeDCA-Bench](testing.md) — explains how to run the unit tests and the check of the methods, what a failure means, and how to make short runs without touching the results.
9. [Sequences of goals (waypoints)](waypoints.md) — how a robot goes through several goals in order and the episode ends at the last one: the YAML form, how the benchmark moves the robots on, and the limitations.

Use the guides of HeDCA-Bench to run and interpret comparisons, the test
projects to check one method by itself, the concepts guide for the shared
simulator interface, the HPSTN guide for method-specific details, and the
testing guide before and after changing the code.
