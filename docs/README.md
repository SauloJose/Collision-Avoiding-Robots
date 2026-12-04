# Gymnasium and IR-Sim Documentation

This documentation includes:

1. [Gymnasium and IR-Sim: Concepts and Integration](gymnasium-irsim-concepts.md) — explains the roles of Gymnasium and IR-Sim, how their APIs connect, the generic observation/action contract, installation, validation, planner use, and benchmarking.
2. [HPSTN implementation and usage](../src/nn/hpstn/README.md) — documents its policy, observation adapter, training, and inference.
3. [Benchmark: methods, scenarios, and metrics](../src/bench/README.md) — documents the sources and parameters of each method, how mixed-kinematics teams are driven, the error models, and the metrics.
4. [Parameter values](../conf/README.md) — compares the default values of every method with the ones of the authors, and shows the measured effect of each choice.
   [Configured parameters of the methods](method-parameters.md) is its summary in tables: every value, whether it is the authors' or adjusted for the benchmark, and where it is set.
5. [Environment catalog](../environments/README.md) — documents the contents and naming of every scenario.

Use the concepts guide for the shared simulator interface, the HPSTN guide for
method-specific details, and the benchmark guide to run and interpret comparisons.
