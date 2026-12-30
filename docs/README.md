# HeDCA-Bench Documentation

The [README of the repository](../README.md) has the installation and a first run. The
[general documentation](documentacao.pdf) (PDF) covers the whole code in one document. The other guides:

## Using the benchmark

| Guide | What it explains |
|---|---|
| [Runner](../projects/BENCHMARK/README.md) | The commands, the options, the configuration files, and the output files of a run |
| [Scenarios](../environments/README.md) | The names and the contents of every scenario, and how to add one |
| [Evaluation](../src/bench/README.md) | A run in the code, mixed teams, error models, seeds, metrics, and the limitations of the comparison |
| [Methods](methods.md) | How each method works, its values next to the authors' ones, what is ours, and its limitations |
| [Configuration](../conf/README.md) | The YAMLs of `conf/` and how to change a value; [adding a method](../conf/methods/README.md) |
| [Waypoints](waypoints.md) | Robots that go through a sequence of goals |

## Reading and changing the code

| Guide | What it explains |
|---|---|
| [Source modules](../src/README.md) | The planners and the shared modules of `src/`, and the interfaces between them |
| [Gymnasium and IR-Sim](gymnasium-irsim-concepts.md) | The environment that runs every method: observation, action, reward, and end of an episode |
| [HPSTN](../src/nn/hpstn/README.md) and [RL-RVO](../src/nn/rlrvo/README.md) | Checkpoints, observation, and actions of these policies, and the training of HPSTN |
| [Test projects](../projects/README.md) | Running one method by itself, with a window, and adding a project |
| [Tests](testing.md) | The unit tests, the check of the methods, and short runs that do not touch the results |
