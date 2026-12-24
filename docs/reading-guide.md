# Reading Guide

Read in this order: each step uses only the steps before it.

## 1. Overview

1. [README.md](../README.md): what the benchmark isolates, the methods, the layout of the repository.
2. [docs/README.md](README.md): the map of the documentation.

## 2. Scenarios

3. [environments/README.md](../environments/README.md): the names and contents of scenarios 0 to 6.
4. [conf/scenarios.yaml](../conf/scenarios.yaml): the scenarios a run executes.
5. [waypoints.md](waypoints.md): sequences of goals.

## 3. Simulator layer

6. [src/README.md](../src/README.md): the modules and the two planner interfaces.
7. [src/scene.py](../src/scene.py): reads the IR-Sim world (obstacles, goals).
8. [src/gymnasium_env.py](../src/gymnasium_env.py): `IRSimGymEnv`, with its observation, action, and reward.
9. [src/onboard_converter.py](../src/onboard_converter.py): one method drives a team with both kinematics.
10. [src/adapter.py](../src/adapter.py): `IRSimAdapter`, which sends the state to a planner and returns the commands.
11. [src/lidar.py](../src/lidar.py): the LiDAR of Heter-CA and Hybrid-RL.
12. [gymnasium-irsim-concepts.md](gymnasium-irsim-concepts.md): the Gymnasium and IR-Sim concepts behind steps 7 to 10.

## 4. Methods

13. [conf/methods/README.md](../conf/methods/README.md), then [_template.yaml](../conf/methods/_template.yaml) and [orca.yaml](../conf/methods/orca.yaml): how a method is registered.
14. Geometric planners, in import order: [rvo.py](../src/rvo.py) → [vo.py](../src/vo.py) → [orca.py](../src/orca.py) → [sorca.py](../src/sorca.py) → [nhorca.py](../src/nhorca.py) → [avocado.py](../src/avocado.py) → [ddavocado.py](../src/ddavocado.py) → [dwa.py](../src/dwa.py) → [heterca.py](../src/heterca.py).
15. Learned policies, each from its `method.py` (the entry used by the benchmark):
    - RL-RVO: [README](../src/nn/rlrvo/README.md) → [method.py](../src/nn/rlrvo/method.py) → [rl_rvo_policy.py](../src/nn/rlrvo/rl_rvo_policy.py) → [rl_rvo_obs.py](../src/nn/rlrvo/rl_rvo_obs.py).
    - HPSTN: [README](../src/nn/hpstn/README.md) → [method.py](../src/nn/hpstn/method.py) → [hpstn_observation.py](../src/nn/hpstn/hpstn_observation.py) → [hpstn_runner.py](../src/nn/hpstn/hpstn_runner.py) → [actor_critic.py](../src/nn/hpstn/actor_critic.py); training: [hpstn_trainer.py](../src/nn/hpstn/hpstn_trainer.py), [train.py](../src/nn/hpstn/train.py).
    - Hybrid-RL: [method.py](../src/nn/hybridrl/method.py) → [hybrid_rl_observation.py](../src/nn/hybridrl/hybrid_rl_observation.py) → [hybrid_rl_policy.py](../src/nn/hybridrl/hybrid_rl_policy.py).
16. [conf/README.md](../conf/README.md) and [method-parameters.md](method-parameters.md): the values of each method compared with the authors' values.

## 5. Benchmark

17. [src/bench/README.md](../src/bench/README.md): the methods, the noise, the metrics.
18. [methods.py](../src/bench/methods.py): reads `conf/methods/*.yaml`.
19. [controllers.py](../src/bench/controllers.py): builds a planner or a policy from a method.
20. [perception.py](../src/bench/perception.py): communication noise.
21. [metrics.py](../src/bench/metrics.py): metrics per episode and per scenario.
22. [config_file.py](../src/bench/config_file.py), [eta.py](../src/bench/eta.py), [labels.py](../src/bench/labels.py): configuration file, time estimate, labels.
23. [benchmark.py](../src/bench/benchmark.py): `BenchmarkConfig` → `BenchmarkRunner` → `main`.
24. [projects/BENCHMARK/README.md](../projects/BENCHMARK/README.md), [default.yaml](../projects/BENCHMARK/configs/default.yaml), [entry.py](../projects/BENCHMARK/entry.py): how to run it and its output files.

## 6. Test projects

25. [projects/README.md](../projects/README.md): what the projects are for and how to add one.
26. [world_utils.py](../src/world_utils.py) → [planner_entry.py](../src/planner_entry.py) → [gymnasium_runner.py](../src/gymnasium_runner.py) → [projects/ORCA_proj/entry.py](../projects/ORCA_proj/entry.py). The other `entry.py` files follow the same pattern.

## 7. Tests

27. [testing.md](testing.md) → [check_methods.py](../src/bench/check_methods.py) → [test_onboard_converter.py](../src/test_onboard_converter.py) → [test_methods.py](../src/test_methods.py) → [test_benchmark.py](../src/bench/test_benchmark.py).

## You can skip

- `extras/`: code and weights from other authors.
- `projects/*/entryGym.py`, [utils/gerador_yaml.py](../utils/gerador_yaml.py), `environments/benchmark/images.py` and `test.py`: training and scenario-preview helpers.
