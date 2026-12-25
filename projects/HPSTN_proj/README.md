# HPSTN: Hierarchical Perception Spatio-Temporal Network

> **Test project of [HeDCA-Bench](../../README.md).** It runs HPSTN by itself in IR-Sim, to check its code and watch how it behaves on a scenario. The results of the benchmark come from [`projects/BENCHMARK`](../BENCHMARK/README.md).

HPSTN is a policy trained by reinforcement learning for differential-drive robots. Each robot sees
the obstacles with its LiDAR and knows the other robots by communication. Both reach the network as
velocity obstacles (the velocities that would lead to a collision) of the last three steps, and the
network gives the velocity of the robot, which is converted to `[v, w]`.

The network, the calculation of its input, and the weights are the ones of the authors, without
retraining; IR-Sim takes the place of their simulator. The comparison with the article is in
[`docs/methods.md`](../../docs/methods.md#hpstn), and the details of the policy and of its training are
in the [guide of `src/nn/hpstn/`](../../src/nn/hpstn/README.md).

## Run

From the repository root:

```powershell
pip install -r requirements.txt
python projects\HPSTN_proj\entry.py
```

The default scenario is `environments\benchmark\worlds\world_ro.yaml`, with ten robots among static
obstacles. Choose another one, with differential-drive robots or a mixed team, with the
[shared options](../README.md#options):

```powershell
python projects\HPSTN_proj\entry.py --benchmark NH_env3 --show-lidar
python projects\HPSTN_proj\entry.py --path environments\benchmark\cenario1\NH_env1.yaml
python projects\HPSTN_proj\entry.py --checkpoint R_HPSTN --no-render
```

`--checkpoint` chooses the weights: `O_HPSTN` (the default, and the one of the benchmark), `R_HPSTN`,
and `C_HPSTN`, of the authors, or the folder of a training. `--device cuda` runs the network on a GPU,
and `--help` lists all the options. In the benchmark the method is `hpstn`:

```powershell
python -m src.bench.benchmark --method hpstn --environment 1
```

## Train

`entryGym.py` trains the network with PPO, through the [Gymnasium interface](../../docs/gymnasium-irsim-concepts.md)
of the simulator. A short run, only to check the code, and the policy it saves:

```powershell
python projects\HPSTN_proj\entryGym.py --total-steps 1200 --rollout-steps 120 --update-epochs 4 --output-dir src\nn\hpstn\models\runs\short
python projects\HPSTN_proj\entry.py --checkpoint src\nn\hpstn\models\runs\short
```

The options of a complete training, the worlds, and the reward are in the
[guide](../../src/nn/hpstn/README.md#train).

## Limitations of the method

- The network only accepts the LiDAR of its training: 180 beams, 180°, and 5 m. A robot without a LiDAR
  in the YAML gets this one, and a LiDAR with another geometry is an error.
- Rectangular robots are observed with their shape, but the weights were trained with circular robots
  only.

## Original research

- Zhou et al., “Hierarchical Perception Spatio-Temporal Network for Distributed Multi-Robot Collision
  Avoidance,” IEEE Transactions on Automation Science and Engineering, 2026
  ([DOI](https://doi.org/10.1109/TASE.2026.3702740)).
- [Authors' repository](https://github.com/ZCBao/hpstn), with the network, the velocity obstacles, and
  the checkpoints used here ([license](../../src/nn/hpstn/LICENSE)).
