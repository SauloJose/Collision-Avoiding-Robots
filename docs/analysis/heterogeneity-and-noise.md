# Heterogeneity and Noise in the Code

How the benchmark represents robots of different geometry and kinematics, what each method sees of them, and how
to add noise to the motion of the robots and to what they measure. Every example below was executed on 2026-11-30.

- [Heterogeneity](#heterogeneity): [in the YAML](#1-in-the-yaml), [geometry](#2-geometry-what-each-method-sees),
  [kinematics](#3-kinematics-the-onboard-converter), [limits](#4-limits-of-speed), [metrics](#5-what-the-metrics-see)
- [Add a Heterogeneous Scenario](#add-a-heterogeneous-scenario)
- [Noise](#noise): [where it can enter](#where-it-can-enter), [motion](#1-noise-in-the-motion-of-the-robot),
  [LiDAR](#2-noise-in-the-lidar), [state of the others](#3-noise-in-the-state-of-the-others),
  [own position](#4-noise-in-the-own-position), [distribution](#5-another-distribution-and-noise-per-robot),
  [levels](#6-a-new-level-of-noise), [starts](#7-displacement-of-the-starts)
- [Reproducibility](#reproducibility)

## Heterogeneity

### 1. In the YAML

Each item of `robot` is one robot, and everything that makes it different is there:

```yaml
robot:
  - name: r0
    kinematics: {name: diff}                              # diff or omni
    shape: {name: circle, radius: 0.2}                    # circle, rectangle, or polygon
    vel_max: [1.5, 1.5]                                   # diff: [v, w]; omni: [forward, lateral]
    vel_min: [0, -1.5]                                    # v_min = 0: the robot does not reverse
    color: 'b'                                            # blue: diff; green ('g'): omni
  - name: r1
    kinematics: {name: omni}
    shape: {name: rectangle, length: 0.65, width: 0.4}
    vel_max: [1.5, 1.5]
    vel_min: [-1.5, -1.5]
    color: 'g'
```

The color is a convention (green: holonomic, blue: non-holonomic) and a test enforces it in the benchmark scenarios.
It does not change any result.

### 2. Geometry: what each method sees

IR-Sim simulates the true shape. What reaches the methods is:

| Who | How a rectangle of 0.65 x 0.4 m is seen | Where |
|---|---|---|
| VO, RVO, ORCA, AVOCADO, S-ORCA, NH-ORCA, DD-AVOCADO, DWA, Heter-CA | The circumscribed disc (0.382 m), times the factor 1.1: 0.42 m | `radius` in `src/scene.py`, `RADIUS_FACTOR` in `src/adapter.py` |
| RL-RVO | The circumscribed disc, plus 0.2 m for the robot itself | `src/nn/rlrvo/rl_rvo_policy.py` |
| HPSTN | The polygon, with its corners | `src/nn/hpstn/hpstn_observation.py` (`outline`) |
| Hybrid-RL | The LiDAR readings of the others (true shape) and the circumscribed radius of itself | `src/nn/hybridrl/` |
| Heter-CA, for what does not communicate | The LiDAR readings (true shape), grouped in discs | `src/lidar.py`, `src/heterca.py` |

Among the geometric planners **nobody represents the shape of another robot**. The circumscribed disc of the rectangle has
0.458 m², 1.8 times the area of the rectangle: safe, and it takes space that is free.

### 3. Kinematics: the onboard converter

Each method plans in one kinematics (`kinematics` in `conf/methods/<name>.yaml`): `omni` methods return
`[forward, lateral]` and `diff` methods return `[v, w]`. When a YAML mixes both, the robots of the other kinematics
receive a converter (`src/onboard_converter.py`), which plays the role of the low-level controller:

```text
method --[command in its kinematics]--> converter --[command of the robot]--> IR-Sim
```

| Robot | Method | What the converter does | Cost |
|---|---|---|---|
| diff | omni | Imposes the velocity on a point 0.1 m ahead of the axle. If `[v, w]` exceeds the limits, both are reduced together. A command to go backward makes it turn in place | The center deviates up to 0.1 m, so planners see the disc 0.1 m larger: a circle of 0.2 m becomes 0.32 m, and a rectangle 0.52 m |
| omni | diff | Reproduces `[v, w]` exactly, and integrates the heading | None |

For the method the team becomes homogeneous: `kinematics`, `velocity`, `vel_min`, and `vel_max` are the ones of its
kinematics. The real motion is always the one of the YAML. `conversions` and `saturated` count the converted commands and
the ones that had to be reduced: they become `adapter_saturation_rate` in the results.

The converter is used only in YAMLs that mix both (`_command_kinematics` in `src/bench/benchmark.py`). Outside them, a
method with the wrong kinematics is refused.

### 4. Limits of speed

The limits come from the YAML through `SCENARIO_VALUES` (`src/bench/methods.py`):

| Value in `scenario:` of the method | Meaning | Who uses it |
|---|---|---|
| `v_max`, `w_max`, `v_min` | What **every** robot of the team can follow (the minimum, or the maximum of `v_min`) | All the planners, except Heter-CA |
| `v_max_per_robot`, `w_max_per_robot` | One value per robot | Heter-CA |

So a slow robot slows down the whole team in all the methods but Heter-CA. With `vel_max: [0.5, 1.0]` in one of eight robots,
NH-ORCA, S-ORCA, DD-AVOCADO, and DWA plan all of them at 0.5 m/s. The default scenarios have equal limits, so this
does not appear in the results.

### 5. What the metrics see

`MetricCollector` (`src/bench/metrics.py`) uses the true geometry (shapely) and the true state: circles, rectangles, and
polygons, without the factor 1.1 and without any noise. A contact between two rectangles is counted with their real corners.
The kinematic violation (`VC`) compares the command of the method with the limits **of the kinematics of the method**: in
converted robots, the violation of the platform is `adapter_saturation_rate`.

## Add a Heterogeneous Scenario

**Only to try**, a path is enough. The team can have any mix:

```powershell
python -m src.bench.benchmark --method ddavocado --scenarios path\to\mixed.yaml --episodes 10 --output out\mixed.json
```

**To enter the benchmark:**

1. Save the YAML in `environments/benchmark/cenario<N>/`. To isolate one factor, copy a scenario that exists and change only
   it: `H_G_env4` is `H_env4` with another `shape` in the odd robots, and nothing else.
2. If the name is of a new family, add it to `SCENARIO_PATTERN` in `src/bench/benchmark.py`, and to `MIXED_SCENARIOS` or
   `default_scenarios_for_method` to enter the default list.
3. To pair it with another scenario (same seeds, so the same displacement of the starts), make both give the same base name
   in `_scenario_first_seed`, as `_G_env` does. Otherwise the seeds derive from the name and differ.
4. Update the count of `test_default_scenarios_follow_method_kinematics` and run
   `python -m unittest src.bench.test_benchmark`, which also checks names, limits, overlaps, and colors.

**A new kinematics** (car-like, for example) needs a converter pair in `src/onboard_converter.py`, its conversion in
`world_to_command` (`src/scene.py`), and `speed_limit` for it. No method plans in it.

## Noise

### Where it can enter

| Noise | Exists | How it is turned on | Who is affected |
|---|---|---|---|
| [Motion of the robot](#1-noise-in-the-motion-of-the-robot) | yes (IR-Sim) | YAML, per robot | Every method |
| [LiDAR range](#2-noise-in-the-lidar) | yes | YAML, per robot | HPSTN, Hybrid-RL, Heter-CA |
| [Position of the others](#3-noise-in-the-state-of-the-others) | yes | Suffix of the scenario or command line | All, except Hybrid-RL |
| Velocity of the others | derived from the position | Same | Same |
| [Own position](#4-noise-in-the-own-position) | no | Small change | |
| Heading of the others and own heading | no | `thetas` in `_controls` of `src/adapter.py` | |
| Angle of the LiDAR beams | no | `angle_std` exists in the YAML and IR-Sim 2.11 ignores it | |
| Static map | no, it is exact for the planners | | |
| [Start](#7-displacement-of-the-starts) | yes | `--start-jitter` | Every method |

Noise is always in what the robot **perceives or executes**. The metrics never see it.

### 1. Noise in the motion of the robot

In the YAML, in `kinematics`. It is applied when the motion is integrated, after the command of the method, and also through the
onboard converter:

```yaml
    kinematics: {name: diff, noise: true, alpha: [0.03, 0.0, 0.0, 0.03]}
    # std of v = sqrt(alpha[0] v² + alpha[1] w²); std of w = sqrt(alpha[2] v² + alpha[3] w²)

    kinematics: {name: omni, noise: true, alpha: [0.0025, 0.0025]}
    # std of forward = sqrt(alpha[0]); std of lateral = sqrt(alpha[1]), in m/s
```

- `alpha` are **variances**, not standard deviations. In `diff` they are proportional to the speed (a stopped robot does
  not shake); in `omni` they are absolute, so a stopped robot **keeps moving** (0.045 m in 2 s with the values above). Do not use
  the default of IR-Sim for `omni` (0.03, that is, 0.17 m/s).
- The models are different, so equal `alpha` do not give equal noise in the two kinematics. In a mixed team, choose them
  so that the standard deviation is the same at the nominal speed, and declare it.
- It can be different in each robot.

### 2. Noise in the LiDAR

In the YAML, in the sensor of each robot:

```yaml
    sensors:
      - {name: lidar2d, range_min: 0.0, range_max: 5.0, angle_range: 3.141592653589793, number: 180,
         noise: true, std: 0.05}
```

Each beam receives a Gaussian error of standard deviation `std` (m). HPSTN reads this sensor. Hybrid-RL and Heter-CA cast their
own beams over the true geometry and use its `std` (`noisy_scan` in `src/lidar.py`). It can be different in each robot: a team
with sensors of different quality is heterogeneous too. Planners that do not use LiDAR are not affected, and pay its simulation
time: remove the sensor to make their runs faster.

### 3. Noise in the state of the others

`src/bench/perception.py`. Each robot has its own noisy view of the other robots and of the moving obstacles:

- perceived position = true position + N(0, `pos_std`²) in each axis, independent in each step;
- perceived velocity = finite difference of the perceived positions, with an exponential filter (`vel_alpha = 0.3`). Its error
  has a standard deviation of 3.25 `pos_std`, and it is late by about 0.2 s.

```powershell
# by the suffix of the scenario: _low 0.02 m, _medium 0.05 m, _high 0.10 m
python -m src.bench.benchmark --method orca --scenarios H_env5_high
# any value, in ALL the scenarios of the run (the name of the results gets _pstd0.05)
python -m src.bench.benchmark --method orca --environment 4 --perception-pos-std 0.05
# without the filter of the velocity, and without any noise
python -m src.bench.benchmark --method orca --scenarios H_env5_high --perception-vel-alpha 1
python -m src.bench.benchmark --method orca --scenarios H_env5_high --perception off
```

The second form is the one that takes noise to scenarios that have no level, such as the narrow passage.

### 4. Noise in the own position

It does not exist: each robot knows its own pose exactly. To add it, three changes in `src/bench/perception.py`:

```python
# PerceptionConfig: one more field
    self_pos_std: float = 0.0
# PerceptionConfig.enabled
        return self.pos_std > 0.0 or self.self_pos_std > 0.0
# observe_per_observer, in place of  out_pos[idx, idx] = pos[:n_observers]
        own = self._rng.normal(0.0, self.config.self_pos_std, (n_observers, 2))
        out_pos[idx, idx] = pos[:n_observers] + own
```

It reaches the geometric planners (which then also see their goal and the walls displaced). Pass `self_pos_std` where
`PerceptionConfig.for_scenario` is called in `benchmark.py`. The learned policies read their own state from the observation
of the environment, so they need the same error in their adapters.

### 5. Another distribution and noise per robot

A truncated Gaussian, as in a model with bounded errors, replaces `self._rng.normal(...)`:

```python
def truncated(rng, std, bound, size):
    values = rng.normal(0.0, std, size)
    while (outside := np.abs(values) > bound).any():
        values[outside] = rng.normal(0.0, std, outside.sum())
    return values
```

With a bound of two standard deviations, the effective standard deviation falls to 0.88 of the nominal one (0.044 in place of
0.05): report the effective one.

One standard deviation per robot (observers are the first axis):

```python
noise = std_per_robot[:, None, None] * self._rng.standard_normal((n_observers, n_ent, 2))
```

### 6. A new level of noise

1. `NOISE_LEVELS` in `src/bench/perception.py` **and** in `src/bench/benchmark.py`, and its value in `DEFAULT_POS_STD`.
2. The YAMLs with the new suffix (`H_env5_extreme.yaml`), with the `std` of the LiDAR.
3. The default lists follow `_noisy`. Update the count in the tests.

The levels of the LiDAR (0.01, 0.05, and 0.15 m) and of the communication (0.02, 0.05, and 0.10 m) were not calibrated with each
other: `_medium` is not the same severity for who uses one and for who uses the other.

### 7. Displacement of the starts

`--start-jitter` (0.05 m by default) moves each start by a random vector of at most that length, equal for every method. It is
not an error of perception: without it, a deterministic method would repeat the same episode.

## Reproducibility

| Source | Generator | Seed |
|---|---|---|
| Start, LiDAR, and motion | IR-Sim and `gymnasium_env.py` | episode |
| State of the others | `PerceptionNoise`, its own generator | episode |
| Random choices of the planners | each one its own | episode |
| AVOCADO and DD-AVOCADO | also `std::random_device` of their library | **none**: two runs are not identical |

The seed of an episode is the one of the scenario (from its name, without the noise suffix and the `G_`) plus the number of the
episode. So the three levels of noise of a scenario are paired, and so are the methods in the same scenario. `H_` and `NH_` are
not. Executed with the same seed, the noise of motion was identical in two runs; with another seed, it was not.
