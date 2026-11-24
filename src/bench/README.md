# Benchmark Methods: Current Capabilities and Limitations

This document describes the methods registered in the general benchmark runner
(`src/bench/controllers.py` and `src/bench/benchmark.py`), as well as explaining
how they interact with IR-Sim and how measurement errors (sensors and
inter-agent communication) are modeled and applied. The limitations below refer
to the implementation and adapters in this repository; they do not necessarily
describe all capabilities of the original formulations.

## Summary

| Method | Kinematics accepted by the runner | Obstacle representation | Sensors / DRL / Noise | Main limits and constraints |
|---|---|---|---|---|
| `orca` | Omnidirectional only | Circles and polygon segments; the integration treats scenario obstacles as static. Robots are circles. | No sensors and no DRL. Receives position/velocity noise in communication with teammates (`PerceptionNoise`). | Shared maximum speed across the team and planner acceleration; the simulator still limits each command individually. |
| `rvo` | Omnidirectional only | Circular obstacles; polygon segments are not used by `PyRVO`. The integration treats scenario obstacles as static. | No sensors and no DRL. Receives position/velocity noise in communication with teammates (`PerceptionNoise`). | Speed and acceleration limited by the planner; finite velocity sampling and neighborhood resolution. |
| `sorca` | Differential only | Same circle and segment support as ORCA; scenario obstacles treated as static. Robots modeled as effective disks. | No sensors and no DRL. Receives position/velocity noise in communication with teammates (`PerceptionNoise`). | Speed and acceleration limits in the planner, wheel velocity saturation, and final simulator limits. |
| `nhorca` | Differential only | Same circle and segment support as ORCA; scenario obstacles treated as static. Robots modeled as expanded disks. | No sensors and no DRL. Receives position/velocity noise in communication with teammates (`PerceptionNoise`). | Kinematic limits approximated by the reachable velocity set; wheel saturation and final simulator limits. |
| `vo` | Omnidirectional only | All obstacles are approximated by circles; uses current velocity for moving obstacles. | No sensors and no DRL. Receives position/velocity noise for teammates and dynamic obstacles (`PerceptionNoise`). | Shared maximum speed, controller-configured acceleration, and sampled search within a limited horizon and range. |
| `avocado` | Omnidirectional only | Static polygons, static circles, and circular dynamic obstacles with current velocity. | No sensors and no DRL. Receives shared noise for agents and dynamic obstacles (`PerceptionNoise`). | Uses a single joint simulator for the entire team; individual maximum speed per robot and final simulator limits. |
| `dwa` | Exclusively differential team | Circles and polygons using true geometry; neighboring robots are treated as moving obstacles. | True simulator state; no sensors, no DRL, and no communication noise. | Uses individual velocity limits and an acceleration window defined in DWA; does not accept scenarios with holonomic robots. |
| `rlrvo` | Differential and omnidirectional | Circular obstacles derived from the observation; considers current velocity and nearby neighbors. | Pretrained recurrent policy (DRL); observation derived from true simulator state (no LiDAR and no communication noise). | Policy uses `v_max=1.0 m/s` by default; commands are clipped to the scenario's action space. No explicit acceleration limit. |
| `hpstn` | Differential only, circular robots | 2D LiDAR for obstacles; communication for neighbors, with limits defined by the checkpoint. | Pretrained recurrent policy (DRL) with a 3-frame history. **Two noise sources:** simulated LiDAR + communication noise (`PerceptionNoise`). | Registered in the general runner; uses checkpoint action scaling and saturation by the robot's maximum velocities. |
| `rlraw` | Differential only | Raw 2D LiDAR readings only (no explicit communication of neighbor states). | DRL policy fed by a history of LiDAR beams; subject only to the sensor noise configured in the YAML. | Requires an exclusively differential team; commands clipped to the scenario's action space. |

---

## Error Modeling and Application (Sensors and Communication)

To allow robustness analysis under uncertainty without compromising physical
evaluation, the benchmark separates **controller perception** from **metric
evaluation**. The `MetricCollector` (`src/bench/metrics.py`) always queries the
true state of `env.sim` to record collisions, minimum clearance, and goal
arrivals.

There are two independent error sources in the system:

### 1. Sensor Noise (LiDAR — Sensor Level)
- **Affected methods:** `hpstn` (for obstacle detection) and `rlraw` (for the
  entire environment perception).
- **How it works:** The beams of IR-Sim's `Lidar2D` sensor are perturbed
  according to the range and angle noise parameters defined in each scenario's
  `.yaml` file (for example, in the `*_low`, `*_medium`, and `*_high` variants
  of scenario 5).

### 2. Position and Velocity Noise (Communication — Agent Level)
- **Integrated methods (`PERCEPTION_WIRED`):** `orca`, `rvo`, `sorca`,
  `nhorca`, `vo`, `avocado`, and `hpstn` (for the position/velocity received
  from allied robots).
- **Implementation (`src/bench/perception.py` — `PerceptionNoise`):**
  - **Perceived position:** For each axis ($x, y$), independent Gaussian noise
    is added to the true position:
    $$\text{pos}_{\text{perceived}} = \text{pos}_{\text{true}} + \mathcal{N}(0, \text{pos\_std}^2)$$
    The default standard deviations per scenario suffix are: `low = 0.02 m`,
    `medium = 0.05 m`, and `high = 0.10 m` (scenarios without a suffix use
    `0.0 m`).
  - **Perceived velocity:** Computed via finite difference between consecutive
    noisy positions, $(\text{noisy}_t - \text{noisy}_{t-1}) / \Delta t$, and
    smoothed by an exponential moving average (EMA) filter controlled by
    `vel_alpha` (default `0.3`; smaller values increase smoothing and `1.0`
    disables filtering). On the first step of an episode, the estimated
    velocity starts at zero.
  - **Noise scope:** The **observing robot's own** pose and velocity remain
    exact, as do **static obstacles** (assuming a known map). Only **allied
    robots** (and **dynamic obstacles** in `vo` and `avocado`) are perturbed.
  - **Observation modes:**
    - *Per-observer (`observe_per_observer`):* Used by `orca`, `rvo`, `sorca`,
      `nhorca`, `vo`, and `hpstn`. Generates an independent noisy view for each
      robot in the team, keeping only its own row exact.
    - *Shared (`observe_shared`):* Used by `avocado`, because the planner
      maintains a single joint internal world for all agents. Each entity
      receives noise with standard deviation $\text{pos\_std} / \sqrt{2}$ so
      that the relative error between pairs of agents matches the per-observer
      mode.
- **Hybrid case (`hpstn`):** Because HPSTN combines sensor and communication
  inputs, it is subject to **both error sources simultaneously**: LiDAR noise
  (from the `.yaml`) affects obstacle features, while `PerceptionNoise`
  perturbs neighboring robots' positions and velocities.
- **Methods without communication noise (`dwa` and `rlrvo`):** Still consume
  the true simulator state. When run on noisy scenarios with `--perception auto`,
  `benchmark.py` emits a warning (`warnings.warn`).

### 3. Reproducibility and CLI Configuration
- **Paired and isolated seeds:** `PerceptionNoise` uses its own random number
  generator derived from the episode seed, separate from the planners' internal
  RNGs. Additionally, per-scenario seed derivation strips the `_low`, `_medium`,
  and `_high` suffixes, ensuring identical initial conditions for paired
  comparisons across noise levels.
- **Default scenarios:** By default, only environment 5 (`H_env5` and `NH_env5`)
  includes the `_low`, `_medium`, and `_high` variants in the automatic list,
  but any scenario (`env1` through `env6`) can receive noise via the command
  line:
  - `--perception {auto,off}`: `'auto'` (default) uses the level indicated by
    the scenario suffix; `'off'` disables communication noise (`pos_std = 0.0`)
    across all scenarios (useful, for instance, to evaluate `hpstn` with LiDAR
    noise only).
  - `--perception-pos-std <value>`: enforces a standard deviation in meters for
    **all** scenarios in the run, overriding the suffix default (allows
    injecting communication noise into scenarios 1 to 4 or 6, or isolating
    communication noise in `hpstn` by using a base scenario without LiDAR
    noise).
  - `--perception-vel-alpha <value>`: adjusts the $\alpha \in (0, 1]$ smoothing
    factor of the estimated velocity exponential filter.

---

## Method Details

### ORCA (`orca`)

- The adapter accepts only omnidirectional teams and provides robot positions,
  velocities, goals, and radii to the planner.
- Robots are modeled as disks. Circular obstacles are modeled as circles;
  static polygonal obstacles can be provided as boundary line segments.
- In the current integration, `IRSimAdapter` builds the static obstacle list
  from `sim.obstacle_list` without forwarding their velocities. Thus, any
  moving obstacle in that list is not predicted as moving by ORCA.
- When `PerceptionNoise` is active, `IRSimAdapter` evaluates the planner from
  each robot's individual perspective (`observe_per_observer`), keeping its own
  pose and velocity exact while perturbing teammates' positions and velocities.
- The planner uses a finite collision horizon and neighborhood range
  (`t_h=1.5 s`, `d_max=6 m`) and considers at most 10 neighbors.
- The speed limit is a single value shared across the team, computed from the
  highest limit among the robots. The planner limits velocity changes using
  `a_max=20.5`; this value is not read as each robot's individual acceleration
  limit.

### RVO (`rvo`)

- The adapter accepts only omnidirectional teams.
- `PyRVO` receives circular obstacles. Although the interface accepts
  `static_lines`, the current implementation ignores them; therefore, polygonal
  boundaries provided by the adapter do not protect the robot in this method.
- As in ORCA, obstacles from the simulator list arrive at the adapter as
  static, without velocity prediction for moving objects.
- Supports per-observer communication noise via `IRSimAdapter`
  (`observe_per_observer`), perturbing teammates' positions and velocities.
- Robots are processed sequentially prioritized by proximity to their goals.
  Already-processed robots become non-reciprocal constraints for subsequent
  ones, which can make outcomes order-dependent.
- Velocity search is sampled (`30 x 30` samples by default), with a `5 s`
  horizon and `10 m` range, limiting resolution and lookahead distance.
- In the benchmark, maximum speed is shared across the team and `a_max=20.5`
  is used to form the dynamic window. The simulator clips each command to the
  respective robot's action space.

### S-ORCA (`sorca`)

- The adapter accepts only differential teams.
- Applies ORCA at a shifted effective center and converts the computed
  holonomic velocity into wheel velocities. This approximates robots as disks
  with an expanded effective radius rather than exact rectangular bodies.
- Uses the circular obstacle and boundary segment support inherited from ORCA.
  However, the integration also treats objects in `sim.obstacle_list` as static,
  ignoring the velocity of moving obstacles.
- Supports per-observer communication noise via `IRSimAdapter`
  (`observe_per_observer`): teammates' positions are perturbed and their
  estimated velocities are projected onto each neighbor's heading to form
  perceived wheel velocities.
- The speed limit and `a_max=20.5` are shared in the planner configuration.
  Wheel velocities are saturated; there is no separate individual angular
  limit in the adapter beyond the final limits enforced by the simulator.

### NH-ORCA (`nhorca`)

- The adapter accepts only differential teams.
- Computes ORCA for disks with an expanded radius and projects commands onto the
  set of velocities reachable by a differential-drive robot. Tracking error is
  modeled, though the body is still approximated by a disk rather than its exact
  geometry.
- Supports circular obstacles and boundary segments via the ORCA core; in the
  current integration, objects in `sim.obstacle_list` are treated as static.
- Supports per-observer communication noise via `IRSimAdapter`
  (`observe_per_observer`), applying position error and projected velocity to
  allied robots.
- In the benchmark, `v_max` and `a_max=20.5` are shared across the team. The
  internal angular limit is taken from the highest angular limit among the
  scenario's robots (falling back to `1.5 rad/s` or a user-supplied `w_max`
  option). Wheel velocities and resulting commands are clipped by the simulator.

### VO (`vo`)

- The adapter accepts only omnidirectional teams.
- Robots and obstacles are represented as circles. For polygonal obstacles, the
  adapter uses an approximate center and radius and does not pass wall segments
  to VO.
- Unlike the ORCA adapter, `VOController` reads the current velocity of objects
  in `sim.obstacle_list`. Prediction assumes constant velocity over the
  horizon and does not model future trajectory changes.
- Supports per-observer perception noise (`observe_per_observer`) applied to
  both allied robots and dynamic obstacles, while keeping the observing robot
  and static obstacles exact.
- Uses `t_h=5 s`, `d_max=10 m`, and a `30 x 30` sampled velocity search. In the
  benchmark, `a_max=2.0` is the default and maximum speed is shared across the
  team. Final individual limits remain enforced by the simulator.

### AVOCADO (`avocado`)

- The adapter accepts only omnidirectional teams (`PyAVOCADO`).
- Explicitly separates static obstacles (polygons and circles) from circular
  dynamic obstacles (with their current velocity).
- Uses a single joint simulator for the entire team; consequently, it receives
  perception noise in shared mode (`observe_shared` with
  $\text{pos\_std}/\sqrt{2}$) applied to robots and dynamic obstacles.
- Respects each robot's individual maximum velocity limits (`vel_max`) and
  converts world velocities into body-frame robot commands.

### DWA (`dwa`)

- The adapter processes each differential robot in the team; other robots are
  treated as circular moving obstacles with constant current velocity.
  Scenarios containing holonomic robots are incompatible with this method.
- Circular obstacles use IR-Sim's center and radius; polygons are checked via
  exact edge distances, avoiding false blockages caused by bounding circles.
  Moving obstacles are predicted with constant current velocity.
- By default, the benchmark runs `NO_NH_env2` and `NH_env2` through `NH_env5`
  (plus noisy variants of `NH_env5`); `env1` and `env6` mix kinematics and are
  incompatible.
- DWA is a local planner with no global route search or explicit priority
  coordination between robots. Deadlocks may occur in congested intersections
  even without collisions.
- Trajectory search predicts `3 s` ahead, considers obstacles within `5 m`, and
  samples linear and angular velocities in steps of `0.02`.
- Linear and angular velocity limits are updated from the robot's limits in
  IR-Sim. The acceleration window uses DWA's internal defaults (`1 m/s²` linear
  and `100 deg/s²` angular), which are not automatically inferred from YAML
  acceleration limits.
- Does not use LiDAR and does not receive communication noise: it directly
  queries the robot's true state and the simulator's obstacle list.

### RL-RVO (`rlrvo`)

- Pretrained DRL recurrent policy (`RLRVOPolicy`). The benchmark loads the
  project's default checkpoint or a user-specified checkpoint; it does not
  train the policy during benchmark execution.
- Accepts differential and omnidirectional robots, but no other kinematics.
  For differential robots, it converts the policy's predicted velocity into
  linear and angular velocities.
- Considers at most five neighbors within `4 m`. The observation includes ego
  state, desired velocity, and relative neighbor/obstacle features; geometric
  entities are represented as circles, so polygons are not modeled with exact
  geometry.
- Observations are constructed directly from the true states of `IRSimGymEnv`,
  without LiDAR and without communication noise injection.
- The default policy configuration uses `v_max=1.0 m/s`. Network-predicted
  increments are bounded, though there is no explicit per-second acceleration
  constraint. The benchmark clips the final command to the scenario's action
  space.

### HPSTN (`hpstn`)

- Registered in the general runner under `--method hpstn`. When no scenarios are
  explicitly specified, it runs `NO_NH_env2`, `NH_env2` through `NH_env5`, and
  the `NH_env5_low`, `NH_env5_medium`, and `NH_env5_high` variants; `env1`,
  `env6`, and holonomic variants do not meet the adapter's current requirements.
- The adapter (`HPSTNObservationAdapter`) accepts only teams of circular
  differential-drive robots; omnidirectional kinematics or rectangular shapes
  are rejected.
- **Hybrid architecture (sensor + communication) with two noise sources:**
  - *Obstacles (sensor-level):* Uses a simulated `Lidar2D` per robot (180
    beams, `5 m` range, and `180°` field of view). If the YAML lacks a LiDAR,
    the adapter creates one; an existing sensor with incompatible parameters
    raises an error. Obstacle features are subject to the LiDAR noise
    configured in the `.yaml` and are capped by `observation_radius` and
    `max_obstacles` from the checkpoint.
  - *Neighbors (communication-level):* Features for other robots (up to
    `max_neighbors` from the checkpoint) are computed from positions and
    velocities perturbed by `PerceptionNoise.observe_per_observer`, keeping only
    the robot's own state (`ego`) exact. Setting `--perception off` isolates
    noise to the LiDAR alone; using `--perception-pos-std` on a base scenario
    without LiDAR noise isolates noise to communication alone.
- The policy is recurrent, trained via PPO, and loaded from a checkpoint
  (default `O_HPSTN`); weights are frozen during inference. It takes a
  three-frame history, and the checkpoint's `config.yaml` governs network
  architecture, feature limits, and action scaling.
- Policy outputs are normalized in `[-1, 1]`, scaled according to the
  checkpoint, transformed from desired velocity in the goal frame into
  differential linear/angular commands, and saturated by each robot's `vel_min`
  and `vel_max` limits. There is no explicit per-second acceleration limit in
  this conversion.
- Obstacle geometry is reconstructed from LiDAR returns and encoded into
  features; objects outside the sensor range/FOV or beyond `max_obstacles` do
  not appear in this part of the observation.

### RL-RAW (`rlraw`)

- Registered in the general runner under `--method rlraw`, using a pretrained
  DRL policy (`RLRAWPolicy`, default checkpoint `stage2`) fed by a history of
  LiDAR scans (`RLRAWObservationAdapter`).
- Requires scenarios composed exclusively of differential-drive robots.
- Does not use neighbor state communication or `PerceptionNoise`: all
  perception of obstacles and other agents comes exclusively from the simulated
  `IRSimGymEnv` LiDAR beams (and is therefore subject only to the sensor noise
  defined in the scenario's `.yaml`).

## Common Evaluation Limitations

- The benchmark clips every command to the robot's action space before sending
  it to IR-Sim. The kinematic violation metric evaluates the generated command
  *before* clipping, comparing it against velocity limits and—when configured or
  available on the robot—acceleration limits. Consequently, it may count
  commands that the simulator never actually executed.
- For ORCA, RVO, S-ORCA, NH-ORCA, VO, and AVOCADO, the adapter requires all
  robots in the scenario to share the same kinematics (omnidirectional for
  ORCA, RVO, VO, and AVOCADO; differential for S-ORCA and NH-ORCA). DWA, HPSTN,
  and RL-RAW require exclusively differential teams (with circular robots in
  the case of HPSTN).
- The full list of registered methods and noise options available in the
  general runner can be inspected with `python -m src.bench.benchmark --help`.