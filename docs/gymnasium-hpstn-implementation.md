# Gymnasium and HPSTN: Code Implementation Guide

## Detailed Guide to the Five Gymnasium and HPSTN Files

This section documents the purpose and public/internal methods of the five
files that make up the reusable IR-Sim/Gymnasium interface and the HPSTN
inference contract:

1. [`src/gymnasium_env.py`](../src/gymnasium_env.py) - generic IR-Sim-to-Gymnasium environment.
2. [`src/gymnasium_runner.py`](../src/gymnasium_runner.py) - small runners for existing planners and adapter smoke tests.
3. [`projects/HPSTN_proj/hpstn_gym_env.py`](../projects/HPSTN_proj/hpstn_gym_env.py) - HPSTN-specific observation/action adapter.
4. [`src/nn/hpstn/actor_critic.py`](../src/nn/hpstn/actor_critic.py) - neural observation encoders, PPO actor, critic, and inference interface.
5. [`projects/HPSTN_proj/hpstn_runner.py`](../projects/HPSTN_proj/hpstn_runner.py) - checkpoint/config loading, world selection, and trained-policy inference.

The descriptions below follow the responsibilities in the code. The generic
environment owns the simulation contract, the HPSTN environment translates
that contract into the learned network's expected features, the actor-critic
maps feature histories to actions, and the checkpoint runner connects the
policy to a selected world. `gymnasium_runner.py` is a convenience for
traditional planners; it is not an RL trainer.

### End-to-End Data Flow

```text
IR-Sim YAML
    |
    v
IRSimGymEnv (IR-Sim world, native robot commands, generic state/reward)
    |                                      |
    | generic Gymnasium observations       | IR-Sim simulator object for
    | and actions                          | existing IRSimAdapter planners
    v                                      v
HPSTNGymEnv                             gymnasium_runner.py
    |
    | ego/obstacle/neighbor features with three-frame history
    v
HPSTNCheckpoint.act(...)
    |
    v
PPOActorCritic.act(...) -> normalized per-robot actions
    |
    v
HPSTNGymEnv converts normalized goal-frame velocities
to IR-Sim differential-drive (linear, angular) commands
```

The generic observation and the HPSTN observation are different contracts.
The generic environment returns robot/obstacle state arrays. The HPSTN
environment returns fixed-shape features matching the checkpoint. Do not
pass generic observations directly to an HPSTN checkpoint.

## 1. `src/gymnasium_env.py` - Generic Environment

### Purpose and data contract

`IRSimGymEnv` subclasses `gymnasium.Env` and owns one IR-Sim instance loaded
from a YAML path. It adapts IR-Sim's simulation step to Gymnasium's
`reset()`/`step()` API without implementing robot physics. Robot and obstacle
counts are read when the environment is created; therefore the observation
and action spaces stay fixed for that instance.

The generic observation is a dictionary of `numpy.float32` arrays:

| Key | Shape | Columns |
|---|---:|---|
| `robots` | `(N, 8)` | `x`, `y`, heading, goal `x`, goal `y`, velocity component 1, velocity component 2, radius |
| `obstacles` | `(M, 5)` | center `x`, center `y`, velocity `x`, velocity `y`, radius |

For differential-drive robots, the action columns are linear velocity and
angular velocity `(v, omega)`. For holonomic robots, they are planar velocity
`(vx, vy)`. `action_space` takes its per-robot bounds from the YAML velocity
limits. Polygon obstacles are summarized for this interface by a representative
center and IR-Sim's reported bounding radius; their full vertex lists are not
returned in this observation.

### `IRSimGymEnv`

#### `__init__(environment_path, *, render_mode=None, render_interval=0.05, max_episode_steps=2000, arrival_threshold=0.2, seed=None)`

Resolves and validates the YAML file, creates the IR-Sim world, captures the
robot/obstacle counts, and builds the Gymnasium spaces. At least one robot is
required. `render_mode` accepts only `None` or `"human"`; `None` disables the
IR-Sim plot. The optional `seed` is passed to IR-Sim when the initial world is
created. `max_episode_steps` and `arrival_threshold` must be positive.

The principal instance attributes are:

- `environment_path`: resolved YAML path.
- `sim`: current IR-Sim environment, exposed so compatible planner adapters
  can inspect the underlying simulator.
- `_robot_count` and `_obstacle_count`: entity counts fixed for this instance.
- `action_space` and `observation_space`: Gymnasium spaces derived from that
  world.
- `_episode_steps`, `_has_reset`, and `_previous_observation`: per-episode
  bookkeeping for truncation, restart behavior, and reward calculation.
- `reward_function`: callback invoked by `step()` to calculate the scalar reward.

#### `_make_sim(seed=None)`

Creates the simulator with `irsim.make(...)`. The plot is disabled for
`render_mode=None`; when provided, `seed` is forwarded to IR-Sim.

#### `_restart_sim(seed)`

Ends the current IR-Sim instance and creates another one from the same YAML.
If no seed is supplied, it draws one from Gymnasium's seeded random generator.
After creation it verifies that robot and obstacle counts match the spaces
created in `__init__`; a changed count raises `RuntimeError`.

This is how a seeded/subsequent reset gets a fresh scenario. Because the
simulator is recreated, rendering clients should treat the exposed `sim`
object as replaceable across resets and retrieve `env.sim` again after reset.

#### `_observation()`

Reads the current IR-Sim state into the generic `robots` and `obstacles`
arrays. Missing robot velocity is represented by zeros; a robot without a
goal is represented as having its current position as its goal. For polygon
obstacles with vertices, the center is computed from the available vertex
coordinates; other center and radius data come from IR-Sim obstacle info.

#### `_goal_distances()`

Returns each robot's Euclidean distance to its goal, using the current
position when a goal is absent. It is used for termination checks and the
`goal_distances` entry in `info`.

#### `reset(*, seed=None, options=None) -> (observation, info)`

Resets Gymnasium's random generator. Non-empty `options` are rejected because
the generic adapter does not currently implement reset options. The first
unseeded call uses the already-created scenario; a seeded first call or any
later reset recreates IR-Sim. It then clears the step counter, stores a copy of
the initial observation for the next reward calculation, and returns the
observation with `{"seed": seed}`.

If a seed is passed to the constructor and the first episode should use that
initial world, call `reset()` without a second seed. Calling `reset(seed=...)`
after construction deliberately rebuilds the simulator to apply the reset
seed.

#### `step(action) -> (observation, reward, terminated, truncated, info)`

Validates the action shape, finite values, and Gymnasium action-space bounds.
A flat two-component action is accepted only for a one-robot world; otherwise
the action shape must be `(N, 2)`. It reshapes each row into an IR-Sim command
and advances the simulator once.

The configured `reward_function` receives
`(previous_observation, action, observation, terminated, truncated, info)` and
must return a finite scalar. By default, the reward is the decrease in mean
robot-to-goal distance, plus `+10` if all robots reach their goals or `-10` if
a robot collision is detected. Define and pass another callback for
research-specific costs such as energy, smoothness, or path length.

- `terminated=True` on team success, robot collision, or `sim.done()`.
- `truncated=True` when `max_episode_steps` is reached and the episode has not
  already terminated.
- `info` includes `is_success`, `collision`, `goal_distances` (`float32`),
  per-robot `robot_collisions`, and the current `step`.

For human rendering, the method calls `render()` after each simulator step.

#### `render() -> None`

Calls `sim.render(render_interval)` only when `render_mode == "human"`;
otherwise it is a no-op.

#### `close() -> None`

Ends the underlying IR-Sim world and clears `sim` so the environment can be
closed without ending the same instance twice.

## 2. `src/gymnasium_runner.py` - Planner Helpers

This module is intentionally small. It reuses the generic environment to run
existing IR-Sim planners or to test the wrapper with zero actions. It contains
no policy, optimizer, training loop, checkpointing, or reward implementation.

### `run_adapter_policy(env, adapter, *, max_steps, seed=0) -> None`

Runs a planner that implements the existing `IRSimAdapter` interface:

1. Calls `env.reset(seed=seed)`.
2. Calls `adapter.step(env.sim)` to obtain simulator-native command vectors
   and the adapter's `all_arrived` flag.
3. Converts the commands to a `(N, 2)` `float32` array.
4. Sends that array through `env.step(...)`, so the Gymnasium wrapper remains
   responsible for stepping IR-Sim.
5. Stops when the adapter reports arrival, Gymnasium reports termination, or
   the episode is truncated.
6. Closes the environment in `finally`, including when an error occurs.

The function returns no episode metrics. Callers that need metrics should
collect them in their own loop or extend the runner deliberately.
`max_steps` should be positive. The supplied adapter must produce one
two-component command per robot represented by the environment.

### `run_interface_smoke_test(env, *, max_steps=1, seed=0) -> None`

Exercises `reset()`, `step()`, and `close()` without a planner. It repeatedly
sends an all-zero action with the exact shape of `env.action_space`, stopping
on termination or truncation. This tests basic interface wiring only; it does
not test navigation behavior, rewards for successful motion, or a learned
policy.

## 3. `projects/HPSTN_proj/hpstn_gym_env.py` - HPSTN Adapter

### Purpose and fixed learned observation shape

`HPSTNGymEnv` wraps `IRSimGymEnv`, not a second simulator. It converts IR-Sim
state and sensor readings into the input features expected by the supplied
HPSTN checkpoint. It controls the robot team as one Gymnasium agent: one
shared policy produces one two-component action per robot, while the reward
is shared by the team from the generic environment.

The output observation keys and shapes are:

| Key | Shape | Meaning |
|---|---:|---|
| `ego` | `(N, 3, 6)` | Three frames of six per-robot ego features |
| `obstacles` | `(N, 3, max_obstacles, 7)` | Three frames of fixed-size local obstacle features |
| `neighbors` | `(N, 3, max_neighbors, 7)` | Three frames of fixed-size robot-neighbor features |

The ego vector contains goal-frame velocity components, radius, heading error
relative to the goal, desired speed, and distance to the goal. Obstacle and
neighbor features are generated using the retained LO/RVO feature calculators.
The builder converts each legacy item to seven `float32` values. Exact
feature ordering/scales are part of the trained checkpoint contract; do not
change them without checking or retraining the policy.

Actions have shape `(N, 2)`, `float32`, and normalized bounds `[-1, 1]`.
`HPSTNGymEnv` currently requires circular differential-drive robots and an
IR-Sim 2D LiDAR with 180 beams, a 5 m range, and a 180-degree field of view.
The number of robots is fixed for an instance; feature arrays are padded or
truncated to `max_obstacles` and `max_neighbors`.

### Constants

- `HISTORY_LENGTH = 3`: number of frames passed to the policy.
- `LIDAR_RANGE = 5.0`, `LIDAR_ANGLE_RANGE = pi`,
  `LIDAR_RANGE_COUNT = 180`: required native sensor geometry.
- `OBSERVATION_RADIUS = 5.0`: default local range for LO/RVO feature selection.
- `MAX_OBSTACLES = 5`, `MAX_NEIGHBORS = 5`: default output capacities.
- `GOAL_TOLERANCE = 0.1`: tolerance used when constructing desired velocity.
- `OBSERVATION_LIMIT`: finite `float32` maximum used as broad observation-space
  bounds.

### `_LidarObservation`

`_LidarObservation(sensor)` is a lightweight compatibility view of an IR-Sim
LiDAR. It stores the sensor offset, maximum range, beam angles, scan origin,
and measured ranges in NumPy arrays. It adapts sensor fields for the legacy
LO/RVO feature calculators; it does not perform ray casting.

### `_RobotObservation`

`_RobotObservation(robot_id, state, goal, velocity, radius, max_speed, lidar)`
is a compatibility view of one robot for the legacy HPSTN feature code. It
holds the ID, pose, goal, estimated world velocity, radius, speed limit, and
adapted LiDAR.

- `cal_des_vel_abs()` returns a desired velocity vector toward the goal at
  `max_speed`; it returns zero inside `GOAL_TOLERANCE`.
- `self_state()` assembles the legacy self-state fields: position, velocity,
  radius, desired velocity, and goal.
- `obs_state()` assembles the compact neighbor-state fields: position,
  velocity, and radius.

### `HPSTNGymEnv`

#### `__init__(environment_path, *, render_mode=None, render_interval=0.05, max_episode_steps=2000, arrival_threshold=0.2, observation_radius=5.0, max_obstacles=5, max_neighbors=5, action_scale=None, seed=None)`

Creates the generic base environment, records the fixed robot count, sets up
the observation builder and three-frame history, validates robot type and
velocity limits, establishes per-robot action scales, declares Gymnasium
spaces, and ensures that each robot has a compatible native LiDAR.

An explicit `action_scale` may be one pair `(2,)` shared across robots or a
per-robot array `(N, 2)`. Values must be positive and finite. When omitted,
each pair is read from that robot's first two `vel_max` entries.

#### `sim` property

Returns `base_env.sim`, exposing the underlying simulator for inspection and
debugging. The simulator can be replaced by a seeded reset; read this property
again after each reset rather than retaining an old simulator reference.

#### `_ensure_native_lidars()`

For every robot, retains an existing compatible LiDAR or creates and attaches
an `irsim.world.sensors.lidar2d.Lidar2D` with the required 180 beams, 5 m
range, and 180-degree field of view. It raises `ValueError` if an existing
sensor has incompatible type or geometry, and refreshes the sensor reading.

#### `_positions(sim)`

Returns the XY positions of all robots as a `float64` array with shape
`(N, 2)`. This is used to estimate world-frame velocities by finite
differences.

#### `_make_frame()`

Builds the current single-time-step HPSTN features. It estimates robot
velocities from position differences divided by `sim.step_time`; on the first
frame after reset, the estimate is zero. It asks
`_HPSTNObservationBuilder.observations(...)` for each robot's ego, obstacle,
and neighbor features, allocates fixed-size arrays, and copies available
features into them.

#### `_copy_features(destination, features)`

Copies at most as many rows as fit in `destination`. Since destinations begin
zero-filled, short feature lists are padded with zeros and long lists are
truncated. This is how the fixed observation-space limits are enforced.

#### `_observation()`

Stacks the frames in `_history` on the history axis and returns the three
arrays under `ego`, `obstacles`, and `neighbors`. Immediately after `reset`,
the history is initialized by repeating the initial frame three times, so the
policy receives the required shape before three simulator steps have elapsed.

#### `_native_actions(actions)`

Converts each normalized policy action into IR-Sim differential-drive
commands:

1. Multiply each component by that robot's action scale.
2. Interpret the resulting two-vector in a frame aligned with the direction
   from the robot to its goal, then rotate it into world coordinates.
3. Convert that desired planar velocity into a linear speed and a wrapped
   heading error relative to the robot's current heading.
4. Convert heading error to angular velocity using `sim.step_time`.
5. Clip linear and angular values to the robot's `vel_min`/`vel_max`.

Near-zero desired velocity maps to a zero command. This function is the
boundary between the checkpoint's normalized action convention and IR-Sim's
native `(v, omega)` convention. The scale is the checkpoint's stored legacy
action scale (or, by default, the first two native `vel_max` values); after
scaling, both components are treated as goal-frame planar-velocity components.
The second component is not sent directly as angular velocity: the conversion
derives angular velocity from the desired heading error.

#### `reset(*, seed=None, options=None) -> (observation, info)`

Resets both Gymnasium and the base environment, verifies that the robot count
has not changed, validates/refreshes LiDARs, clears velocity estimation and
history, builds the initial frame, and repeats it three times. Returns the
HPSTN observation and the base environment's `info`.

#### `step(action) -> (observation, reward, terminated, truncated, info)`

Requires an action exactly matching `(N, 2)`, containing finite values in
`[-1, 1]`. Converts it using `_native_actions`, performs one base environment
step, builds and appends a feature frame, then returns the new history and the
base environment's reward and termination fields unchanged. Its default
`reward_function` is the HPSTN paper's combined collision/proximity and goal
reward, implemented in `projects/HPSTN_proj/hpstn_reward.py`: `-20` for a
robot collision, a smooth proximity penalty below `0.5` clearance, `+20` within
`0.1` of the goal, or otherwise progress weighted by the change in heading
error. Per-robot rewards are averaged for the shared team policy. Clearance
uses the center/radius values in generic observations, so it is an estimate
(polygon obstacles are represented by their reported center and radius).
Pass a custom `reward_function` to `HPSTNGymEnv` to replace this default.

#### `render()` and `close()`

`render()` forwards to the generic wrapper. `close()` closes the wrapped
IR-Sim environment. Both preserve the Gymnasium lifecycle and avoid duplicating
simulation code.

### `_HPSTNObservationBuilder`

#### `__init__(observation_radius, max_obstacles, max_neighbors)`

Creates the project-retained LO obstacle-feature calculator and RVO
neighbor-feature calculator in their `"local_goal"` modes using the supplied
range and capacities.

#### `observations(sim, world_velocities)`

Builds compatibility views for all IR-Sim robots, then, for each robot:

1. Creates its self proxy with pose, goal, estimated velocity, radius,
   maximum speed, and LiDAR data.
2. Creates proxies for the team members used as candidate neighbors.
3. Calls `LO.config_lo_info(...)` for local obstacle features.
4. Calls `RVO.config_vo_info(...)` for robot-neighbor features.
5. Converts both feature sets to arrays and constructs the ego vector.

Returns a list with one `(ego, obstacle_features, neighbor_features)` tuple
per robot.

#### `_feature_array(features)`

Returns an empty `(0, 7)` `float32` array for no features. Otherwise reshapes
the legacy feature output to rows of eight values and retains the first seven
columns expected by the HPSTN observation space.

#### `_ego_state(robot)`

Computes the ego feature vector in the frame aligned with the goal. It rotates
the current velocity into that frame, wraps heading error to `[-pi, pi]`,
computes desired speed and goal distance, and returns six `float32` entries:
`[goal-frame vx, goal-frame vy, radius, heading error, desired speed,
goal distance]`.

## 4. `src/nn/hpstn/actor_critic.py` - HPSTN Neural Policy

### Purpose and input convention

This module defines the neural encoders and the actor-critic used by HPSTN.
It does **not** run IR-Sim, collect rollouts, calculate PPO advantages, or
perform optimizer updates. Those responsibilities belong to the environment
and trainer. This file provides network construction, stochastic action
sampling, action log probabilities, value estimates, and deterministic action
inference.

The policy receives a batch of robot observation histories. Conceptually each
robot sample is a sequence of frames, and each frame contains
`[ego_state, sensor_observations, agent_observations]`. The project adapter's
`ego`/`obstacles`/`neighbors` dictionary is reorganized into this nested list
by `HPSTNCheckpoint.act(...)`.

### Module helpers

#### `mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity)`

Creates an `nn.Sequential` feed-forward network with one `Linear` per adjacent
pair in `sizes`. Hidden layers use `activation`; the final layer uses
`output_activation`. The actor and critic use this helper to construct their
MLPs.

#### `orthogonal_init(module, gain=sqrt(2))`

Walks supported linear, convolutional, recurrent, and attention modules and
initializes parameters whose names contain `"weight"` orthogonally with the
given gain; parameters named `"bias"` are zeroed. The module-level
`use_orthogonal_init` flag enables this initialization in the encoders,
actor, and critic.

### Feature encoder classes

#### `EgoStateEncoder(input_dim, output_dim, device)`

Builds a two-layer MLP for dense per-robot ego state. Each layer is followed
by `LayerNorm` and `GELU`. `forward(ego_state_batch)` returns the encoded ego
features with final width `output_dim`.

#### `RawSensorEncoder(input_dim, output_dim, device)`

Encodes a fixed raw sensor tensor with two one-dimensional convolutional
layers (32 channels each), ReLU activations, and a projection layer to
`output_dim`. The expected `input_dim` is a tuple whose first two elements are
the convolution input channel count and signal length. The constructor
computes the flattened convolution output size from kernel sizes and strides.
`forward(sensor_obs_batch)` applies the convolutions and projection to a batch
of raw sensor data.

#### `SensorEncoder(input_dim, hidden_dim, device, mode="biGRU")`

Encodes a variable-length list of sensor features with a GRU or LSTM. Supported
mode strings are `"GRU"`, `"biGRU"`, `"LSTM"`, and `"biLSTM"`. The forward
method infers the number of nonzero feature rows, packs padded sequences with
`pack_padded_sequence`, runs the recurrent network, sums the final recurrent
hidden states across directions/layers, and returns one fixed-width embedding
per batch item. Empty feature rows are represented by zeros; the code protects
the packed-sequence length from being zero.

#### `AgentEncoder(input_dim, hidden_dim, device, mode="biGRU")`

Has the same recurrent and variable-length handling as `SensorEncoder`, but
encodes features for neighboring agents. The default used by `Observer` is a
bidirectional GRU. Its `forward(agent_obs_batch)` returns one embedding per
robot sample.

#### `SpatialEncoder(ego_state_dim, sensor_obs_dim, agent_obs_dim, costmap_obs_dim, obs_hn_dim, obs_type, unit_num, device)`

Creates encoders for ego state and, depending on `obs_type`, sensor (`"s"`)
and agent (`"a"`) features. A tuple sensor dimension selects the convolutional
`RawSensorEncoder`; an integer selects the recurrent `SensorEncoder`.
`forward(ego_state_list, sensor_obs_list, agent_obs_list, costmap_obs_list)`
stacks/pads each input, encodes each available source, masks sources that
contain only zeros, computes attention weights across ego/sensor/agent
embeddings, and fuses the attended result through an MLP.

`costmap_obs_dim` and `costmap_obs_list` are accepted for interface
compatibility, but the current forward implementation does not encode a
costmap. In the current `Observer`, `unit_num` is set to one.

#### `TemporalEncoder(input_dim, hidden_dim, device)`

Builds an LSTM and a `LayerNorm` for a sequence of already-computed
per-timestep embeddings. `forward(obs_batch)` runs the LSTM, sums its final
hidden states, normalizes the result, and returns one temporally aggregated
embedding per robot.

### Observation and policy classes

#### `Observer(policy_name, ego_state_dim, sensor_obs_dim, agent_obs_dim, costmap_obs_dim, obs_hn_dim, obs_dim, obs_type, ST_type, device)`

Constructs the feature pipeline shared by the actor and critic. Lowercase
`obs_type` characters select the feature sources (`"s"` sensor and `"a"`
agents). Uppercase `ST_type` characters select spatial encoding (`"S"`) and
temporal encoding (`"T"`). With spatial mode and `policy_name == "Ours"`, it
uses `SpatialEncoder`; otherwise, requested sensor/agent features are encoded
and concatenated with ego state. A `LayerNorm(obs_dim)` normalizes the
combined embedding. Temporal mode for `"Ours"` adds `TemporalEncoder`.

#### `Observer.encoder(obs_list_list)`

Converts the nested history batch into per-component batches. With `"T"` in
`ST_type`, it encodes every frame and then reshapes the embeddings back to
`(batch, history, features)` before temporal aggregation. Without temporal
mode it uses only each history's final frame. It then performs spatial
aggregation or concatenates the requested recurrent feature encodings,
applies `LayerNorm`, and returns the embedding consumed by the actor and
critic.

#### `PPOActor(obs_dim, act_dim, hidden_sizes, observer, device)`

Creates the policy MLP, a mean-action output layer, and a trainable
per-action `log_std` parameter. The supplied `observer` converts raw nested
observations to the flat embedding. Orthogonal initialization is applied when
enabled.

#### `PPOActor.forward(obs, act=None, deterministic=False)`

Encodes observations and constructs a diagonal Gaussian `Normal` distribution
from the predicted mean and `exp(log_std)`.

- If `act` is omitted, samples using `rsample()` or selects the mean when
  `deterministic=True`, then applies `tanh` to bound actions in `[-1, 1]`.
- If `act` is provided, clamps it away from the exact bounds and applies
  `atanh` to recover the pre-squash value.
- Returns `(distribution, bounded_action, log_probability)`. The log
  probability includes the tanh change-of-variables correction, which PPO
  needs when comparing old and new policy likelihoods.

#### `PPOCritic(obs_dim, hidden_sizes, observer, device)`

Creates a value MLP ending in a single scalar output and shares the same
observation encoder supplied by the caller. Hidden layers use ReLU and the
output is linear. The final linear layer uses a unit orthogonal gain when
orthogonal initialization is enabled.

#### `PPOCritic.forward(obs)`

Encodes the observation, evaluates the value MLP, and removes the final
singleton dimension. The output is one state-value estimate per input item.

#### `PPOActorCritic(env, policy_name, ego_state_dim=6, sensor_obs_dim=7, agent_obs_dim=7, costmap_obs_dim=(1,100,100), obs_hn_dim=256, hidden_sizes=(256,256), obs_type="a", ST_type="S", device=None)`

Builds one `Observer`, one `PPOActor`, and one `PPOCritic`, both using that
observer. `env.action_space.shape[0]` defines the action dimension. In the
HPSTN runner the placeholder policy environment has action shape `(2,)`; the
actor is applied as a batch over robots, so each robot gets a two-component
action. Network configuration fields such as encoder dimensions, `obs_type`,
`ST_type`, and hidden sizes must match those saved with the checkpoint.

#### `PPOActorCritic.step(obs)`

Runs the stochastic actor and critic under `torch.no_grad()`. Returns three
NumPy arrays: actions, state values, and action log probabilities. This is the
collection interface used by a PPO trainer; it does not update model weights.

#### `PPOActorCritic.act(obs)`

Runs deterministic actor inference under `torch.no_grad()` and returns the
bounded actions as a NumPy array. It is suitable for evaluation or deployment
when stochastic exploration is not wanted.

## 5. `projects/HPSTN_proj/hpstn_runner.py` - Checkpoint and Inference

### Module constants

- `PROJECT_DIR` and `ROOT_DIR` locate the project and repository independently
  of the terminal's current directory; both are added to `sys.path` when needed.
- `WORLD_NAMES` lists the paper-world shortcuts: `world`, `world_c`,
  `world_co`, `world_r`, and `world_ro`.
- `CHECKPOINT_NAMES` lists the built-in checkpoint directories:
  `R_HPSTN`, `O_HPSTN`, and `C_HPSTN`.

### `HPSTNCheckpoint`

#### `__init__(checkpoint_name)`

Resolves a built-in checkpoint or training directory, opens its `config.yaml`,
finds `best_model.pt` or `latest_model.pt`, and creates the policy on CPU.
Action scaling is read from `config.yaml` when present. For older checkpoints
without that entry, it falls back to the training world's robot velocity
limits. It validates that the scale contains two positive finite values
(shared or per-robot), loads the `"model"` state dictionary with CPU
`map_location`, and switches the policy to evaluation mode.

The checkpoint directory must contain a configuration and compatible model
weights. The configuration is not incidental: it determines the architecture,
observation dimensions, feature limits, and action scaling required to
interpret the weights.

#### `make_env(world_name, args) -> HPSTNGymEnv`

Creates the specialized environment for the requested world using the
checkpoint's observation radius, maximum obstacle/neighbor counts, and action
scale. It also forwards rendering, maximum episode steps, arrival threshold,
and seed from the parsed argument namespace.

#### `act(observation) -> np.ndarray`

Validates that `ego` has shape `(N, HISTORY_LENGTH, 6)` and that obstacle and
neighbor arrays have matching robot/history axes. It converts each robot's
three frames into the nested tensor structure expected by
`PPOActorCritic.act`, calls deterministic inference, converts the result to
`float32`, and verifies the returned action shape `(N, 2)`.

### Module functions

#### `make_argument_parser(description, *, render_default=False)`

Creates the shared inference argument parser:

- `--checkpoint`: built-in name or checkpoint directory.
- `--world` / `--environment`: paper-world shortcut or YAML path.
- `--max-steps`: maximum inference steps.
- `--seed`: initial environment seed.
- `--render` / `--no-render`: mutually exclusive window selection.
- `--render-interval`: IR-Sim render interval.
- `--arrival-threshold`: goal-arrival distance tolerance.

`render_default` lets an entrypoint choose whether rendering is enabled when
neither rendering flag is present.

#### `create_policy(config, device) -> PPOActorCritic`

Builds the network from checkpoint configuration values. It creates a small
placeholder Gymnasium environment whose action space has dimension two,
because the shared actor produces a two-component action for each robot, and
passes the architecture fields into `PPOActorCritic`.

#### `world_path(world_name) -> Path`

Resolves one of the known shortcut names to
`environments/worlds/<name>.yaml`. Other relative paths are rooted at
the repository; absolute paths are accepted. The final path must exist or a
`FileNotFoundError` is raised.

#### `checkpoint_directory(checkpoint) -> Path`

Resolves explicit paths (including a checkpoint file, whose parent directory
is used) or a built-in checkpoint name under `output_dir/HPSTN/`. Unknown
single-component names raise `ValueError`.

#### `checkpoint_weights_path(checkpoint_dir) -> Path`

Checks for `best_model.pt` first, then `latest_model.pt`. If neither exists,
returns the expected `best_model.pt` path so the caller can produce a clear
missing-file error.

#### `run_trained_policy(args) -> None`

Loads the checkpoint, builds the HPSTN environment, performs one initial
reset, then repeatedly calls `checkpoint.act(...)` and `env.step(...)` up to
`args.max_steps` or until termination/truncation. It prints the world,
number of steps, success and collision status, device, and simulator. The
environment is always closed in `finally`.

This function performs inference only: it does not collect training rollouts,
update network weights, or save a new policy.

## File Responsibilities at a Glance

| File | Owns | Does not own |
|---|---|---|
| [`src/gymnasium_env.py`](../src/gymnasium_env.py) | Generic IR-Sim lifecycle, native action validation/conversion, generic observations, reward, termination, rendering, and closure. | HPSTN-specific neural features or policy learning. |
| [`src/gymnasium_runner.py`](../src/gymnasium_runner.py) | Reusing `IRSimAdapter` through Gymnasium and zero-action interface smoke tests. | Algorithm implementation, training, or metrics persistence. |
| [`projects/HPSTN_proj/hpstn_gym_env.py`](../projects/HPSTN_proj/hpstn_gym_env.py) | HPSTN LiDAR validation, LO/RVO feature conversion, three-frame history, normalized-action conversion. | Physics, collision simulation, or checkpoint loading. |
| [`src/nn/hpstn/actor_critic.py`](../src/nn/hpstn/actor_critic.py) | Feature encoders, stochastic/deterministic actor, critic values, and action log probabilities. | Environment stepping, PPO loss/optimization, rollout collection, or checkpoint paths. |
| [`projects/HPSTN_proj/hpstn_runner.py`](../projects/HPSTN_proj/hpstn_runner.py) | Resolving worlds/checkpoints, building the policy/environment, inference loop. | Training updates or generic scenario simulation. |

For training, the separate `HPSTNPPOTrainer` owns rollout collection, GAE,
PPO objective/optimizer updates, and checkpoint writing. Its implementation
is in [`projects/HPSTN_proj/hpstn_trainer.py`](../projects/HPSTN_proj/hpstn_trainer.py);
it is outside the five files described in this section.
