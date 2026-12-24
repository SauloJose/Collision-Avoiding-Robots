# Sequences of Goals (Waypoints)

Since 2026-12-23, a robot of a [HeDCA-Bench](../README.md) scenario can receive a **sequence of
goals**. It goes through them in order, and **the episode ends when every robot reaches its last
goal**. No method changed, and the scenarios with a single goal give the same results as before
([checked](#checks)). No scenario of the benchmark uses waypoints yet.

## Summary

| | |
|---|---|
| How to write it | A list of goals inside another list in the `goal` of the robot ([three levels](#the-yaml-needs-three-levels)) |
| When a robot moves on | Within `--goal-tolerance` (0.2 m by default) of its current goal |
| When the episode ends | With success, when every robot is within `--goal-tolerance` of its **last** goal; otherwise as before (horizon, or the simulator is done) |
| Metrics | Measured against the last goal: arrival, success, arrival time, distance, freeze ([Metrics](../src/bench/README.md#metrics)) |
| Methods | Unchanged: at every step they receive the current goal, as they received the only one |
| Scenarios without waypoints | Unchanged, by construction and by a [regression check](#checks) |

## The YAML needs three levels

IR-Sim reads the `goal` of an entry as one goal per object of the entry (`number`). The sequence
of one robot is therefore the only element of a list:

```yaml
  - kinematics: {name: omni}
    name: r6
    shape: {name: circle, radius: 0.2}
    state: [2.0, 3.5, -1.5708]
    goal: [[[2.0, 1.25, 0.0], [18.0, 1.25, 0.0], [18.0, 2.0, 0.0]]]   # three goals; the last one ends
```

With two levels (`goal: [[2.0, 1.25, 0.0], [18.0, 1.25, 0.0]]`), IR-Sim takes the list as the
goals of two objects and keeps only the first one, **without a warning**. For the YAMLs of
`environments/benchmark/cenario*/`, `test_every_benchmark_yaml_is_consistent` refuses that form.
A YAML elsewhere, given to `--scenarios` as a path, is not checked.

A scenario with waypoints is a new scenario, with a name of its own (for example `WP_env6`): its
results do not compare with the ones of the scenario without them.

## How it works

At each step of an episode:

```text
controller.act()          the method decides with the current goal of each robot
env.step()
  sim.step()              IR-Sim moves the robots; it removes a goal within its own goal_threshold (0.1 m)
  advance_goals()         HeDCA-Bench removes the intermediate goals within --goal-tolerance
  success?                every robot within --goal-tolerance of its last goal
collector.record_step()   arrival, freeze, distance: against the last goal
```

1. **The queue is IR-Sim's.** IR-Sim 2.11 keeps the goals of each robot in a queue, the current
   one first, restores it at every reset, and gives the current one in `robot.goal`. The methods
   read `robot.goal` at every step (`src/scene.py`, `goal()`, for the planners; the observations,
   for the DRL methods), so they follow the sequence without any change.
2. **The benchmark moves the robot on.** After `sim.step`, `IRSimGymEnv.step` calls
   `advance_goals(robot, arrival_threshold)` for every robot (`src/scene.py`). It removes the
   intermediate goals that the robot has reached, within `arrival_threshold` (the
   `--goal-tolerance` of the run), and never the last one. The next observation and the next
   decision already see the next goal. IR-Sim still removes a goal by itself within its own
   `goal_threshold` (0.1 m), which is closer; whichever happens first, the result is the same.
   The moving obstacles are not robots: they keep only the rule of IR-Sim.
3. **The episode ends at the last goal.** The success of `IRSimGymEnv.step` requires every robot
   to be at its last goal (`goals_left(robot) <= 1`) and within the tolerance of it.
4. **The metrics use the last goal.** `MetricCollector` keeps the final goal of each robot
   (`final_goal`). A robot arrives only when no intermediate goal is left and it is within the
   tolerance of the final one (`_at_final_goal`). Until then, its distance, speed, and freeze time
   are measured; a robot stopped at an intermediate goal is frozen, like anywhere else.
5. **What stays on the current goal.** `info["goal_distances"]`, the observations, and the default
   reward use the current goal. The reward of progress jumps when a goal is removed; that matters
   only to train a policy with waypoints.

## Why the benchmark moves the robots on, and not IR-Sim

Before the change, a probe gave one robot two goals, (6, 2) and then (6, 8), in an empty
12 × 12 world with a second robot far away, for every method, 400 steps, tolerance 0.2 m:

| Method | Before the change |
|---|---|
| ORCA, NH-ORCA, S-ORCA, DWA, Heter-CA, DD-AVOCADO, Hybrid-RL | Stops about 0.2 m from the first goal; IR-Sim does not remove it (it waits for 0.1 m); the episode ends there as a success |
| RL-RVO | Gets within 0.07 m of the first goal, so IR-Sim removes it, and reaches the second |
| HPSTN | Gets within 0.2 m of the first goal after 19.9 s; the episode ends there as a success |

In every case, the metrics gave the time of the first goal as the arrival time. There were two
thresholds: IR-Sim removes a goal at 0.1 m, while the benchmark, and DWA, RL-RVO, and Hybrid-RL,
which return a zero command inside it, consider a goal reached at `--goal-tolerance`.

Two ways to use one threshold:

- **Setting the `goal_threshold` of IR-Sim to the tolerance.** It is one line, but IR-Sim also
  uses the same flag in `sim.done()`, which ends the episode when every robot has arrived or was
  stopped by a collision (`collision_mode: stop`, the default). With 0.2 m, an episode with
  collisions could end earlier, and the freeze times would change, in the scenarios without
  waypoints too.
- **The benchmark removes the intermediate goals (chosen).** IR-Sim keeps 0.1 m at the last goal,
  as before. A robot with a single goal never has a goal removed, so the scenarios without
  waypoints do not change by construction.

## What changed in the code

| File | Change |
|---|---|
| [`src/scene.py`](../src/scene.py) | `final_goal`, `goals_left`, and `advance_goals`. They are the only code that reads the queue of IR-Sim (`robot._goal`, which has no public accessor) |
| [`src/gymnasium_env.py`](../src/gymnasium_env.py) | `IRSimGymEnv.step`: `advance_goals` after `sim.step`; success only at the last goal |
| [`src/bench/metrics.py`](../src/bench/metrics.py) | `MetricCollector`: the final goals; arrival and freeze through `_at_final_goal` |
| [`src/bench/test_benchmark.py`](../src/bench/test_benchmark.py) | Two tests and the check of the YAML form (below) |

The methods, the controllers, `src/bench/benchmark.py`, and `conf/` did not change.

## Checks

- **Unit tests** (`src.bench.test_benchmark`):
  - `test_a_sequence_of_goals_needs_three_levels_in_the_yaml`: the three-level form keeps both
    goals after every reset, with start jitter; the two-level form keeps only one. It fails if a
    new version of IR-Sim changes either, or renames `robot._goal`.
  - `test_the_episode_ends_only_at_the_last_goal`: with ORCA and with DWA (which stops inside the
    tolerance), the robot moves on within 0.2 m of the first goal without ending the episode,
    the episode ends with success at the last goal, and the arrival time is the one of the last.
  - `test_every_benchmark_yaml_is_consistent`: refuses a `goal` with two levels and checks the
    overlaps with the last goal of each robot.
- **Regression**: ORCA, DWA, Hybrid-RL, and HPSTN in `COR_env1`, `env6`, and `PICK_env6_medium`,
  2 episodes each, before and after the change. In the CSVs of the 24 episodes, every value but
  the name of the configuration file is the same (792 values; decision times excluded).
- **The probe, after the change** (every method moves on within 0.2 m of the first goal):

| Method | Moves on to the second goal (s) | Arrives at the last goal (s) |
|---|---|---|
| ORCA | 3.6 | 8.6 |
| NH-ORCA | 3.7 | 27.1 |
| S-ORCA | 4.4 | 11.3 |
| DWA | 4.9 | 11.1 |
| Heter-CA | 3.4 | 8.9 |
| DD-AVOCADO | 3.7 | 12.5 |
| RL-RVO | 2.7 | 7.1 |
| Hybrid-RL | 4.1 | 10.9 |
| HPSTN | 19.9 | does not arrive in 40 s |

HPSTN is slow in this world before the first goal too (19.9 s for 4 m), so the probe does not
say whether the second goal makes it worse.

## Limitations

- **Slowdowns at the waypoints.** The preferred velocity of the planners (`preferred_velocity` in
  `src/scene.py`) is limited to the distance left in 1 s, and the DRL policies were trained to
  stop at the goal, so a robot slows down at every intermediate goal; the time metrics include
  it. Differential robots also turn at each corner, since they cannot reverse (NH-ORCA takes
  23 s from the first goal to the second in the probe). A `waypoint_radius`, larger than the
  tolerance and only for the intermediate goals, would reduce this; it is not implemented,
  because it would be a rule of the benchmark that no article defines.
- **No progress metric.** A robot that does not arrive is just "not arrived"; how many goals it
  reached is not reported.
- **Seeds.** A scenario with waypoints gets seeds of its own. To pair `WP_env6` with `env6` (same
  start displacements, same moving obstacles), `_scenario_first_seed` in
  `src/bench/benchmark.py` must remove `WP_` from the name, as it already removes `_G_` and the
  noise suffix: one line.
- **The waypoints are written by hand** in the YAML, the same for every method. The benchmark has
  no global planner, and none of its methods has one.

## Scenario 6 with waypoints

### Why `env6` depends on its layout

The straight line from each start to its goal, against the static obstacles of `env6`. The
clearance is the distance from the line to the nearest obstacle minus the radius of the circle
that covers the robot.

| Robot | Kinematics, shape | Line (m) | Clearance (m) | Line crosses |
|---|---|---|---|---|
| r0 | omni, circle | 14.7 | 0.60 | — |
| r1 | omni, rectangle | 8.6 | — | the shelf at (10, 15.5) |
| r2 | diff, circle | 10.5 | 0.04 | — (passes 4 cm above the shelf at (4.5, 15.5)) |
| r3 | diff, rectangle | 16.3 | — | the shelves at (10, 15.5) and (15.5, 15.5) |
| r4 | diff, rectangle | 13.2 | — | the shelf at (10, 15.5) |
| r5 | diff, circle | 9.6 | — | the shelf at (15.5, 15.5) |
| r6 | omni, circle | 16.1 | — | the three bottom shelves |
| r7 | omni, rectangle | 17.0 | — | the shelves at (10, 15.5) and (15.5, 5.0) |

No method of the benchmark plans a path. Each one steers toward its goal (the planners through
the preferred velocity, the DRL methods through the goal in the observation) and deviates only to
avoid a collision. A shelf of 5 m across the line is a local minimum that none of them was
designed to leave.

The runs of 2026-12-02 (the `env6` of that day, 50 s per episode) give an indication only, since
there are few episodes:

| Method | Episodes | Robots that did not arrive |
|---|---|---|
| ORCA | 1 | r6 (stopped for 45 s) |
| RVO | 1 | none |
| NH-ORCA | 1 | r3, r7 |
| AVOCADO | 10 | r2 and r6 in 10 of 10; r0 in 7 of 10 |

Most of these robots have a line that crosses a shelf (r3, r6, r7) or grazes one (r2). However,
not every such robot fails (ORCA and RVO slide around a single shelf), and r0, whose line is
free, fails in AVOCADO. The layout explains part of the failures of `env6`, not all of them; a
run with more episodes and the cause of each failure would measure that part.

The four `_medium` layouts of 2026-12-23 avoid the question by construction: every line is free
(see [scenario 6](../environments/README.md#scenario-6-warehouse-layouts)). In two episodes of
ORCA and NH-ORCA on each of them, the robots failed by colliding with moving obstacles or by
freezing; one contact with a rack (ORCA, `AISLE_env6_medium`) was the only static collision.

### What waypoints would change

For:

- **Isolation.** With a route along the aisles, a failure in `env6` would come from the
  interactions (robots, moving obstacles, noise), which are the factors HeDCA-Bench isolates, and
  not from the lack of a global planner, which no method of the benchmark has and none of their
  articles claims.
- **Realism.** In a warehouse, collision avoidance runs under a route from a fleet manager or a
  global planner; waypoints are the interface between the two. The methods remain local planners,
  and nothing in them changes.
- **Fairness.** The waypoints are in the YAML and are the same for every method; no method plans
  them.
- **Fidelity to the authors.** Each method still receives one goal at a time, as in its article.

Against:

- **Slowdowns.** Every robot slows down at each waypoint, and the time metrics include it
  ([Limitations](#limitations)).
- **Comparability.** The results of `env6` measured so far do not apply to `env6` with waypoints,
  so it must be a new scenario.
- **The route itself.** The waypoints are a design choice that must be justified (for example, the
  shortest route along the centers of the aisles).

### Next steps

1. Done on 2026-12-23: the four `_medium` layouts, with free straight lines, keep scenario 6
   usable without waypoints; the benchmark accepts sequences of goals.
2. `WP_env6`: the same as `env6`, with waypoints by hand at the centers of the aisles (at most
   three per robot), and the line of `_scenario_first_seed` that pairs it with `env6`. The
   difference between the two measures what a global route changes. The example of
   [the YAML](#the-yaml-needs-three-levels) is r6 of `env6`, whose line crosses the three bottom
   shelves, through the free bottom aisle (y < 2.5).
