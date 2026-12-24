# Sequences of Goals (Waypoints)

Since 2026-12-23, a robot of a [HeDCA-Bench](../README.md) scenario can receive a **sequence of
goals**. It goes through them in order, and **the episode ends when every robot reaches its last
goal**. No method changed, and the scenarios with a single goal give the same results as before. No scenario of the benchmark uses waypoints yet; the test
project [`projects/waypoints`](../projects/waypoints/README.md) shows them in the warehouse of scenario 6.

## Summary

| | |
|---|---|
| How to write it | A list of goals inside another list in the `goal` of the robot ([three levels](#the-yaml-needs-three-levels)) |
| When a robot moves on | Within `--goal-tolerance` (0.2 m by default) of its current goal |
| When the episode ends | With success, when every robot is within `--goal-tolerance` of its **last** goal; otherwise as before (horizon, or the simulator is done) |
| Metrics | Measured against the last goal: arrival, success, arrival time, distance, freeze ([Metrics](../src/bench/README.md#metrics)) |
| Methods | Unchanged: at every step they receive the current goal, as they received the only one |
| Scenarios without waypoints | Unchanged, by construction |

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

## Limitations

- **Slowdowns at the waypoints.** The preferred velocity of the planners (`preferred_velocity` in
  `src/scene.py`) is limited to the distance left in 1 s, and the DRL policies were trained to
  stop at the goal, so a robot slows down at every intermediate goal; the time metrics include
  it. Differential robots also turn at each corner, since they cannot reverse. A `waypoint_radius`, larger than the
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
