# Research Hypotheses: Evidence and Verification

What the benchmark already says about each hypothesis of the research, what prevents it from being tested
today, and the experiments that would verify it. The explanation of each method is in
[`expected-behavior.md`](expected-behavior.md), which also defines the levels of evidence used here:
**Isolated**, **By construction**, **Observed**, and **Hypothesis**. All the tables and the charts are in
[`results-analysis.md`](results-analysis.md). Unless another number of episodes is given, the numbers are the ones of the run of 10
episodes per method and scenario analyzed there (2026-11-30).

- [The Hypotheses](#the-hypotheses)
- [Summary](#summary)
- [Threats to Validity](#threats-to-validity)
- [H1: heterogeneity of the fleet](#h1-heterogeneity-of-the-fleet)
- [H2: moving obstacles that do not communicate](#h2-moving-obstacles-that-do-not-communicate)
- [H3: dynamic priority based on the heterogeneity](#h3-dynamic-priority-based-on-the-heterogeneity)
- [H4: sensor uncertainty and robustness](#h4-sensor-uncertainty-and-robustness)
- [Explanations Still to Be Verified](#explanations-still-to-be-verified)
- [Suggested Order](#suggested-order)

Pairs are individual success (SI) / episode success (SR), in %. `CC` are collisions, `CC_dyn` the ones with
moving obstacles, and `VC` kinematic violations, per episode or in % of the decisions.

## The Hypotheses

| | Claim | Compared with | Scenarios |
|---|---|---|---|
| **H1** | Representing the geometry and the kinematic constraints of each platform reduces collisions and violations | A simplified homogeneous model | S1, S6 |
| **H2** | Classifying the agents that do not communicate and estimating their motion from successive LiDAR scans reduces collisions | Instantaneous occupancy only | S2, S6 |
| **H3** | Updating the right of way at each conflict, weighing geometry, kinematics, and maneuverability, reduces deadlocks in bottlenecks and crossings without more collisions. *Refuted if the deadlocks do not decrease or the collisions increase* | No such priority | S3, S4, S6 |
| **H4** | Adaptive margins, proportional to the estimated uncertainty, reduce collisions under noise | Deterministic point estimates | S5, S6 |

None of the 12 methods of the benchmark implements the mechanism of H1 (shape of each robot), H2 (motion
from the LiDAR), H3 (priority), or H4 (adaptive margin). **The benchmark can motivate the hypotheses and
show that they can be tested; it cannot confirm them.** Comparing methods of different authors mixes the
mechanism with everything else that differs between them.

## Summary

| | What the data already supports | What prevents the test today | First experiment |
|---|---|---|---|
| **H1** | In S4, with the same seeds, changing only the shape of half of the robots takes 17 to 46 points of SI from six methods, without a measurable increase of the collisions | S1 changes the fleet, not the representation; `CC` and `VC` are already zero, so the gain has to appear in SI and SR | Same planner and fleet, with the radius of each robot, a common small one, and a common large one |
| **H2** | Heter-CA and DWA, which take moving obstacles as still, collide with them in 6 and 7 of 10 episodes (13 of 20 in both with more episodes); ORCA, AVOCADO, S-ORCA, and DD-AVOCADO, which receive the true velocity, in 0 of 10 | No method estimates motion from the LiDAR; only one speed (0.2 m/s) | Same planner with the true velocity, zero, and a delayed and noisy estimate |
| **H3** | In the mixed S4 half of the blocked robots are in the door (NH-ORCA 68 of 134, DD-AVOCADO 65 of 115); in the homogeneous one NH-ORCA has 1 of 38 there (20 episodes) | S3 has no deadlock, and the mixed corridor only in S-ORCA and Heter-CA; the mixed S4 has one factor of heterogeneity (geometry); FI is not a deadlock rate | Real deadlocks from the results, and a priority tested in the mixed S4 |
| **H4** | From no noise to `_high`, with the same seeds: ORCA, AVOCADO, and NH-ORCA lose 39 to 44 points of SI and collide 2.3 to 2.8 times per episode | A fixed margin of 0.1 m already eliminates the collisions in S5, so an adaptive one cannot win there in `CC` | Price of the margin in narrow spaces, and noise in S4 |

## Threats to Validity

They affect the conclusions, whatever the proposed method is. The effort column: *none* (only
post-processing), *config* (YAML, command line, or `controller_options`), *code* (a small change).

| # | Problem | Evidence | Correction | Effort |
|---|---|---|---|---|
| **T1** | **FI does not measure deadlocks.** It counts episodes with a robot stopped for 2 s, which includes robots that stopped after colliding and robots that waited and arrived | Table below | Real deadlock: a robot that neither arrived nor collided (`arrival_time` null and `collisions_total` 0 in the JSON) | none |
| **T2** | **H3 needs heterogeneity, and S3 and S4 are homogeneous** (8 and 10 equal circles). `COR_env1`, the heterogeneous corridor, is at the ceiling for four of the five planners of the ORCA family. **Partly solved** on 2026-11-30: `H_G_env4` and `NH_G_env4` (mixed geometry, same kinematics) | ORCA, AVOCADO, NH-ORCA, and DD-AVOCADO have 100 / 100 in `COR_env1` and in S3; S-ORCA has 91.2 / 40.0 in `COR_env1`; in the mixed S4, 0 to 10% of SR for ORCA, S-ORCA, NH-ORCA, and DD-AVOCADO | Mixed kinematics in S4, if the priority uses it | config |
| **T3** | S1 changes the **fleet** (S1a, S1b, S1c); H1 is about the **representation** of the same fleet | By construction | Representation as a factor of the planner (E1.1) | code |
| **T4** | `VC` of the robots with the onboard converter is measured in the kinematics of the method, not of the platform | Saturation of the converter in S1b, S1c, and the mixed corridor: 4.3 to 14.5% (ORCA; 4.0 to 12.4% with 100 episodes), with `VC` 0.0 | Use `adapter_saturation_rate` as the violation of those robots | none |
| **T5** | S6 only exists as `env6.yaml`, without noise levels. **Partly solved** on 2026-12-02: it is in the default lists (`--environment 6`), and three of its five moving obstacles ignore the robots (`target_roles: obstacle`); before, all of them avoided the robots | By construction | `env6_low`, `_medium`, `_high` | config |
| **T6** | The noise is Gaussian without truncation, only in the position of the others (the velocity derives from it), without orientation noise and with exact static obstacles. The levels of the LiDAR (0.01, 0.05, 0.15 m) and of the communication (0.02, 0.05, 0.10 m) were not calibrated with each other | By construction | Declare it, or change the model before the final runs | none / code |
| **T7** | Mean time and makespan count 50 s for who does not arrive, so they repeat the success | By construction | Also report them only in the episodes in which both compared methods succeed | none |
| **T8** | Number of episodes. With 80% of power and 5% of significance, per arm: 31 to detect 60 → 90%, 93 for 50 → 70%, 199 for 80 → 90%, and 387 for 50 → 60%. The 95% interval of a rate of 50% has ±17 points with 30 episodes and ±10 with 100 | Computed | At least 100 episodes, and the minimum relevant effect defined before | none |
| **T9** | The seeds derive from the name of the scenario: they are paired between methods in the same YAML and between noise levels, but **not** between `H_` and `NH_`, S1a, S1b, and S1c, or with and without `NO_`. AVOCADO and DD-AVOCADO have unseeded noise, of small effect: between two runs, the outcome was the same in 250 and 234 of 250 episodes. A repetition with the same seed is not a new sample | By construction; the last part **Observed** | Unpaired tests in those comparisons | none |
| **T10** | A robot that collides stops and becomes an obstacle (`collision_mode: stop` of IR-Sim), so one collision can cause deadlocks in the others | By construction | Separate the episodes without collisions when analyzing deadlocks | none |

What the frozen episodes (FI) are made of, in the 25 scenarios (2026-11-30):

| Method | FI | Arrived, all of them | Unfinished robots | Only robots that had collided |
|---|---|---|---|---|
| VO † | 50 of 175 | 0% | 26% | 74% |
| RVO † | 42 of 175 | 0% | 12% | 88% |
| ORCA | 25 of 250 | 0% | 48% | 52% |
| AVOCADO | 15 of 250 | 0% | 7% | 93% |
| S-ORCA | 110 of 250 | 41% | 59% | 0% |
| NH-ORCA | 58 of 250 | 34% | 48% | 17% |
| DD-AVOCADO | 111 of 250 | 57% | 43% | 0% |
| DWA | 147 of 250 | 0% | 86% | 14% |
| Heter-CA | 241 of 250 | 2% | 95% | 2% |
| RL-RVO † | 114 of 175 | 2% | 62% | 36% |
| HPSTN | 113 of 250 | 50% | 29% | 20% |
| Hybrid-RL | 210 of 250 | 55% | 27% | 18% |

†: earlier data, with 5 episodes per scenario. *Unfinished*: at least one robot neither arrived nor collided. It is still more than a
deadlock, because it includes robots that are moving when the time ends. A stricter metric, the condition C9 of the text evaluated at the end of the episode and without
collision, was proposed and is **not implemented yet**.

For H3 this is decisive. A priority makes robots **wait**, which increases FI even when it eliminates the
deadlocks: the hypothesis could be refuted by the metric. DD-AVOCADO, Hybrid-RL, and HPSTN, in which 57, 55, and 50% of the frozen
episodes are successes, show how far the two can be.

## H1: heterogeneity of the fleet

**What the data says** ([tables](results-analysis.md#h1-heterogeneity-of-the-fleet)).

1. **Isolated** (paired seeds, only the shape of five of the ten robots changes): from S4 to the mixed S4, SI falls 46.0 points in
   NH-ORCA [24.0, 67.0], 33.0 in DD-AVOCADO [16.0, 49.0], 29.0 in HPSTN [2.0, 57.0], 21.0 in S-ORCA [9.0, 33.0], 17.0 in ORCA
   [11.0, 23.0], and 17.0 in Heter-CA [4.0, 29.0]. In these six, no change of the collisions can be told from zero. AVOCADO (1.0),
   Hybrid-RL, and DWA do not fall. With 20 episodes the falls are similar: 47.0 in NH-ORCA, 34.5 in DD-AVOCADO, 17.0 in S-ORCA, and
   15.0 in ORCA and Heter-CA.
2. **Isolated** (the fleet changes): in S1, what costs to S-ORCA, NH-ORCA, and DD-AVOCADO is the *geometry*, not the kinematics.
   DD-AVOCADO, free circle: 100 / 100 homogeneous, 46.4 / 40.0 with rectangles, 100 / 100 with mixed kinematics, and 47.1 / 40.0 with
   both. S-ORCA, among obstacles: 98.6 / 80.0, 66.4 / 0.0, 100 / 100, and 57.1 / 0.0.
3. **Observed**: the cost is in the arrival. S-ORCA, NH-ORCA, and DD-AVOCADO have no collision in all of S1 (NH-ORCA, at most 0.04 per
   episode with 100 episodes). The planners see the rectangle (0.65 by 0.4 m) as a disc of 0.38 m, which is safe and occupies 1.8
   times the area.
4. **Observed**: HPSTN is the exception, and the only case of H1 as *collision*: in the free circle, 0 of 10 episodes homogeneous and 4 of
   10 with both factors (p = 0.09; with the 100 episodes of the homogeneous one, 4 of 100 and p = 0.002). It comes with the
   kinematics, not with the geometry (0 of 10, and 0 of 100).
5. **Observed**: in the mixed scenarios, the holonomic methods ask the differential robots for commands that have to be reduced: 4.3
   to 14.5% of the conversions with ORCA and 5.5 to 10.0% with AVOCADO. The differential methods, 0.0%.
6. **By construction** and **Observed**: S-ORCA assumes a robot that reverses, and is the only one with violations (5.2% of the
   decisions). A kinematic model that is not the one of the platform produces `VC`.

**Consequence for H1.** As stated, it predicts fewer collisions and violations, and both are already at the
floor when each robot is a circumscribed disc. The gain of the exact shape is likely to appear in SI, SR, and
real deadlocks. Collisions only appear if the homogeneous model *underestimates* the robots. Two
decisions are needed before testing: which homogeneous model it is compared with (a common small radius, a
common large one, or both), and whether SI and SR are part of the criterion.

| Experiment | Design | If H1 holds | If it does not | Effort |
|---|---|---|---|---|
| **E1.1** Representation | Same planner (ORCA, NH-ORCA, DD-AVOCADO) and fleet (`NO_env1`, `env1`, `COR_env1`), with three radii: individual, all 0.20 m, all 0.38 m | All 0.20: more `CC`. All 0.38: more real deadlocks. Individual: neither | The three are equal within the minimum effect | code (radii of the adapter) |
| **E1.2** Kinematics | Differential team: AVOCADO with the converter against DD-AVOCADO **with the same margin** (0.1 m in both). Without equal margins the test is confounded ([H4](#h4-sensor-uncertainty-and-robustness)) | DD-AVOCADO: lower saturation and `CC` | Equal | code (converter outside the mixed YAMLs) |
| **E1.3** Exact shape | The proposed method with and without the polygon of each robot | Higher SI and SR, `CC` not higher | No gain over the disc | proposed method |

## H2: moving obstacles that do not communicate

S2 was redesigned on 2026-11-30: closed cross with two equal corridors (22 m by 5 m), six robots that go from one end to the other,
and four moving obstacles, of which two avoid the robots and two ignore them (they only avoid the other obstacles). **Verified**,
with each kind alone and before any contact: the trajectories of the first kind change because of the robots in 30 of 30 cases, and
the ones of the second in 0 of 30. Before that, the four obstacles avoided the robots, so S2 did not have the non-cooperative agents
of the hypothesis.

**What the data says** (10 episodes; true velocities, no noise):

| Method | What it knows about the moving obstacles | Without them | With them | `CC_dyn` per episode | Episodes with it |
|---|---|---|---|---|---|
| ORCA, AVOCADO, DD-AVOCADO | Position and velocity | 100 / 100 | 100 / 100 | 0.00 | 0 of 10 |
| S-ORCA | Same | 96.7 / 90.0 | 98.3 / 90.0 | 0.00 | 0 of 10 |
| NH-ORCA | Same | 100 / 100 | 98.3 / 90.0 | 0.10 | 1 of 10 |
| Hybrid-RL | LiDAR (three scans) | 86.7 / 60.0 | 95.0 / 80.0 | 0.10 | 1 of 10 |
| Heter-CA | LiDAR (one scan), taken as still | 91.7 / 70.0 | 58.3 / 0.0 | 0.80 | 6 of 10 |
| DWA | Taken as still | 0.0 / 0.0 | 31.7 / 0.0 | 0.90 | 7 of 10 |
| HPSTN | LiDAR (three scans) | 33.3 / 0.0 | 35.0 / 0.0 | 0.00 | does not cross the scenario ([dead ends](expected-behavior.md#9-dead-ends)) |
| VO † | Position and velocity | 96.7 / 90.0 | 100 / 100 | 0.00 | 0 of 20 |
| RL-RVO † | Same, but trained without obstacles | 96.7 / 90.0 | 46.7 / 10.0 | 0.25 | 4 of 20 |
| RVO † | Same | 0.0 / 0.0 | 0.0 / 0.0 | 0.00 | does not cross the scenario |

†: earlier data, with 20 episodes.

1. **Observed**: the two methods that take them as still are the two that collide the most with them. Heter-CA is the cleaner one: it
   does well without them, and 6 of 10 against 0 of 10 has p = 0.011 (13 of 20 against 0 of 20, p = 1.3e-5). It is consistent with H2
   and does not prove it: the methods differ in everything else.
2. **Observed**: Hybrid-RL, with successive scans and no velocity, has 1 of 10 here and 4 of 20 with more episodes (p = 0.11 against 0
   of 20): undecided.
3. **By construction**: with the velocity filter of the benchmark, a robot that stops is still seen at half of its
   speed after 0.2 s. It is a ready-made naive estimator to compare with.

**Consequence for H2.** The obstacles move at 0.2 m/s, 7.5 times slower than the robots. Within the horizon of
1 s they move 0.2 m, so position only may be almost enough: the effect has to be looked for at several speeds.

| Experiment | Design | If H2 holds | If it does not | Effort |
|---|---|---|---|---|
| **E2.1** Bound of the gain | Same planner (ORCA, DD-AVOCADO), with the velocity of the moving obstacles: true, zero, and perceived (the filter above) | `CC_dyn`: zero > perceived ≥ true | If true ≈ zero, **no estimator can help in this S2**: change the scenario before building one | code (one line in the adapter) |
| **E2.2** Speed | E2.1 with obstacles at 0.2, 0.5, 1.0, and 1.5 m/s | The gain grows with the speed | No relation | config |
| **E2.3** Kind of obstacle | `CC_dyn` separated between the two that avoid the robots and the two that ignore them | Larger gain in the ones that ignore | Equal gain: it is not the cooperation | code (log of the obstacle) |
| **E2.4** Estimator from the LiDAR | The proposed observer (LDO or DATMO) against zero and true; `RMSE_v` and classification error | Between zero and true, near true | Equal to zero | proposed method |

## H3: dynamic priority based on the heterogeneity

**What the data says.**

1. **Observed**: episodes with unfinished robots in S4 and in the mixed S4: AVOCADO 0 and 10%, ORCA 30 and 90%, NH-ORCA 70 and 100%,
   DD-AVOCADO 80 and 100%, HPSTN 50 and 70%, and S-ORCA, Hybrid-RL, Heter-CA, and DWA 100 and 100%. Samples of the episode success
   vary a lot: DD-AVOCADO has 20% in 10 and in 20 episodes of S4, and 11% in 100.
2. **Observed** (20 episodes, the positions are not saved by the benchmark), and it decides what H3 can solve: there are **two kinds of deadlock** in S4. *Against the wall*: the robot was pushed
   away from the door and aims at a goal behind the wall; there is no conflict, and no priority solves it. *In the door*: robots block
   each other, the conflict of H3. In the homogeneous S4, the unfinished robots in the door are 0 of 8 (ORCA), 1 of 38 (NH-ORCA), and
   15 of 46 (DD-AVOCADO); in the mixed one, 0 of 36, **68 of 134**, and **65 of 115**. The heterogeneity creates the conflict.
3. **Isolated** (2026-11-29): the angular bias, a fixed rule that breaks the symmetry without any priority, takes
   ORCA from 93.8 / 80.8 to 96.7 / 84.2 and AVOCADO from 86.7 / 65.0 to 89.5 / 72.5 in the 24 scenarios. So "without
   priority" has to be without this bias, or the baseline already has the effect of part of the treatment.
4. **Observed**: S3 and `COR_env1` do not discriminate ORCA, AVOCADO, NH-ORCA, and DD-AVOCADO, which have 100 / 100 in both. They
   differ in time (S3: makespan of 4.5 s in ORCA and 14.6 s in DD-AVOCADO). S-ORCA is the exception: 100 / 100 in S3 and 91.2 / 40.0 in
   `COR_env1`, with unfinished robots in 60% of the episodes and no collision.

**Consequence for H3.** The baselines in which it can be verified are the ones that lock *in the door*
(DD-AVOCADO and NH-ORCA, **in the mixed S4**), not the ones that go against the wall (ORCA, Hybrid-RL). With the current FI and the
homogeneous S4, the refutation criterion could be met for reasons that have nothing to do with the priority.

| Experiment | Design | If H3 holds | If it does not | Effort |
|---|---|---|---|---|
| **E3.1** Metric | Real deadlocks (T1), separated between *in the door* and *against the wall* by the final position | | | none (position: code) |
| **E3.2** Mixed S4 | `H_G_env4` and `NH_G_env4` (mixed geometry) already exist. Add mixed kinematics (5 omni and 5 diff) if the priority weighs it | There is heterogeneity to weigh | | config |
| **E3.3** Control of the path | S4 with an intermediate goal in the door, for every method | The deadlocks against the wall disappear; the ones in the door remain, and are the ones H3 has to reduce | If all of them disappear, S4 was testing path planning | code |
| **E3.4** Priority | Same planner without the bias: none, fixed bias, **random** priority, priority by type (static), and the proposed one (by conflict) | Proposed < random and static < none | If random = proposed, what helps is breaking the symmetry, **not the heterogeneity** | proposed method |
| **E3.5** Collisions | Non-inferiority: the upper bound of the 95% interval of the difference of `CC` below a margin defined before | Below the margin | Above: H3 is refuted by its own criterion | none |

The random priority is the control that gives meaning to H3: without it, any asymmetry would look like a success
of the heterogeneity.

## H4: sensor uncertainty and robustness

**What the data says.**

1. **Isolated**: the margin is the main factor of the resistance to noise
   ([ablations](expected-behavior.md#dd-avocado)). In `_high`, 0.1 m more in the radii takes AVOCADO from 41.0 / 5.0
   to 100 / 100 and ORCA from 64.0 / 15.0 to 99.0 / 90.0; removing it from DD-AVOCADO takes it from 99.0 / 95.0 to
   34.5 / 0.0 (20 episodes).
2. **Isolated** (2026-11-29): the margin has a price. In the mean of the 24 scenarios, 0.1 m in place of the factor
   takes S-ORCA from 92.5 / 79.2 to 68.8 / 41.7 and NH-ORCA from 94.0 / 82.5 to 85.3 / 74.2.
3. **Observed**: the methods with large discs are the ones that jam in the narrow passage, more with rectangles: S-ORCA 62.0 / 0.0
   in S4 and 41.0 / 0.0 in the mixed one, DD-AVOCADO 72.0 / 20.0 (77.7 / 11.0 with 100 episodes) and 39.0 / 0.0. Both have 100 / 100 in
   S5 with `_high` noise: they are the best methods there and among the worst here. The comparison mixes holonomic and differential
   methods (ORCA and AVOCADO pass the passage better and are holonomic), so the margin is not the only difference.
4. **By construction**: the velocity also has uncertainty, 3.25 times the one of the position (0.325 m/s in `_high`),
   with a delay of about 0.2 s. A margin only for the position ignores it.
5. DD-AVOCADO and S-ORCA are **not** examples of H4: their margins are fixed and were made for the kinematics.

**Consequence for H4.** Compared with point estimates, almost any margin wins, and the result is trivial. Compared
with a fixed margin of the worst case, an adaptive one **cannot win in `CC` in S5**, where the fixed one is already
near 100 / 100. Its gain has to be in what the fixed one pays: real deadlocks, time, and narrow spaces. The argument
of the research becomes: *a fixed margin buys safety at the cost of vivacity (2 and 3), and an adaptive one
pays only when there is uncertainty*.

| Experiment | Design | If H4 holds | If it does not | Effort |
|---|---|---|---|---|
| **E4.1** Dose and response | Fixed margins of 0, 0.02, 0.05, 0.10, and 0.15 m in S5, in the four levels (`radius_factor`) | Each level needs a different margin: there is something to adapt to | One margin is the best in all the levels | config |
| **E4.2** Price of the margin | The same margins, without noise, in S2, S3, and S4 | Real deadlocks and time grow with the margin | No price: a fixed margin is enough | config |
| **E4.3** Noise in narrow spaces | S4 with `--perception-pos-std 0.02`, `0.05`, and `0.10` | No fixed margin is good in both ends | | config |
| **E4.4** Adaptive margin | Nominal, best fixed, and adaptive. The best fixed is chosen in other seeds | `CC` not higher than the fixed one, **and** fewer real deadlocks or less time | Equal to the fixed one | proposed method |
| **E4.5** Position or velocity | Noise only in the position and only in the velocity | Tells what the margin has to estimate | | code |

E4.3 is the scenario in which the hypothesis is worth something, and today it does not exist in the table of
scenarios (S5 is open and S4 has no noise). E4.1 to E4.3 need no new code.

## Explanations Still to Be Verified

The explanations marked **Hypothesis** in [`expected-behavior.md`](expected-behavior.md), and how to test each one.
Confirmed, they become arguments; until then, they should not be stated as causes.

| Explanation | Test | Confirms if | Effort |
|---|---|---|---|
| AVOCADO: the long static horizon hurts because the static half-planes take room from the ones of the robots | Sweep `time_horizon_obst` in `NO_H_R10_env0`, without obstacles, with `--perception-pos-std 0.1` | The effect of the horizon disappears without static obstacles | config |
| RVO: position or velocity noise | E4.5 with RVO, and `n_samples` 250 and 1000 | The loss follows one of them, or decreases with more samples | code |
| S-ORCA: stops because of the size of the disc | `D_scale` 1.0, 0.75, and 0.5 in `NH_env1` and `NH_env4` | Fewer real deadlocks with smaller discs | config |
| NH-ORCA: the obstacles break the ring in the center | `NH_R8_env0` with only the central obstacle, and `base_bias` 0.1 without obstacles | Both solve the deadlocks of the free circle | config |
| DD-AVOCADO: the discs jam in crowds | `error_max` 0.10, 0.07, and 0.05 in `NO_NH_env1`, with `P_AHV` fixed. In favor: the fleet with circles has 100 and the one with rectangles 46% | SI grows as the disc decreases | code |
| DD-AVOCADO: more noise breaks the deadlocks of `_low` | `NH_env5` with `--perception-pos-std` 0, 0.01, 0.02, 0.05, and 100 episodes | Real deadlocks decrease with the noise | config |
| DWA: the obstacles make the robots wait instead of meeting | Starts of the robots delayed by 2 s from each other, without obstacles | Similar success to the one with obstacles | code |
| HPSTN: what it observes explains its success | The same policy with the LiDAR or the neighbors hidden | The success falls when one is hidden | code |
| HPSTN: the radius of 0.3 m explains the collisions with the walls | S4 of 10 m with robots of 0.20, 0.25, and 0.30 m, same arena | Static collisions grow with the radius | config |
| Hybrid-RL: the LiDAR noise breaks symmetries | `NH_env5` without noise and `--start-jitter` 0.05, 0.15, and 0.30 | The success without noise reaches the one with noise | config |
| S2: the dead end hurts because of the range of the LiDAR and of the penalty of RVO | Free cross with walls at 2, 3, 4, 5, and 6 m from the goals, 100 episodes | HPSTN recovers beyond 5 m. Measured with 5: 33, 33, 67, 93, and 97% of SI; RVO 0, 0, 27, 40, and 97% | config |

## Suggested Order

1. **Without any run**: deadlocks (T1, E3.1), violations of the converted robots (T4), and times only where
   both succeed (T7), from the JSON files.
2. **Configuration only**: E4.1, E4.2, and E4.3, then E2.2. They show that the factors of H4 and H2 have an effect to be
   explored, before building anything.
3. **Small changes**: E1.1 (radii) and E2.1 (velocity). Each one can show that a hypothesis cannot be verified in
   the current scenario, which is worth knowing early.
4. **New YAMLs**: mixed kinematics in S4 (E3.2), if needed, and the levels of S6 (T5), when the tests of S6 are decided.
5. **Proposed method**: E1.3, E2.4, E3.4, and E4.4, with the minimum relevant effect and the number of episodes fixed
   before.
