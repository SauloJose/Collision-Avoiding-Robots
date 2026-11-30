# Analysis of the Results

Seven methods (ORCA, AVOCADO, NH-ORCA, DD-AVOCADO, HPSTN, Hybrid-RL, and Heter-CA) in the 25 scenarios of the benchmark,
read from the point of view of the hypotheses H1 to H4: **do the problems they address exist, and in which methods?**

- [What was measured](#what-was-measured)
- [The answer in one page](#the-answer-in-one-page)
- [Overview](#overview)
- [H1: heterogeneity of the fleet](#h1-heterogeneity-of-the-fleet)
- [H2: moving obstacles that do not communicate](#h2-moving-obstacles-that-do-not-communicate)
- [H3: deadlocks](#h3-deadlocks)
- [H4: uncertainty](#h4-uncertainty)
- [Calculation time](#calculation-time)
- [Suggested charts](#suggested-charts)
- [Problems and methods](#problems-and-methods)
- [How to state it, and what not to state](#how-to-state-it-and-what-not-to-state)

Related: [why each method behaves this way](expected-behavior.md), [threats and experiments](hypotheses.md),
[heterogeneity and noise in the code](heterogeneity-and-noise.md).

## What was measured

**8500 episodes**, at least 10 per method and scenario (2026-11-30, current code and scenarios). The episodes that were already
valid were reused, and only the missing ones were run.

| Method | Episodes per scenario | Source |
|---|---|---|
| ORCA, NH-ORCA, Hybrid-RL | 100 (20 in S2, S4, and mixed S4; 10 in S2 without obstacles) | Runs of 100 episodes of 2026-11-29 and 30, and new ones in the scenarios that changed |
| HPSTN | 100 in S0 and in two of S1, 10 in the others | The same |
| AVOCADO, DD-AVOCADO | 10 (20 in S2, S4, and mixed S4) | All with the current `time_horizon_obst` (1.5 s) |
| Heter-CA | 10 (20 in S2, S4, and mixed S4) | 5 existing and 5 completed, with the following seeds |

The 100-episode runs were accepted only after a check: in the 21 scenarios that did not change, the first five episodes were run
again and compared. ORCA and NH-ORCA gave identical episodes in 21 of 21 scenarios, HPSTN in 10 of 10 (the ones it had), and
Hybrid-RL in 17 of 21, with one or two of the five episodes different in the other four (probably the arithmetic of the
network, which depends on the threads). The old AVOCADO and DD-AVOCADO runs were **discarded** (another `time_horizon_obst`).

Reading: **SI / SR**, in %: individual success (the robot arrived without collision) and episode success (all of them did).
Brackets are 95% intervals: Wilson for rates, bootstrap for paired differences. *Unfinished*: robots that neither arrived nor
collided. Averages over scenarios give the same weight to each scenario.

> **Deadlock metric.** The FI of the code counts any stop longer than `deadlock_time`, which is not a deadlock
> ([T1](hypotheses.md#threats-to-validity)). The proposed replacement (condition C9 at the end of the episode, without collision) is
> **not in the code yet**. Here, *unfinished* is used in all the scenarios, and *blocked* (unfinished and slower than 0.05 m/s at
> the end) in S3 and S4, as an estimate of it from the last instant. The columns of FI are only to show the difference.

## The answer in one page

| | Does the problem exist? | Best evidence | Methods in which it shows |
|---|---|---|---|
| **H1** heterogeneity | **Yes, as deadlock.** As collision, only in HPSTN | Changing only the shape of half of the robots of S4, with the same seeds: SI falls 47 points in NH-ORCA, 34.5 in DD-AVOCADO, 29 in HPSTN, and 15 in ORCA and Heter-CA, and collisions do not change | NH-ORCA, DD-AVOCADO, HPSTN, ORCA |
| **H2** moving obstacles | **Yes, in the method that takes them as still** | Heter-CA collides with a moving obstacle in 13 of 20 episodes [43, 82]; ORCA, AVOCADO, and DD-AVOCADO, which receive the true velocity, in 0 of 20 [0, 16] | Heter-CA, and in part Hybrid-RL |
| **H3** deadlocks | **Yes, in the bottleneck; no in the corridor** | Blocked episodes in the mixed S4: 100% in DD-AVOCADO, Hybrid-RL, and Heter-CA, 90% in NH-ORCA and ORCA, 15% in AVOCADO. In S3, 0% in five of the seven | DD-AVOCADO and NH-ORCA |
| **H4** uncertainty | **Yes, in the methods without margin** | From no noise to `_high`: SI falls 39 points in ORCA [34, 44], 44 in AVOCADO [35, 52], and 34 in NH-ORCA [30, 38]; DD-AVOCADO and HPSTN do not fall | ORCA, AVOCADO, NH-ORCA |

**The result that sums up the research:** no method is good at the two ends. Who resists the noise is blocked in the bottleneck,
and who passes the bottleneck does not resist the noise.

| Method | Robots | S5 with `_high` noise (SI) | Mixed S4 (SI) |
|---|---|---|---|
| AVOCADO | holonomic | 56.0 | **98.5** |
| ORCA | holonomic | 60.7 | 81.0 |
| NH-ORCA | differential | 65.1 | 33.0 |
| Heter-CA | differential | 58.0 | 13.5 |
| Hybrid-RL | differential | 90.2 | 58.0 |
| HPSTN | differential | **99.0** | 59.0 |
| DD-AVOCADO | differential | **100** | 42.5 |

It is a fact about these seven methods, not a law: the two that pass the bottleneck drive **holonomic** robots, and the three that
resist the noise drive **differential** ones, so the trade-off is confounded with the kinematics. Among the differential ones alone,
no method passes 59% in the mixed S4, whatever it does under noise. The part that was isolated is the one of the margin
([H4](#h4-uncertainty)). To separate the two, run ORCA and AVOCADO with the margin of DD-AVOCADO (`radius_factor` 1.6) in the mixed S4.

## Overview

SI / SR by type of scenario:

| Method | S0 free | S0 obstacles | S1 free | S1 obstacles | S2 without moving | S2 | S3 | S4 | Mixed S4 | All 25 |
|---|---|---|---|---|---|---|---|---|---|---|
| ORCA | 100 / 100 | 100 / 100 | 100 / 99.8 | 99.9 / 99.2 | 100 / 100 | 100 / 100 | 100 / 100 | 96.0 / 65.0 | 81.0 / 10.0 | 97.0 / 89.6 |
| AVOCADO | 100 / 100 | 100 / 100 | 100 / 100 | 99.8 / 97.5 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 98.5 / 85.0 | 97.8 / 93.4 |
| NH-ORCA | 94.3 / 93.2 | 99.1 / 93.5 | 99.9 / 99.5 | 95.5 / 71.2 | 100 / 100 | 98.3 / 90.0 | 100 / 100 | 80.0 / 25.0 | 33.0 / 0.0 | 93.0 / 80.8 |
| DD-AVOCADO | 100 / 100 | 99.0 / 92.5 | 72.9 / 70.0 | 98.8 / 85.0 | 100 / 100 | 100 / 100 | 100 / 100 | 77.0 / 20.0 | 42.5 / 0.0 | 91.7 / 81.2 |
| HPSTN | 100 / 99.8 | 99.9 / 98.8 | 96.1 / 82.0 | 94.9 / 72.2 | 33.3 / 0.0 | 35.0 / 0.0 | 98.8 / 90.0 | 88.0 / 40.0 | 59.0 / 10.0 | 91.1 / 77.6 |
| Hybrid-RL | 97.1 / 85.5 | 89.6 / 61.8 | 97.6 / 84.5 | 93.4 / 64.8 | 86.7 / 60.0 | 94.2 / 75.0 | 99.5 / 98.0 | 54.5 / 0.0 | 58.0 / 0.0 | 90.3 / 65.3 |
| Heter-CA | 59.5 / 10.0 | 37.0 / 0.0 | 63.0 / 2.5 | 45.8 / 0.0 | 91.7 / 70.0 | 59.2 / 0.0 | 22.5 / 0.0 | 28.5 / 0.0 | 13.5 / 0.0 | 49.4 / 4.8 |

How the robots end, in the mean of the 25 scenarios:

| Method | Arrived | Collided | Unfinished | Robot-robot collisions per episode | Episodes with unfinished robots | FI of the code |
|---|---|---|---|---|---|---|
| ORCA | 97.0% | 2.2% | 0.9% | 0.13 | 5.1% | 10.5% |
| AVOCADO | 97.8% | 2.2% | 0.1% | 0.14 | 1.0% | 6.0% |
| NH-ORCA | 93.0% | 1.8% | 5.2% | 0.10 | 14.2% | 23.6% |
| DD-AVOCADO | 91.7% | 0.0% | 8.3% | 0.00 | 18.8% | 41.8% |
| HPSTN | 91.1% | 1.8% | 7.1% | 0.07 | 13.4% | 44.4% |
| Hybrid-RL | 90.3% | 4.4% | 5.3% | 0.21 | 18.8% | 84.4% |
| Heter-CA | 49.4% | 4.2% | 46.4% | 0.16 | 93.2% | 96.8% |

Two families of failure: ORCA and AVOCADO fail by **collision** (under noise), DD-AVOCADO by **not finishing**, and the others by
both. A single success rate hides it. Holonomic (ORCA and AVOCADO) and differential methods drive different robots, except in the
mixed scenarios of S1: compare them inside each group.

## H1: heterogeneity of the fleet

*Claim: representing the geometry and the kinematics of each robot reduces collisions and violations.*

**S1: what each factor costs.** 14 robots, same set of starts and goals. SI / SR, and in parentheses the episodes with unfinished
robots:

| Method | | Homogeneous (S0, 14 robots) | S1a: geometry | S1b: kinematics | S1c: both |
|---|---|---|---|---|---|
| ORCA | free | 100 / 100 (0%) | 100 / 100 (0%) | 99.9 / 99 (0%) | 100 / 100 (0%) |
| | obstacles | 100 / 100 (0%) | 99.9 / 98 (2%) | 99.8 / 99 (0%) | 100 / 100 (0%) |
| AVOCADO | free | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) |
| | obstacles | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) | 99.3 / 90 (10%) |
| NH-ORCA | free | 99.6 / 98 (0%) | 100 / 100 (0%) | 99.9 / 99 (0%) | 99.9 / 99 (1%) |
| | obstacles | 98.9 / 90 (8%) | **91.6 / 48 (52%)** | 98.5 / 86 (13%) | **91.9 / 51 (49%)** |
| DD-AVOCADO | free | 100 / 100 (0%) | **46.4 / 40 (60%)** | 100 / 100 (0%) | **45.0 / 40 (60%)** |
| | obstacles | 100 / 100 (0%) | **97.1 / 70 (30%)** | 100 / 100 (0%) | **97.9 / 70 (30%)** |
| HPSTN | free | 100 / 100 (0%) | 99.9 / 98 (2%) | 97.1 / 80 (0%) | **90.0 / 60 (0%)** |
| | obstacles | 99.6 / 95 (1%) | 99.9 / 99 (1%) | 98.6 / 80 (0%) | **95.0 / 60 (0%)** |
| Hybrid-RL | free | 96.6 / 76 (2%) | 97.4 / 85 (0%) | 95.9 / 71 (1%) | 97.8 / 85 (1%) |
| | obstacles | 91.0 / 55 (27%) | 89.3 / 45 (45%) | 90.8 / 54 (30%) | 94.9 / 65 (29%) |
| Heter-CA | free | 67.1 / 0 (100%) | 70.0 / 0 (100%) | 59.3 / 10 (90%) | 66.4 / 0 (100%) |
| | obstacles | 32.1 / 0 (100%) | 36.4 / 0 (100%) | 40.7 / 0 (100%) | 37.1 / 0 (100%) |

1. **The geometry costs deadlocks to the methods with enlarged discs** (NH-ORCA and DD-AVOCADO). The kinematics costs almost nothing
   to them: S1b is like the homogeneous fleet, and S1c like S1a. Both see the rectangle as a disc of 0.38 m, and nobody
   collides (0.00 to 0.04 collisions per episode).
2. **In HPSTN it is the opposite**: the geometry alone costs nothing, and mixed kinematics bring **collisions**. Episodes with
   collision: 4 of 100 homogeneous, 0 of 100 in S1a, 2 of 10 in S1b, 4 of 10 in S1c (p = 0.002 against the homogeneous one), and 5 of
   10 in the mixed corridor (`COR_env1`). It is the only method in which H1 appears as collision. 10 episodes: confirm with more.
3. ORCA and AVOCADO are not affected in S1. There is a hidden cost: 4.0 to 12.4% of the commands ORCA gives to the differential
   robots of the mixed scenarios are not feasible and have to be reduced by the converter (100 episodes; AVOCADO, 5.4 to 10.6%
   in the ones without obstacles). In the differential methods, 0.0%. That is the violation H1 speaks of, and `VC` (0.0 in
   these seven methods) does not measure it.

**Mixed S4: the cleanest test.** Same starts, goals, door, kinematics, and seeds as S4: only the shape of five of the ten robots
changes. Paired differences:

| Method | S4 | Mixed S4 | Difference of SI | Episodes: worse / better | Difference of collisions | Blocked episodes |
|---|---|---|---|---|---|---|
| NH-ORCA | 80.0 / 25.0 | 33.0 / 0.0 | **-47.0** [-62.0, -31.5] | 18 / 2 | -0.05 [-0.15, 0.00] | 75% to 90% |
| DD-AVOCADO | 77.0 / 20.0 | 42.5 / 0.0 | **-34.5** [-49.0, -20.0] | 15 / 2 | 0.00 | 75% to 100% |
| HPSTN (n = 10) | 88.0 / 40.0 | 59.0 / 10.0 | **-29.0** [-58.0, -2.0] | 6 / 2 | 0.30 [0.00, 0.60] | 50% to 50% |
| ORCA | 96.0 / 65.0 | 81.0 / 10.0 | **-15.0** [-19.0, -11.0] | 17 / 0 | 0.05 [0.00, 0.15] | 35% to 90% |
| Heter-CA | 28.5 / 0.0 | 13.5 / 0.0 | **-15.0** [-25.5, -4.5] | 14 / 6 | -0.05 [-0.20, 0.10] | 100% to 100% |
| AVOCADO | 100 / 100 | 98.5 / 85.0 | -1.5 [-3.0, 0.0] | 3 / 0 | 0.00 | 0% to 15% |
| Hybrid-RL | 54.5 / 0.0 | 58.0 / 0.0 | 3.5 [-8.5, 14.5] | 6 / 11 | 0.00 [-0.25, 0.25] | 100% to 100% |

It is **isolated**: the only thing that changes is the geometry, and five methods lose from 15 to 47 points without more collisions
(the interval of HPSTN touches zero). Since `NH_G_env4` and `NH_env4` are paired, it is the strongest evidence for H1.

**What it means for H1.** The problem exists, and its form is not the one of the claim: what is lost is vivacity (SI, SR, and
unfinished robots), not safety. With the circumscribed disc, collisions are already at zero and cannot decrease. Two ways out:
include SI, SR, and the deadlock in the criterion of H1, or compare with a homogeneous model that underestimates the robots, which
is where collisions appear ([E1.1](hypotheses.md#h1-heterogeneity-of-the-fleet)).

**Heterogeneous limits of speed** are not tested by any scenario, and only Heter-CA represents them
([details](heterogeneity-and-noise.md#4-limits-of-speed)).

## H2: moving obstacles that do not communicate

*Claim: estimating the motion from successive LiDAR scans reduces collisions, compared with instantaneous occupancy.*

S2 has four moving obstacles at 0.2 m/s: two avoid the robots, two ignore them.

| Method | What it knows about them | Without moving obstacles | With them | `CC_dyn` per episode | Episodes with collision [95%] | Mean time: without, with | Clearance: without, with |
|---|---|---|---|---|---|---|---|
| ORCA | true velocity | 100 / 100 | 100 / 100 | 0.00 | 0 of 20 [0, 16] | 14.5, 14.6 s | 0.041, 0.030 m |
| AVOCADO | true velocity | 100 / 100 | 100 / 100 | 0.00 | 0 of 20 [0, 16] | 14.5, 14.6 s | 0.042, 0.033 m |
| DD-AVOCADO | true velocity | 100 / 100 | 100 / 100 | 0.00 | 0 of 20 [0, 16] | 14.7, 16.6 s | 0.172, 0.123 m |
| NH-ORCA | true velocity | 100 / 100 | 98.3 / 90.0 | 0.10 | 2 of 20 [3, 30] | 24.5, 27.0 s | 0.119, 0.054 m |
| Hybrid-RL | three LiDAR scans | 86.7 / 60.0 | 94.2 / 75.0 | 0.25 | 4 of 20 [8, 42] | 25.6, 24.6 s | 0.128, 0.109 m |
| Heter-CA | one LiDAR scan, **taken as still** | 91.7 / 70.0 | **59.2 / 0.0** | **0.85** | **13 of 20 [43, 82]** | 23.4, 37.1 s | 0.139, 0.017 m |
| HPSTN | three LiDAR scans | 33.3 / 0.0 | 35.0 / 0.0 | 0.00 | 0 of 10 [0, 28] | 41.9, 42.4 s | 0.165, 0.188 m |

1. **Heter-CA is the clean case.** Without moving obstacles it does well here (91.7 / 70.0); with them it falls to 59.2 / 0.0, its
   clearance goes to 0.017 m, and it collides with them in 65% of the episodes. Against any of the three methods with 0 of 20, p =
   1.3e-5. It is what instantaneous occupancy costs, and the article declares it as a limitation.
2. Hybrid-RL, with successive scans and no explicit velocity, is in the middle (4 of 20; not significant against 0 of 20, p = 0.11).
3. **HPSTN does not test H2 here**: it already fails without moving obstacles (33.3 / 0.0), because of the walls at the ends of the
   corridors, 0.9 m from the goals ([dead ends](expected-behavior.md#9-dead-ends)). Report it apart.
4. The methods that receive the velocity have nothing to gain: they are at the floor. That is expected, since the velocity they
   receive is the **true** one. It is the upper bound of any estimator, and the comparison H2 needs is between it and "taken as
   still" **in the same planner** ([E2.1](hypotheses.md#h2-moving-obstacles-that-do-not-communicate)).
5. The gain may be larger than it looks: the obstacles are 7.5 times slower than the robots.

## H3: deadlocks

*Claim: a dynamic priority by heterogeneity reduces deadlocks in bottlenecks and crossings, without more collisions.*

**S3 and the mixed corridor do not have the problem.**

| Method | S3: SI / SR | Blocked | FT | TTC | Mixed corridor (`COR_env1`): SI / SR | Blocked | FT | TTC |
|---|---|---|---|---|---|---|---|---|
| ORCA | 100 / 100 | 0% | 0.0 s | 4.5 s | 100 / 100 | 0% | 0.1 s | 7.3 s |
| AVOCADO | 100 / 100 | 0% | 0.0 s | 4.5 s | 100 / 100 | 0% | 0.1 s | 7.1 s |
| NH-ORCA | 100 / 100 | 0% | 0.1 s | 9.5 s | 100 / 100 | 0% | 0.4 s | 13.0 s |
| DD-AVOCADO | 100 / 100 | 0% | 0.9 s | 14.6 s | 100 / 100 | 0% | 1.4 s | 16.9 s |
| HPSTN | 98.8 / 90 | 10% | 1.2 s | 13.4 s | 86.2 / 50 | 0% | 1.5 s | 31.1 s |
| Hybrid-RL | 99.5 / 98 | 0% | 1.6 s | 10.1 s | 98.8 / 95 | 0% | 2.0 s | 13.3 s |
| Heter-CA | 22.5 / 0 | 100% | 35.2 s | 50.0 s | 68.8 / 0 | 80% | 11.8 s | 50.0 s |

There is no deadlock to reduce: only time (DD-AVOCADO takes 3.2 times the makespan of AVOCADO in S3).

**The bottleneck has it.**

| Method | S4: blocked episodes | FT | Mixed S4: blocked episodes | FT | Where the unfinished robots are: S4 | Mixed S4 |
|---|---|---|---|---|---|---|
| ORCA | 35% | 1.3 s | 90% | 3.5 s | wall 8 of 8 | wall 32 of 36 |
| AVOCADO | 0% | 0.0 s | 15% | 0.1 s | none | wall 3 of 3 |
| NH-ORCA | 75% | 4.1 s | 90% | 4.1 s | wall 37, **door 1** of 38 | wall 49, **door 68** of 134 |
| DD-AVOCADO | 75% | 7.4 s | 100% | 17.7 s | wall 21, **door 15** of 46 | wall 40, **door 65** of 115 |
| HPSTN | 50% | 8.5 s | 50% | 21.1 s | wall 4, door 4 of 11 | wall 8, door 13 of 37 |
| Hybrid-RL | 100% | 19.0 s | 100% | 18.3 s | wall 76 of 83 | wall 49, door 10 of 79 |
| Heter-CA | 100% | 20.6 s | 100% | 21.4 s | door 39, wall 27 of 139 | door 42, wall 43 of 171 |

1. **There are two kinds of deadlock.** Against the wall, the robot was pushed away from the door and aims at a goal behind the wall:
   nobody is in its way, and no priority solves it. In the door, robots block each other, the conflict of H3.
2. **Only the mixed S4 tests H3 in NH-ORCA.** In the homogeneous S4, 1 of its 38 unfinished robots was in the door; in the mixed one,
   68 of 134 (p = 9e-9, counting robots, which are not independent within an episode). In DD-AVOCADO, 15 of 46 and 65 of 115. The
   heterogeneity **creates** the conflict H3 proposes to solve: it is the argument that connects H1 and H3.
3. ORCA and Hybrid-RL fail against the wall in both: they need a path, not a priority. They are not good baselines for H3.
4. **AVOCADO almost has no deadlock** (15% in the mixed S4). It is holonomic and adapts to the cooperation of the others, so it is a
   strong reference, and a difficult one to surpass.

**FI of the code.** What its "frozen" episodes are, in all the 25 scenarios:

| Method | Frozen episodes | Everyone arrived | Unfinished robots | Only collided robots |
|---|---|---|---|---|
| ORCA | 163 of 2170 | 2% | 17% | **82%** |
| AVOCADO | 15 of 280 | 0% | 7% | **93%** |
| NH-ORCA | 429 of 2170 | 39% | 34% | 28% |
| DD-AVOCADO | 124 of 280 | **50%** | 50% | 0% |
| HPSTN | 371 of 1150 | **83%** | 10% | 7% |
| Hybrid-RL | 1866 of 2170 | **65%** | 16% | 19% |
| Heter-CA | 271 of 280 | 2% | 96% | 2% |

In S3, FI is 80% for DD-AVOCADO, where everyone always arrives. With this metric H3 would be judged by waiting and by collisions, not
by deadlocks.

## H4: uncertainty

*Claim: margins adapted to the estimated uncertainty reduce collisions under noise.*

SI / SR and, below, collisions per episode:

| Method | No noise | `_low` | `_medium` | `_high` | Difference of SI, none to `_high` (paired) | Difference of collisions |
|---|---|---|---|---|---|---|
| ORCA | 100 / 100 | 99.8 / 99 | 86.9 / 55 | 60.7 / 15 | **-39.3** [-44.1, -34.4] | 2.40 [2.08, 2.73] |
| | 0.00 | 0.01 | 0.81 | 2.40 | | |
| AVOCADO | 100 / 100 | 100 / 100 | 90.0 / 60 | 56.0 / 0 | **-44.0** [-52.0, -35.0] | 2.80 [2.00, 3.60] |
| | 0.00 | 0.00 | 0.60 | 2.80 | | |
| NH-ORCA | 99.0 / 90 | 98.7 / 95 | 95.0 / 78 | 65.1 / 11 | **-33.9** [-37.7, -30.1] | 1.93 [1.71, 2.14] |
| | 0.00 | 0.08 | 0.26 | 1.93 | | |
| DD-AVOCADO | 96.0 / 70 | 94.0 / 50 | 100 / 100 | 100 / 100 | 4.0 [0.0, 8.0] | 0.00 |
| | 0.00 | 0.00 | 0.00 | 0.00 | | |
| HPSTN | 100 / 100 | 100 / 100 | 100 / 100 | 99.0 / 90 | -1.0 [-3.0, 0.0] | 0.10 [0.00, 0.30] |
| | 0.00 | 0.00 | 0.00 | 0.10 | | |
| Hybrid-RL | 83.6 / 43 | 88.8 / 62 | 90.0 / 56 | 90.2 / 52 | 6.6 [2.2, 11.0] | -0.25 [-0.40, -0.09] |
| | 0.49 | 0.29 | 0.33 | 0.24 | | |
| Heter-CA | 50.0 / 0 | 45.0 / 0 | 45.0 / 0 | 58.0 / 0 | 8.0 [-9.0, 26.0] | 0.60 [0.20, 1.00] |
| | 0.00 | 0.00 | 0.60 | 0.60 | | |

1. **The problem exists and is isolated**: same seeds, only the noise changes. The three planners with little margin (0.02 m in ORCA and
   AVOCADO, 0.064 m in NH-ORCA) lose 34 to 44 points and collide 1.9 to 2.8 times per episode. All of those collisions are between
   robots.
2. **The threshold is between `_low` and `_medium`** for ORCA and AVOCADO, and between `_medium` and `_high` for NH-ORCA. It is
   consistent with the size of the margins, between 0.02 and 0.05 m and between 0.05 and 0.10 m of noise.
3. **A fixed margin solves it**: DD-AVOCADO, with 0.12 m, has no collision at any level. It was isolated: removing its margin takes it to
   34.5 / 0.0 in `_high`, and giving it to AVOCADO takes AVOCADO from 41.0 / 5.0 to 100 / 100 (20 episodes, with 3 s of
   `time_horizon_obst`; [ablation](expected-behavior.md#dd-avocado)).
4. **And it has a price, which is the argument of H4.** The same DD-AVOCADO has 42.5 / 0.0 in the mixed S4, and 46.4 / 40.0 in the free
   circle with rectangles. Without noise it is paid for nothing. That price was isolated in S-ORCA and NH-ORCA (2026-11-29: 0.1 m more
   of margin takes them from 92.5 / 79.2 to 68.8 / 41.7 and from 94.0 / 82.5 to 85.3 / 74.2 in the mean of the scenarios).
   In DD-AVOCADO it is observed: removing only the margin was not measured in S4.
5. **The LiDAR policies are not affected by the communication noise.** Hybrid-RL does not use it, by construction. Its gain of 6.6
   points with noise is significant, and its cause is unknown.

**What it means for H4.** Against point estimates (ORCA), almost any margin wins. Against a fixed margin (DD-AVOCADO), the adaptive
one cannot win in collisions: it is at zero. The room for H4 is the table of [the answer in one page](#the-answer-in-one-page): to keep
the 100% of S5 **and** recover the 98.5% of the mixed S4. The scenario that joins both, S4 with noise, does not exist yet
(`--perception-pos-std` creates it without code, [E4.3](hypotheses.md#h4-sensor-uncertainty-and-robustness)).

## Calculation time

Median and 95th percentile of the decision of **the whole team**, in ms, measured on an idle machine, one method at a time (2 episodes of
each free circle of S0, CPU). The sensors and the observation are not included:

| Method | 6 robots | 8 | 10 | 14 |
|---|---|---|---|---|
| AVOCADO | 0.19 [0.29] | 0.25 [0.40] | 0.30 [0.48] | 0.40 [0.68] |
| ORCA | 0.28 [0.38] | 0.41 [0.81] | 0.50 [0.64] | 0.61 [0.72] |
| DD-AVOCADO | 0.30 [0.37] | 0.37 [0.51] | 0.47 [0.64] | 0.63 [0.94] |
| Heter-CA | 0.45 [0.72] | 0.59 [0.85] | 0.58 [0.98] | 0.76 [1.47] |
| NH-ORCA | 0.55 [0.68] | 0.91 [1.70] | 0.92 [1.14] | 1.29 [1.45] |
| Hybrid-RL | 0.81 [1.14] | 0.88 [1.45] | 1.01 [1.48] | 1.13 [1.54] |
| HPSTN | 5.50 [7.29] | 6.61 [8.03] | 7.60 [9.35] | 8.94 [10.96] |

All of them fit in the step of 100 ms. Under noise AVOCADO and DD-AVOCADO use one simulator per robot and are slower. Divide by
the number of robots to compare with a decentralized execution.

## Suggested charts

The tables are in `output_dir/ANALYSIS_2026-11-30/` (not versioned): `by_scenario.csv` (one row per method and scenario, with the
intervals), `episodes.csv` (one row per episode), `s4_final_positions.csv` (one row per robot of S4 and of the mixed S4), and
`calculation_time.csv`.

```python
import csv
import matplotlib.pyplot as plt

with open("output_dir/ANALYSIS_2026-11-30/by_scenario.csv", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
table = {(row["method"], row["scenario"]): row for row in rows}

for method in sorted({row["method"] for row in rows}):  # G1
    kind = "H_" if method in ("orca", "avocado") else "NH_"
    x = float(table[method, f"{kind}env5_high"]["SI"])
    y = float(table[method, f"{kind}G_env4"]["SI"])
    plt.scatter(x, y, marker="o" if kind == "H_" else "s")
    plt.annotate(method, (x, y))
plt.xlabel("SI in S5, high noise (%)")
plt.ylabel("SI in the mixed S4 (%)")
plt.savefig("g1.png", dpi=300)
```

| # | Chart | Axes and data | What it shows | For |
|---|---|---|---|---|
| **G1** | Scatter with one point per method | x: `SI` in `env5_high`; y: `SI` in `G_env4` | The empty corner at the top right: nobody resists the noise and passes the bottleneck. **The main figure** | H4, H3 |
| **G2** | Slope chart (two columns joined by lines) | `SI` in `env4` and in `G_env4`, one line per method, with the interval of the paired difference | The fall caused only by the geometry | H1 |
| **G3** | Grouped bars, log or broken axis | `UNF_ep` in R14, S1a, S1b, and S1c, one panel per method | Geometry costs to NH-ORCA and DD-AVOCADO; kinematics does not | H1 |
| **G4** | Stacked bars at 100% | arrived, collided, and unfinished (`SI`, `COL_robots`, `UNF_robots`), one bar per method, panels S4 and mixed S4 | Who collides and who stops | H1, H3 |
| **G5** | Bars with Wilson intervals | Episodes with collision with a moving obstacle in S2 (`CC_dyn > 0` in `episodes.csv`), colored by what the method knows: velocity, successive scans, still | The cost of instantaneous occupancy | H2 |
| **G6** | Lines with intervals | x: level of noise; y: `CC` (left) and `SI` (right), one line per method | Three methods that degrade and four that do not | H4 |
| **G7** | Map of S4 with points | Final positions of the unfinished robots, S4 and mixed S4 side by side, NH-ORCA and DD-AVOCADO | Against the wall or in the door (`s4_final_positions.csv`, `outcome` = unfinished; the door is at (6, 6)) | H3 |
| **G8** | Stacked bars at 100% | Composition of the frozen episodes: arrived, unfinished, only collided | Why FI is not a deadlock rate | H3 |
| **G9** | Heat map, methods by scenarios | `SI` (or `SR`) in the 25 scenarios | Overview, for the beginning of the chapter | all |
| **G10** | Lines, log axis | x: number of robots; y: `median_ms`, band up to `p95_ms` | Scaling of the calculation | S0 |
| **G11** | Box plot of the paired differences | `SI` (mixed S4 minus S4, same `seed`), one box per method | The distribution behind G2 | H1 |

Suggestions: always draw the interval (with 10 episodes it is wide), use the same color for the same method in all the figures,
separate holonomic from differential (shape of the marker), and state `n` in the caption: it goes from 10 to 100.

## Problems and methods

Which problems the data shows, and which methods are interesting for each one:

| Problem | Shown by the data? | Interesting methods, and why | Reference to surpass | Not useful here |
|---|---|---|---|---|
| **P1 / H1** Geometry | **Yes**, strong: paired, 5 methods | **NH-ORCA** and **DD-AVOCADO** (largest fall, zero collisions), **ORCA** (pure case) | AVOCADO (-1.5 points) | Hybrid-RL (not sensitive), Heter-CA (fails in everything) |
| **P1 / H1** Kinematics | **Partly**: collisions only in HPSTN, infeasible commands only in holonomic methods | **HPSTN** (4 of 10 episodes with collision in S1c), **ORCA** (4 to 12% of infeasible commands) | DD-AVOCADO (0 in both) | NH-ORCA |
| **P2 / H2** Moving obstacles | **Yes**, in who takes them as still | **Heter-CA** (13 of 20), **Hybrid-RL** (4 of 20) | ORCA, AVOCADO, and DD-AVOCADO (0 of 20, with the true velocity) | HPSTN (fails by the walls) |
| **P3 / H3** Deadlocks | **Yes**, only in S4, and in the door only in the mixed S4 | **DD-AVOCADO** (100% blocked, most in the door), **NH-ORCA** (90%) | AVOCADO (15%) | ORCA and Hybrid-RL (stop against the wall) |
| **P4 / H4** Noise | **Yes**, strong: paired, 3 methods | **ORCA**, **AVOCADO**, **NH-ORCA** (fall of 34 to 44 points) | DD-AVOCADO (100%) and HPSTN (99%) | Heter-CA |
| **P4 / H4** Price of a fixed margin | **Yes** | **DD-AVOCADO** (100% in S5, 42.5% in the mixed S4) | AVOCADO in S4 | |

**Suggested set for the dissertation.** *DD-AVOCADO* is the most informative method: it shows the problems of H1, H3, and H4 in the
two directions. *NH-ORCA* confirms H1 and H4 with another planner and no calibration. *AVOCADO* is the reference without
deadlocks and the victim of the noise. *ORCA* is the point estimate of H4. *Heter-CA* shows H2, and *HPSTN* is the learned
reference, robust to noise and fragile to kinematics and dead ends. *Hybrid-RL* contributes least: it is insensitive to the
factors and fails in its own way.

## How to state it, and what not to state

| Can be stated (with the level of evidence) | Cannot |
|---|---|
| In the narrow passage, changing only the geometry of half of the fleet reduces the success of ORCA, NH-ORCA, DD-AVOCADO, HPSTN, and Heter-CA by 15 to 47 points, without more collisions (*isolated*) | That the individual representation solves it: no method of the benchmark has it |
| The method that takes moving obstacles as still collides with them in 65% of the episodes; the ones that receive the true velocity, in 0% (*observed*) | That the LiDAR estimation is what is missing: nobody estimates it, and the methods differ in everything else |
| In the mixed S4 the conflicts are in the door, and in the homogeneous one against the wall (*observed*) | That a priority would solve them: it was not tested |
| The noise of communication reduces ORCA, AVOCADO, and NH-ORCA by 34 to 44 points, by collisions between robots (*isolated*) | That adaptive margins are better than fixed ones: a fixed margin of 0.1 m already eliminates them in S5 |
| Nobody is good in S5 with `_high` noise and in the mixed S4 at the same time (*observed*) | That the cause of the trade-off is the margin: it is confounded with the kinematics (holonomic and differential) |

Other limits: scenarios with 10 episodes have wide intervals (a rate of 90% is between 60% and 98%); the noise levels of LiDAR and
communication are not equivalent; the moving obstacles have one speed; S6 was not run; and ORCA, AVOCADO, and DD-AVOCADO are
calibrated while the others keep their authors' values. The list is in [Threats to Validity](hypotheses.md#threats-to-validity).
