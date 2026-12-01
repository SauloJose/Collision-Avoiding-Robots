# Analysis of the Results

Nine methods (ORCA, AVOCADO, S-ORCA, NH-ORCA, DD-AVOCADO, DWA, Heter-CA, HPSTN, and Hybrid-RL) in the 25 scenarios of the
benchmark, read from the point of view of the hypotheses H1 to H4: **do the problems they address exist, and in which methods?**

- [What was measured](#what-was-measured)
- [The answer in one page](#the-answer-in-one-page)
- [Overview](#overview)
- [H1: heterogeneity of the fleet](#h1-heterogeneity-of-the-fleet)
- [H2: moving obstacles that do not communicate](#h2-moving-obstacles-that-do-not-communicate)
- [H3: deadlocks](#h3-deadlocks)
- [H4: uncertainty](#h4-uncertainty)
- [Where more episodes change the reading](#where-more-episodes-change-the-reading)
- [Calculation time](#calculation-time)
- [Suggested charts](#suggested-charts)
- [Problems and methods](#problems-and-methods)
- [How to state it, and what not to state](#how-to-state-it-and-what-not-to-state)

Related: [why each method behaves this way](expected-behavior.md), [threats and experiments](hypotheses.md),
[heterogeneity and noise in the code](heterogeneity-and-noise.md).

## What was measured

**2250 episodes**: 10 per method and scenario, in a single run of the benchmark (2026-11-30, from 20:12 to 23:13), one method after
the other, with the default values of the command line (`--seed 0`):

```powershell
python entry.py --many-methods avocado ddavocado orca nhorca heterca sorca dwa hpstn hybridrl --episodes 10 --output output_dir/BENCHMARK_10EP/results.json
```

The report of the run is `projects/BENCHMARK/results_1_12_2026.txt`, and its JSON and CSV files are in `output_dir/BENCHMARK_10EP/`
(not versioned). Every table below comes from them, unless it says otherwise.

**Relation with the previous version of this analysis** (8500 episodes, from 10 to 100 per scenario). The episodes of the same method,
scenario, and seed were compared one by one:

| Method | Comparison |
|---|---|
| ORCA, NH-ORCA, Heter-CA, HPSTN | **Identical** in 250 of 250 |
| AVOCADO | Same outcome (arrivals, collisions, and unfinished robots) in 250 of 250. The trajectories differ a little, because the library draws noise without a seed (at most 0.0005 m/s) |
| DD-AVOCADO | Same outcome in 234 of 250, for the same reason. The other 16 are in the scenarios in which it jams (S4, mixed S4, S1a, S1c, and one of S0) |
| Hybrid-RL | Same outcome in 240 of 250, and identical in 232. The differences are all in S4 and in the mixed S4, probably because of the arithmetic of the network, which depends on the threads |
| S-ORCA, DWA | Not in the previous version. Elsewhere they had 5 episodes per scenario (20 in S2 and S4): **here they have 10 in all of them** |

So this run is a **repetition** of the first 10 episodes of the larger samples, and not a new sample: it confirms that they can be
reproduced, and adds statistical information only in S-ORCA and DWA. All the methods now have the same number of episodes, and the
price is precision: ORCA, NH-ORCA, and Hybrid-RL had 100 episodes in 21 scenarios. The larger samples are still valid (same code and
configuration), and [a section](#where-more-episodes-change-the-reading) has the cases in which they change what can be concluded.

Reading: **SI / SR**, in %: individual success (the robot arrived without collision) and episode success (all of them did).
Brackets are 95% intervals: Wilson for rates, bootstrap for paired differences. *Unfinished*: robots that neither arrived nor
collided. Averages over scenarios give the same weight to each scenario.

> **Deadlock metric.** The FI of the code counts any stop longer than `deadlock_time`, which is not a deadlock
> ([T1](hypotheses.md#threats-to-validity)). The proposed replacement (condition C9 at the end of the episode, without collision) is
> **not in the code yet**. Here, *unfinished* is used in all the scenarios. The benchmark does not save the position and the speed at the
> end of the episode, so *where* the robots stop is only known in the earlier measurement of 20 episodes ([H3](#h3-deadlocks)). The
> columns of FI are only to show the difference.

## The answer in one page

| | Does the problem exist? | Best evidence | Methods in which it shows |
|---|---|---|---|
| **H1** heterogeneity | **Yes, as deadlock.** As collision, only in HPSTN | Changing only the shape of half of the robots of S4, with the same seeds: SI falls 46 points in NH-ORCA, 33 in DD-AVOCADO, 29 in HPSTN, 21 in S-ORCA, and 17 in ORCA and Heter-CA, and no change of the collisions can be told from zero | NH-ORCA, DD-AVOCADO, HPSTN, S-ORCA, ORCA |
| **H2** moving obstacles | **Yes, in the methods that take them as still** | Heter-CA collides with a moving obstacle in 6 of 10 episodes [31, 83] and DWA in 7 of 10 [40, 89]; ORCA, AVOCADO, S-ORCA, and DD-AVOCADO, which receive the true velocity, in 0 of 10 [0, 28] | Heter-CA and DWA |
| **H3** deadlocks | **Yes, in the bottleneck; not in the corridor**, except in S-ORCA with a mixed fleet | Episodes with unfinished robots in the mixed S4: 100% in S-ORCA, NH-ORCA, DD-AVOCADO, Heter-CA, Hybrid-RL, and DWA, 90% in ORCA, 70% in HPSTN, 10% in AVOCADO. In S3, only HPSTN (10%) and Heter-CA (100%) have them | DD-AVOCADO, NH-ORCA, and S-ORCA |
| **H4** uncertainty | **Yes, in the methods without margin** | From no noise to `_high`: SI falls 39 points in ORCA [22, 56], 44 in AVOCADO [35, 52], and 42 in NH-ORCA [32, 52]; S-ORCA, DD-AVOCADO, and HPSTN do not fall | ORCA, AVOCADO, NH-ORCA |

**The result that sums up the research:** no method is good at the two ends. Who resists the noise is blocked in the bottleneck,
and who passes the bottleneck does not resist the noise.

| Method | Robots | S5 with `_high` noise (SI) | Mixed S4 (SI) |
|---|---|---|---|
| AVOCADO | holonomic | 56.0 | **99.0** |
| ORCA | holonomic | 61.0 | 80.0 |
| NH-ORCA | differential | 57.0 | 33.0 |
| Heter-CA | differential | 58.0 | 15.0 |
| DWA | differential | 14.0 | 5.0 |
| Hybrid-RL | differential | 93.0 | 63.0 |
| HPSTN | differential | **99.0** | 59.0 |
| S-ORCA | differential | **100** | 41.0 |
| DD-AVOCADO | differential | **100** | 39.0 |

It is a fact about these nine methods, not a law: the two that pass the bottleneck best drive **holonomic** robots, and the four that
resist the noise drive **differential** ones, so the trade-off is confounded with the kinematics. Among the differential ones alone,
no method passes 63% in the mixed S4, whatever it does under noise. The part that was isolated is the one of the margin
([H4](#h4-uncertainty)). To separate the two, run ORCA and AVOCADO with the margin of DD-AVOCADO (`radius_factor` 1.6) in the mixed S4.

## Overview

SI / SR by type of scenario:

| Method | S0 free | S0 obstacles | S1 free | S1 obstacles | S2 without moving | S2 | S3 | S4 | Mixed S4 | S5 (4 levels) | All 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ORCA | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 97.0 / 70.0 | 80.0 / 10.0 | 85.8 / 67.5 | 96.8 / 90.0 |
| AVOCADO | 100 / 100 | 100 / 100 | 100 / 100 | 99.8 / 97.5 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 99.0 / 90.0 | 86.5 / 65.0 | 97.8 / 93.6 |
| S-ORCA | 100 / 100 | 96.1 / 77.5 | 94.5 / 82.5 | 78.7 / 35.0 | 96.7 / 90.0 | 98.3 / 90.0 | 100 / 100 | 62.0 / 0.0 | 41.0 / 0.0 | 99.5 / 95.0 | 90.9 / 73.6 |
| NH-ORCA | 89.0 / 87.5 | 100 / 100 | 100 / 100 | 97.1 / 75.0 | 100 / 100 | 98.3 / 90.0 | 100 / 100 | 79.0 / 30.0 | 33.0 / 0.0 | 88.5 / 70.0 | 92.3 / 82.0 |
| DD-AVOCADO | 100 / 100 | 98.8 / 90.0 | 73.4 / 70.0 | 98.4 / 82.5 | 100 / 100 | 100 / 100 | 100 / 100 | 72.0 / 20.0 | 39.0 / 0.0 | 97.5 / 80.0 | 91.3 / 80.4 |
| DWA | 0.0 / 0.0 | 17.5 / 0.0 | 0.9 / 0.0 | 12.4 / 0.0 | 0.0 / 0.0 | 31.7 / 0.0 | 0.0 / 0.0 | 5.0 / 0.0 | 5.0 / 0.0 | 17.0 / 0.0 | 9.3 / 0.0 |
| Heter-CA | 59.5 / 10.0 | 37.0 / 0.0 | 63.0 / 2.5 | 45.8 / 0.0 | 91.7 / 70.0 | 58.3 / 0.0 | 22.5 / 0.0 | 32.0 / 0.0 | 15.0 / 0.0 | 49.5 / 0.0 | 49.5 / 4.8 |
| HPSTN | 100 / 100 | 99.8 / 97.5 | 96.2 / 82.5 | 95.0 / 72.5 | 33.3 / 0.0 | 35.0 / 0.0 | 98.8 / 90.0 | 88.0 / 40.0 | 59.0 / 10.0 | 99.8 / 97.5 | 91.1 / 77.6 |
| Hybrid-RL | 97.1 / 85.0 | 83.5 / 50.0 | 97.3 / 85.0 | 89.7 / 62.5 | 86.7 / 60.0 | 95.0 / 80.0 | 97.5 / 90.0 | 53.0 / 0.0 | 63.0 / 0.0 | 89.0 / 50.0 | 88.9 / 62.4 |

How the robots end, in the mean of the 25 scenarios:

| Method | Arrived | Collided | Unfinished | Robot-robot collisions per episode | Episodes with unfinished robots | FI of the code |
|---|---|---|---|---|---|---|
| ORCA | 96.8% | 2.4% | 0.8% | 0.15 | 4.8% | 10.0% |
| AVOCADO | 97.8% | 2.2% | 0.1% | 0.14 | 0.8% | 6.0% |
| S-ORCA | 90.9% | 0.0% | 9.1% | 0.00 | 26.4% | 44.0% |
| NH-ORCA | 92.3% | 1.9% | 5.8% | 0.10 | 14.0% | 23.2% |
| DD-AVOCADO | 91.3% | 0.0% | 8.7% | 0.00 | 19.6% | 44.4% |
| DWA | 9.3% | 66.2% | 24.5% | 3.71 | 50.4% | 58.8% |
| Heter-CA | 49.5% | 4.3% | 46.2% | 0.17 | 92.8% | 96.4% |
| HPSTN | 91.1% | 1.8% | 7.1% | 0.07 | 13.2% | 45.2% |
| Hybrid-RL | 88.9% | 4.8% | 6.3% | 0.23 | 22.4% | 84.0% |

Three families of failure: ORCA and AVOCADO fail by **collision** (under noise); S-ORCA and DD-AVOCADO, without a single collision in
250 episodes each, by **not finishing**; DWA by collision everywhere (two thirds of its robots); and the others by both. A single success
rate hides it. Holonomic (ORCA and AVOCADO) and differential methods drive different robots, except in the mixed scenarios of S1:
compare them inside each group.

## H1: heterogeneity of the fleet

*Claim: representing the geometry and the kinematics of each robot reduces collisions and violations.*

**S1: what each factor costs.** 14 robots, same set of starts and goals. SI / SR, and in parentheses the episodes with unfinished
robots:

| Method | | Homogeneous (S0, 14 robots) | S1a: geometry | S1b: kinematics | S1c: both |
|---|---|---|---|---|---|
| ORCA | free | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) |
| | obstacles | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) |
| AVOCADO | free | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) |
| | obstacles | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) | 99.3 / 90 (10%) |
| S-ORCA | free | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) | 82.9 / 70 (30%) |
| | obstacles | 98.6 / 80 (20%) | 66.4 / 0 (100%) | 100 / 100 (0%) | 57.1 / 0 (100%) |
| NH-ORCA | free | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) | 100 / 100 (0%) |
| | obstacles | 100 / 100 (0%) | 93.6 / 60 (40%) | 97.9 / 80 (20%) | 97.1 / 60 (40%) |
| DD-AVOCADO | free | 100 / 100 (0%) | 46.4 / 40 (60%) | 100 / 100 (0%) | 47.1 / 40 (60%) |
| | obstacles | 100 / 100 (0%) | 97.9 / 70 (30%) | 100 / 100 (0%) | 95.7 / 60 (40%) |
| DWA | free | 0.0 / 0 (0%) | 0.0 / 0 (0%) | 0.0 / 0 (0%) | 0.0 / 0 (0%) |
| | obstacles | 16.4 / 0 (100%) | 17.9 / 0 (100%) | 16.4 / 0 (100%) | 12.9 / 0 (100%) |
| Heter-CA | free | 67.1 / 0 (100%) | 70.0 / 0 (100%) | 59.3 / 10 (90%) | 66.4 / 0 (100%) |
| | obstacles | 32.1 / 0 (100%) | 36.4 / 0 (100%) | 40.7 / 0 (100%) | 37.1 / 0 (100%) |
| HPSTN | free | 100 / 100 (0%) | 100 / 100 (0%) | 97.1 / 80 (0%) | 90.0 / 60 (0%) |
| | obstacles | 99.3 / 90 (0%) | 100 / 100 (0%) | 98.6 / 80 (0%) | 95.0 / 60 (0%) |
| Hybrid-RL | free | 94.3 / 60 (0%) | 94.3 / 70 (0%) | 97.1 / 80 (0%) | 97.9 / 90 (10%) |
| | obstacles | 87.9 / 50 (40%) | 79.3 / 60 (40%) | 86.4 / 50 (50%) | 95.7 / 50 (40%) |

1. **The geometry costs deadlocks to the methods with enlarged discs** (S-ORCA, NH-ORCA, and DD-AVOCADO). The kinematics costs little
   or nothing to them: S1b is like the homogeneous fleet (NH-ORCA loses 2 points among obstacles), and S1c is like S1a, except in the
   free circle of S-ORCA (100 / 100 in S1a and 82.9 / 70 in S1c). The three see the
   rectangle as a disc of 0.38 m before their own margin, and nobody collides (0 collisions in the eight scenarios of S1). Among
   obstacles, S-ORCA is the one that loses the most: from 98.6 / 80 to 66.4 / 0 (S1a) and 57.1 / 0 (S1c). Without obstacles, DD-AVOCADO:
   from 100 / 100 to 46.4 / 40.
2. **In HPSTN it is the opposite**: the geometry alone costs nothing, and mixed kinematics bring **collisions**. Episodes with
   collision in the free circle: 0 of 10 homogeneous, 0 of 10 in S1a, 2 of 10 in S1b, and 4 of 10 in S1c, and 5 of 10 in the mixed
   corridor (`COR_env1`). With 10 episodes the difference between S1c and the homogeneous fleet is not significant (p = 0.09); it is with
   the 100 episodes of the homogeneous circle (4 of 100, p = 0.002). It is the only method in which H1 appears as collision: confirm
   with more episodes of S1c.
3. ORCA and AVOCADO are not affected in S1. There is a hidden cost: 4.3 to 14.5% of the commands ORCA gives to the differential
   robots of the mixed scenarios are not feasible and have to be reduced by the converter (AVOCADO, 5.5 to 10.0%). In the differential
   methods, 0.0%. That is the violation H1 speaks of, and `VC` does not measure it: it is 0.0% in all of them but S-ORCA (5.2% of the
   decisions), which assumes a robot that reverses.

**Mixed S4: the cleanest test.** Same starts, goals, door, kinematics, and seeds as S4: only the shape of five of the ten robots
changes. Paired differences (10 episodes):

| Method | S4 | Mixed S4 | Difference of SI | Episodes: worse / better | Difference of collisions | Episodes with unfinished robots |
|---|---|---|---|---|---|---|
| NH-ORCA | 79.0 / 30.0 | 33.0 / 0.0 | **-46.0** [-67.0, -24.0] | 9 / 1 | -0.10 [-0.30, 0.00] | 70% to 100% |
| DD-AVOCADO | 72.0 / 20.0 | 39.0 / 0.0 | **-33.0** [-49.0, -16.0] | 7 / 0 | 0.00 | 80% to 100% |
| HPSTN | 88.0 / 40.0 | 59.0 / 10.0 | **-29.0** [-57.0, -2.0] | 6 / 2 | 0.30 [0.00, 0.60] | 50% to 70% |
| S-ORCA | 62.0 / 0.0 | 41.0 / 0.0 | **-21.0** [-33.0, -9.0] | 7 / 1 | 0.00 | 100% to 100% |
| Heter-CA | 32.0 / 0.0 | 15.0 / 0.0 | **-17.0** [-29.0, -4.0] | 8 / 2 | 0.00 [-0.30, 0.30] | 100% to 100% |
| ORCA | 97.0 / 70.0 | 80.0 / 10.0 | **-17.0** [-23.0, -11.0] | 9 / 0 | 0.10 [0.00, 0.30] | 30% to 90% |
| AVOCADO | 100 / 100 | 99.0 / 90.0 | -1.0 [-3.0, 0.0] | 1 / 0 | 0.00 | 0% to 10% |
| DWA | 5.0 / 0.0 | 5.0 / 0.0 | 0.0 [-6.0, 5.0] | 2 / 3 | -0.60 [-1.00, -0.20] | 100% to 100% |
| Hybrid-RL | 53.0 / 0.0 | 63.0 / 0.0 | 10.0 [-11.0, 26.0] | 2 / 8 | -0.20 [-0.50, 0.00] | 100% to 100% |

It is **isolated**: the only thing that changes is the geometry, and six methods lose from 17 to 46 points, without a change of the
collisions that can be told from zero (the intervals of HPSTN and ORCA start at zero). AVOCADO and Hybrid-RL do not fall, and DWA was
already at 5%. Since `NH_G_env4` and `NH_env4` are paired, it is the strongest evidence for H1.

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
| ORCA | true velocity | 100 / 100 | 100 / 100 | 0.00 | 0 of 10 [0, 28] | 14.5, 14.6 s | 0.041, 0.032 m |
| AVOCADO | true velocity | 100 / 100 | 100 / 100 | 0.00 | 0 of 10 [0, 28] | 14.5, 14.6 s | 0.042, 0.031 m |
| S-ORCA | true velocity | 96.7 / 90.0 | 98.3 / 90.0 | 0.00 | 0 of 10 [0, 28] | 29.6, 31.6 s | 0.287, 0.161 m |
| DD-AVOCADO | true velocity | 100 / 100 | 100 / 100 | 0.00 | 0 of 10 [0, 28] | 14.7, 16.7 s | 0.172, 0.123 m |
| NH-ORCA | true velocity | 100 / 100 | 98.3 / 90.0 | 0.10 | 1 of 10 [2, 40] | 24.5, 27.0 s | 0.119, 0.053 m |
| Hybrid-RL | three LiDAR scans | 86.7 / 60.0 | 95.0 / 80.0 | 0.10 | 1 of 10 [2, 40] | 25.6, 24.5 s | 0.128, 0.101 m |
| Heter-CA | one LiDAR scan, **taken as still** | 91.7 / 70.0 | 58.3 / 0.0 | 0.80 | 6 of 10 [31, 83] | 23.4, 36.0 s | 0.139, 0.025 m |
| DWA | position, **taken as still** | 0.0 / 0.0 | 31.7 / 0.0 | 0.90 | 7 of 10 [40, 89] | 50.0, 40.5 s | 0.000, 0.000 m |
| HPSTN | three LiDAR scans | 33.3 / 0.0 | 35.0 / 0.0 | 0.00 | 0 of 10 [0, 28] | 41.9, 42.4 s | 0.165, 0.188 m |

1. **Heter-CA is the clean case.** Without moving obstacles it does well here (91.7 / 70.0); with them it falls to 58.3 / 0.0, its
   clearance goes from 0.139 to 0.025 m, and it collides with them in 6 of 10 episodes. Against any of the four methods with 0 of 10,
   p = 0.011. It is what instantaneous occupancy costs, and the article declares it as a limitation.
2. DWA also takes them as still, and has 7 of 10 (p = 0.003). It is not a clean case: it fails without them too (0.0 / 0.0), colliding
   with the other robots.
3. Hybrid-RL, with successive scans and no explicit velocity, has 1 of 10, like NH-ORCA. In the larger sample it has 4 of 20: undecided.
4. **HPSTN does not test H2 here**: it already fails without moving obstacles (33.3 / 0.0), because of the walls at the ends of the
   corridors, 0.9 m from the goals ([dead ends](expected-behavior.md#9-dead-ends)). Report it apart.
5. The methods that receive the velocity have nothing to gain: they are at the floor. That is expected, since the velocity they
   receive is the **true** one. It is the upper bound of any estimator, and the comparison H2 needs is between it and "taken as
   still" **in the same planner** ([E2.1](hypotheses.md#h2-moving-obstacles-that-do-not-communicate)).
6. The gain may be larger than it looks: the obstacles are 7.5 times slower than the robots.

## H3: deadlocks

*Claim: a dynamic priority by heterogeneity reduces deadlocks in bottlenecks and crossings, without more collisions.*

**S3 and the mixed corridor do not have the problem, except in S-ORCA and Heter-CA.** *Unf.*: episodes with unfinished robots.

| Method | S3: SI / SR | Unf. | FT | TTC | Mixed corridor (`COR_env1`): SI / SR | Unf. | FT | TTC |
|---|---|---|---|---|---|---|---|---|
| ORCA | 100 / 100 | 0% | 0.0 s | 4.5 s | 100 / 100 | 0% | 0.1 s | 7.4 s |
| AVOCADO | 100 / 100 | 0% | 0.0 s | 4.5 s | 100 / 100 | 0% | 0.1 s | 7.1 s |
| S-ORCA | 100 / 100 | 0% | 0.6 s | 15.0 s | 91.2 / 40 | 60% | 2.9 s | 43.0 s |
| NH-ORCA | 100 / 100 | 0% | 0.1 s | 10.4 s | 100 / 100 | 0% | 0.4 s | 12.6 s |
| DD-AVOCADO | 100 / 100 | 0% | 0.9 s | 14.6 s | 100 / 100 | 0% | 1.4 s | 16.8 s |
| DWA | 0.0 / 0 | 0% | 0.1 s | 50.0 s | 2.5 / 0 | 30% | 17.1 s | 50.0 s |
| Heter-CA | 22.5 / 0 | 100% | 35.2 s | 50.0 s | 68.8 / 0 | 90% | 11.8 s | 50.0 s |
| HPSTN | 98.8 / 90 | 10% | 1.2 s | 13.4 s | 86.2 / 50 | 0% | 1.5 s | 31.1 s |
| Hybrid-RL | 97.5 / 90 | 0% | 2.4 s | 12.8 s | 97.5 / 90 | 0% | 2.9 s | 15.4 s |

In ORCA, AVOCADO, NH-ORCA, and DD-AVOCADO there is no deadlock to reduce: only time (DD-AVOCADO takes 3.2 times the makespan of AVOCADO in
S3). The 0% of DWA is not a success: its robots collide. **S-ORCA is the exception**: 100 / 100 in S3 and, with the same layout and
a mixed fleet, 91.2 / 40, with unfinished robots in 60% of the episodes and no collision. The two scenarios are not paired, and
without the walls (`NO_COR_env1`) it also loses (95.0 / 60).

**The bottleneck has it.**

| Method | S4: unf. | FT | FI | Mixed S4: unf. | FT | FI |
|---|---|---|---|---|---|---|
| ORCA | 30% | 1.0 s | 30% | 90% | 3.8 s | 90% |
| AVOCADO | 0% | 0.0 s | 0% | 10% | 0.1 s | 0% |
| S-ORCA | 100% | 8.6 s | 100% | 100% | 5.8 s | 100% |
| NH-ORCA | 70% | 4.6 s | 70% | 100% | 3.6 s | 100% |
| DD-AVOCADO | 80% | 10.1 s | 100% | 100% | 17.9 s | 100% |
| DWA | 100% | 38.9 s | 100% | 100% | 36.8 s | 100% |
| Heter-CA | 100% | 19.4 s | 100% | 100% | 20.2 s | 100% |
| HPSTN | 50% | 8.5 s | 100% | 70% | 21.1 s | 100% |
| Hybrid-RL | 100% | 20.1 s | 100% | 100% | 16.5 s | 100% |

Where the unfinished robots are. It is **not from this run**, which does not save positions: 20 episodes per scenario (10 for HPSTN), of
the previous analysis. Their first 10 are the episodes of this run, except in Hybrid-RL and in six episodes of DD-AVOCADO:

| Method | S4 | Mixed S4 |
|---|---|---|
| ORCA | wall 8 of 8 | wall 32 of 36 |
| AVOCADO | none | wall 3 of 3 |
| S-ORCA | wall 71 of 79 | |
| NH-ORCA | wall 37, **door 1** of 38 | wall 49, **door 68** of 134 |
| DD-AVOCADO | wall 21, **door 15** of 46 | wall 40, **door 65** of 115 |
| HPSTN | wall 4, door 4 of 11 | wall 8, door 13 of 37 |
| Hybrid-RL | wall 76 of 83 | wall 49, door 10 of 79 |
| Heter-CA | door 39, wall 27 of 139 | door 42, wall 43 of 171 |

1. **There are two kinds of deadlock.** Against the wall, the robot was pushed away from the door and aims at a goal behind the wall:
   nobody is in its way, and no priority solves it. In the door, robots block each other, the conflict of H3.
2. **Only the mixed S4 tests H3 in NH-ORCA.** In the homogeneous S4, 1 of its 38 unfinished robots was in the door; in the mixed one,
   68 of 134 (p = 9e-9, counting robots, which are not independent within an episode). In DD-AVOCADO, 15 of 46 and 65 of 115. The
   heterogeneity **creates** the conflict H3 proposes to solve: it is the argument that connects H1 and H3.
3. ORCA and Hybrid-RL fail against the wall in both: they need a path, not a priority. They are not good baselines for H3.
4. **AVOCADO almost has no deadlock** (1 unfinished robot of 100 in the mixed S4). It is holonomic and adapts to the cooperation of the
   others, so it is a strong reference, and a difficult one to surpass.

**FI of the code.** What its "frozen" episodes are, in all the 25 scenarios:

| Method | Frozen episodes | Everyone arrived | Unfinished robots | Only collided robots |
|---|---|---|---|---|
| ORCA | 25 of 250 | 0% | 48% | 52% |
| AVOCADO | 15 of 250 | 0% | 7% | 93% |
| S-ORCA | 110 of 250 | 41% | 59% | 0% |
| NH-ORCA | 58 of 250 | 34% | 48% | 17% |
| DD-AVOCADO | 111 of 250 | 57% | 43% | 0% |
| DWA | 147 of 250 | 0% | 86% | 14% |
| Heter-CA | 241 of 250 | 2% | 95% | 2% |
| HPSTN | 113 of 250 | 50% | 29% | 20% |
| Hybrid-RL | 210 of 250 | 55% | 27% | 18% |

In S3, FI is 80% for DD-AVOCADO, where everyone always arrives. With this metric H3 would be judged by waiting and by collisions, not
by deadlocks. (The percentages of the previous version differ, mostly in HPSTN and ORCA, because the scenarios with 100 episodes
weighed more.)

## H4: uncertainty

*Claim: margins adapted to the estimated uncertainty reduce collisions under noise.*

SI / SR and, below, collisions per episode:

| Method | No noise | `_low` | `_medium` | `_high` | Difference of SI, none to `_high` (paired) | Difference of collisions |
|---|---|---|---|---|---|---|
| ORCA | 100 / 100 | 100 / 100 | 82.0 / 50 | 61.0 / 20 | **-39.0** [-56.0, -22.0] | 2.40 [1.30, 3.60] |
| | 0.00 | 0.00 | 1.30 | 2.40 | | |
| AVOCADO | 100 / 100 | 100 / 100 | 90.0 / 60 | 56.0 / 0 | **-44.0** [-52.0, -35.0] | 2.80 [2.00, 3.60] |
| | 0.00 | 0.00 | 0.60 | 2.80 | | |
| S-ORCA | 99.0 / 90 | 99.0 / 90 | 100 / 100 | 100 / 100 | 1.0 [0.0, 3.0] | 0.00 |
| | 0.00 | 0.00 | 0.00 | 0.00 | | |
| NH-ORCA | 99.0 / 90 | 100 / 100 | 98.0 / 90 | 57.0 / 0 | **-42.0** [-52.0, -32.0] | 2.30 [1.60, 3.00] |
| | 0.00 | 0.00 | 0.10 | 2.30 | | |
| DD-AVOCADO | 96.0 / 70 | 94.0 / 50 | 100 / 100 | 100 / 100 | 4.0 [0.0, 8.0] | 0.00 |
| | 0.00 | 0.00 | 0.00 | 0.00 | | |
| DWA | 22.0 / 0 | 14.0 / 0 | 18.0 / 0 | 14.0 / 0 | -8.0 [-16.0, 0.0] | 2.00 [1.20, 2.70] |
| | 2.30 | 2.10 | 2.40 | 4.30 | | |
| Heter-CA | 50.0 / 0 | 45.0 / 0 | 45.0 / 0 | 58.0 / 0 | 8.0 [-9.0, 26.0] | 0.60 [0.20, 1.00] |
| | 0.00 | 0.00 | 0.60 | 0.60 | | |
| HPSTN | 100 / 100 | 100 / 100 | 100 / 100 | 99.0 / 90 | -1.0 [-3.0, 0.0] | 0.10 [0.00, 0.30] |
| | 0.00 | 0.00 | 0.00 | 0.10 | | |
| Hybrid-RL | 81.0 / 30 | 87.0 / 40 | 95.0 / 70 | 93.0 / 60 | 12.0 [-2.0, 25.0] | -0.30 [-0.90, 0.20] |
| | 0.50 | 0.20 | 0.20 | 0.20 | | |

1. **The problem exists and is isolated**: same seeds, only the noise changes. The three planners with little margin (0.02 m in ORCA and
   AVOCADO, 0.064 m in NH-ORCA) lose 39 to 44 points and collide 2.3 to 2.8 times per episode. All of those collisions are between
   robots.
2. **The threshold is between `_low` and `_medium`** for ORCA and AVOCADO, and between `_medium` and `_high` for NH-ORCA. It is
   consistent with the size of the margins, between 0.02 and 0.05 m and between 0.05 and 0.10 m of noise.
3. **A fixed margin solves it**: DD-AVOCADO, with 0.12 m, and S-ORCA, with 0.18 m at the sides and 0.46 m ahead, have no collision at any
   level. It was isolated in DD-AVOCADO: removing its margin takes it to 34.5 / 0.0 in `_high`, and giving it to AVOCADO takes AVOCADO from
   41.0 / 5.0 to 100 / 100 (20 episodes, with 3 s of `time_horizon_obst`; [ablation](expected-behavior.md#dd-avocado)).
4. **And it has a price, which is the argument of H4.** The same DD-AVOCADO has 39.0 / 0.0 in the mixed S4, and 46.4 / 40.0 in the free
   circle with rectangles; the same S-ORCA has 41.0 / 0.0 and, among obstacles with rectangles, 66.4 / 0.0. Without noise it is paid for
   nothing. That price was isolated in S-ORCA and NH-ORCA (2026-11-29: 0.1 m more of margin takes them from 92.5 / 79.2 to
   68.8 / 41.7 and from 94.0 / 82.5 to 85.3 / 74.2 in the mean of the scenarios). In DD-AVOCADO it is observed: removing only the
   margin was not measured in S4.
5. **The LiDAR policies are not affected by the communication noise.** Hybrid-RL does not use it, by construction. It even gains with
   noise: 12.0 points here, with an interval that includes zero, and 6.6 [2.2, 11.0] with 100 episodes. The cause is unknown.
6. DWA collides 2.3 times per episode without noise and 4.3 in `_high`. It cannot be an example of H4: it fails before the noise.

**What it means for H4.** Against point estimates (ORCA), almost any margin wins. Against a fixed margin (DD-AVOCADO or S-ORCA), the
adaptive one cannot win in collisions: it is at zero. The room for H4 is the table of
[the answer in one page](#the-answer-in-one-page): to keep the 100% of S5 **and** recover the 99.0% of the mixed S4. The scenario that
joins both, S4 with noise, does not exist yet (`--perception-pos-std` creates it without code,
[E4.3](hypotheses.md#h4-sensor-uncertainty-and-robustness)).

## Where more episodes change the reading

Ten episodes are few: the interval of a rate of 50% goes from 24% to 76%, and only very large differences are significant. The larger
samples of the previous analysis (`output_dir/ANALYSIS_2026-11-30/`, same code and configuration) contain the episodes of this run.
Use them in the cases below:

| Quantity | This run (10 episodes) | Larger sample (episodes) | What changes |
|---|---|---|---|
| ORCA, SI from no noise to `_high` | -39.0 [-56.0, -22.0] | -39.3 [-44.1, -34.4] (100) | Nothing, only the interval |
| NH-ORCA, SI from no noise to `_high` | -42.0 [-52.0, -32.0] | -33.9 [-37.7, -30.1] (100) | The fall is smaller. In `_high` NH-ORCA is below ORCA here (57.0 and 61.0) and above it there (65.1 and 60.7): **do not rank them** |
| Hybrid-RL, SI from no noise to `_high` | 12.0 [-2.0, 25.0] | 6.6 [2.2, 11.0] (100) | The gain is smaller, and significant |
| HPSTN, episodes with collision: homogeneous free circle and S1c | 0 and 4 of 10 (p = 0.09) | 4 of 100 and 4 of 10 (p = 0.002) | Significant only with the larger sample |
| Heter-CA, episodes with collision in S2 | 6 of 10, p = 0.011 | 13 of 20, p = 1.3e-5 (20) | Nothing: stronger evidence |
| Hybrid-RL, episodes with collision in S2 | 1 of 10 | 4 of 20, p = 0.11 (20) | Undecided in both |
| Mixed S4 minus S4: NH-ORCA, DD-AVOCADO, S-ORCA, ORCA, Heter-CA | -46.0, -33.0, -21.0, -17.0, -17.0 | -47.0, -34.5, -17.0, -15.0, -15.0 (20) | Nothing |
| S-ORCA, S2 with moving obstacles | 98.3 / 90.0 | 95.0 / 75.0 (20) | SR is lower |
| NH-ORCA, free circles with 6, 8, 10, and 14 robots (SI) | 83.3, 82.5, 90.0, 100 | 95.3, 84.1, 97.9, 99.6 (100) | Only the one with 8 robots is difficult |
| NH-ORCA, S1a and S1c with obstacles | 93.6 / 60 and 97.1 / 60 | 91.6 / 48 and 91.9 / 51 (100) | The geometry costs more than this run shows |
| Hybrid-RL, circle of 8 robots with obstacles | 65.0 / 0 | 79.9 / 38 (100) | The largest difference of all the scenarios |
| DD-AVOCADO, S4 | 72.0 / 20.0 | 77.7 / 11.0 (100) | SR of this scenario needs 100 episodes |

## Calculation time

Median and 95th percentile of the decision of **the whole team**, in ms, in the free circles of S0 of this run (CPU, one method at a
time, 10 episodes each). The sensors and the observation are not included:

| Method | 6 robots | 8 | 10 | 14 |
|---|---|---|---|---|
| AVOCADO | 0.17 [0.24] | 0.22 [0.30] | 0.29 [0.43] | 0.43 [0.74] |
| ORCA | 0.29 [0.55] | 0.35 [0.45] | 0.44 [0.54] | 0.54 [0.62] |
| DD-AVOCADO | 0.29 [0.50] | 0.35 [0.51] | 0.43 [0.63] | 0.60 [0.94] |
| Heter-CA | 0.43 [0.68] | 0.51 [0.82] | 0.67 [1.03] | 0.82 [1.43] |
| S-ORCA | 0.44 [0.55] | 0.60 [0.71] | 0.81 [0.93] | 1.09 [1.25] |
| Hybrid-RL | 0.70 [1.36] | 0.73 [1.33] | 0.86 [1.63] | 1.10 [1.72] |
| NH-ORCA | 0.54 [0.64] | 0.68 [0.81] | 0.94 [1.14] | 1.33 [1.55] |
| DWA | 1.33 [1.84] | 1.86 [3.22] | 2.21 [2.78] | 2.94 [3.34] |
| HPSTN | 4.88 [6.68] | 5.61 [7.28] | 6.52 [8.16] | 7.97 [9.88] |

All of them fit in the step of 100 ms. Under noise AVOCADO and DD-AVOCADO use one simulator per robot and are slower (from 0.35 to 1.97 ms
and from 0.51 to 2.04 ms, S5 without noise and `_high`). Divide by the number of robots to compare with a decentralized execution. The
load of the machine was not controlled in this run; the medians are between 25% below and 16% above the ones measured before on an idle
machine (2 episodes).

## Suggested charts

The tables are in `output_dir/ANALYSIS_2026-12-01/` (not versioned): `by_scenario.csv` (one row per method and scenario, with the
intervals), `episodes.csv` (one row per episode), and `calculation_time.csv`. The positions of the robots of S4 and of the mixed S4 are in
`output_dir/ANALYSIS_2026-11-30/s4_final_positions.csv` (20 episodes, seven methods).

```python
import csv
import matplotlib.pyplot as plt

with open("output_dir/ANALYSIS_2026-12-01/by_scenario.csv", encoding="utf-8") as file:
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
| **G3** | Grouped bars, log or broken axis | `UNF_ep` in R14, S1a, S1b, and S1c, one panel per method | Geometry costs to S-ORCA, NH-ORCA, and DD-AVOCADO; kinematics does not | H1 |
| **G4** | Stacked bars at 100% | arrived, collided, and unfinished (`SI`, `COL_robots`, `UNF_robots`), one bar per method, panels S4 and mixed S4 | Who collides and who stops | H1, H3 |
| **G5** | Bars with Wilson intervals | Episodes with collision with a moving obstacle in S2 (`CC_dyn > 0` in `episodes.csv`), colored by what the method knows: velocity, successive scans, still | The cost of instantaneous occupancy | H2 |
| **G6** | Lines with intervals | x: level of noise; y: `CC` (left) and `SI` (right), one line per method | Three methods that degrade (ORCA, AVOCADO, NH-ORCA) and three that do not (S-ORCA, DD-AVOCADO, HPSTN) | H4 |
| **G7** | Map of S4 with points | Final positions of the unfinished robots, S4 and mixed S4 side by side, NH-ORCA and DD-AVOCADO | Against the wall or in the door (`s4_final_positions.csv`, `outcome` = unfinished; the door is at (6, 6)) | H3 |
| **G8** | Stacked bars at 100% | Composition of the frozen episodes: arrived, unfinished, only collided | Why FI is not a deadlock rate | H3 |
| **G9** | Heat map, methods by scenarios | `SI` (or `SR`) in the 25 scenarios | Overview, for the beginning of the chapter | all |
| **G10** | Lines, log axis | x: number of robots; y: `median_ms`, band up to `p95_ms` | Scaling of the calculation | S0 |
| **G11** | Box plot of the paired differences | `SI` (mixed S4 minus S4, same `seed`), one box per method | The distribution behind G2 | H1 |

Suggestions: always draw the interval (with 10 episodes it is wide), use the same color for the same method in all the figures,
separate holonomic from differential (shape of the marker), and state `n` in the caption: 10, except in G7.

## Problems and methods

Which problems the data shows, and which methods are interesting for each one:

| Problem | Shown by the data? | Interesting methods, and why | Reference to surpass | Not useful here |
|---|---|---|---|---|
| **P1 / H1** Geometry | **Yes**, strong: paired, 6 methods | **NH-ORCA** and **DD-AVOCADO** (largest fall, no more collisions), **S-ORCA** (also falls in S1), **ORCA** (pure case) | AVOCADO (-1.0 point) | Hybrid-RL (not sensitive), Heter-CA and DWA (fail in everything) |
| **P1 / H1** Kinematics | **Partly**: collisions only in HPSTN, infeasible commands only in holonomic methods | **HPSTN** (4 of 10 episodes with collision in S1c), **ORCA** (4.3 to 14.5% of infeasible commands) | DD-AVOCADO (0 in both) | NH-ORCA |
| **P2 / H2** Moving obstacles | **Yes**, in who takes them as still | **Heter-CA** (6 of 10, and 13 of 20 in the larger sample) | ORCA, AVOCADO, S-ORCA, and DD-AVOCADO (0 of 10, with the true velocity) | HPSTN (fails by the walls), DWA (fails without them) |
| **P3 / H3** Deadlocks | **Yes**, in S4, and in the door only in the mixed S4 | **DD-AVOCADO** and **NH-ORCA** (100% of the episodes with unfinished robots, most in the door), **S-ORCA** (100%, and 60% in the mixed corridor; the position in the mixed S4 was not measured) | AVOCADO (10%) | ORCA and Hybrid-RL (stop against the wall) |
| **P4 / H4** Noise | **Yes**, strong: paired, 3 methods | **ORCA**, **AVOCADO**, **NH-ORCA** (fall of 39 to 44 points) | DD-AVOCADO and S-ORCA (100%), and HPSTN (99%) | Heter-CA, DWA |
| **P4 / H4** Price of a fixed margin | **Yes** | **DD-AVOCADO** (100% in S5, 39.0% in the mixed S4), **S-ORCA** (100% and 41.0%) | AVOCADO in S4 | |

**Suggested set for the dissertation.** *DD-AVOCADO* is the most informative method: it shows the problems of H1, H3, and H4 in the
two directions. *NH-ORCA* confirms H1 and H4 with another planner and no calibration. *S-ORCA* repeats the price of a fixed margin
with another planner, and is the only one that locks in the mixed corridor. *AVOCADO* is the reference without
deadlocks and the victim of the noise. *ORCA* is the point estimate of H4. *Heter-CA* shows H2, and *HPSTN* is the learned
reference, robust to noise and fragile to kinematics and dead ends. *Hybrid-RL* contributes least: it is insensitive to the
factors and fails in its own way. *DWA* only shows that a method made for one robot does not work here.

## How to state it, and what not to state

| Can be stated (with the level of evidence) | Cannot |
|---|---|
| In the narrow passage, changing only the geometry of half of the fleet reduces the success of ORCA, S-ORCA, NH-ORCA, DD-AVOCADO, HPSTN, and Heter-CA by 17 to 46 points, without a measurable increase of the collisions (*isolated*) | That the individual representation solves it: no method of the benchmark has it |
| The two methods that take moving obstacles as still collide with them in 60 to 70% of the episodes; four of the five that receive the true velocity, in 0%, and NH-ORCA in 10% (*observed*) | That the LiDAR estimation is what is missing: nobody estimates it, and the methods differ in everything else |
| In the mixed S4 the conflicts are in the door, and in the homogeneous one against the wall (*observed*, in the measurement of 20 episodes) | That a priority would solve them: it was not tested |
| The noise of communication reduces ORCA, AVOCADO, and NH-ORCA by 39 to 44 points, by collisions between robots (*isolated*; 34 to 44 with the larger samples) | That adaptive margins are better than fixed ones: a fixed margin of 0.1 m already eliminates them in S5 |
| Nobody is good in S5 with `_high` noise and in the mixed S4 at the same time (*observed*) | That the cause of the trade-off is the margin: it is confounded with the kinematics (holonomic and differential) |

Other limits: with 10 episodes the intervals are wide (a rate of 90% is between 60% and 98%); the noise levels of LiDAR and
communication are not equivalent; the moving obstacles have one speed; S6 was not run; VO, RVO, and RL-RVO are not in this run; and ORCA,
AVOCADO, and DD-AVOCADO are calibrated while the others keep their authors' values. The list is in
[Threats to Validity](hypotheses.md#threats-to-validity).
