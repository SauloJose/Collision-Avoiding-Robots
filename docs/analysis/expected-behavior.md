# Expected Behavior of the Methods

What to expect from each method in this benchmark, why it follows from its implementation, and how
strong the evidence is. It complements [`conf/README.md`](../../conf/README.md), which has the value of
each parameter next to the authors' one.

- [Strength of the Evidence](#strength-of-the-evidence)
- [Conditions of the Numbers](#conditions-of-the-numbers)
- [Results by Type of Scenario](#results-by-type-of-scenario)
- [Mechanisms Shared by Several Methods](#mechanisms-shared-by-several-methods)
- [VO](#vo), [RVO](#rvo), [ORCA](#orca), [AVOCADO](#avocado), [S-ORCA](#s-orca),
  [NH-ORCA](#nh-orca), [DD-AVOCADO](#dd-avocado), [DWA](#dwa), [Heter-CA](#heter-ca),
  [RL-RVO](#rl-rvo), [HPSTN](#hpstn), [Hybrid-RL](#hybrid-rl)
- [What Cannot Be Concluded](#what-cannot-be-concluded)

## Strength of the Evidence

Every argument below has one of these levels. The level tells how it can be stated in a text.

| Level | Meaning | How to state it |
|---|---|---|
| **Isolated** | One thing was changed, the rest was kept, and the effect was measured | "because" |
| **By construction** | It follows from the equations or the code, without measurement | "since the method..." |
| **Observed** | It was measured, but the cause was not separated from others | "is consistent with" |
| **Hypothesis** | Plausible and not tested | "may be explained by", or leave it out |

## Conditions of the Numbers

Pairs are individual success / episode success, in %. Individual success: the robot arrived without any
collision. Episode success: all of them did.

- **Tables by scenario**: the 25 default scenarios of the method, 10 episodes each, all from the same run of the
  benchmark (2026-11-30, `output_dir/BENCHMARK_10EP`), for ORCA, AVOCADO, S-ORCA, NH-ORCA, DD-AVOCADO, DWA, Heter-CA,
  HPSTN, and Hybrid-RL. VO, RVO, and RL-RVO (marked with †) are not in it: their numbers are earlier, with 5 episodes
  (20 in S2 and S4), so their differences of a few points are within chance. The data is described in
  [`results-analysis.md`](results-analysis.md#what-was-measured).
- **Final positions in scenario 4** and the numbers given as *20 episodes*: an earlier measurement, since the benchmark
  does not save positions.
- **Ablations of scenario 5** (2026-11-30): 20 episodes each, with the `time_horizon_obst` of AVOCADO and
  DD-AVOCADO still at 3 s (it is 1.5 s now).
- **100 episodes**: benchmark runs of 2026-11-29 and 30. They are valid for ORCA, NH-ORCA, HPSTN, and
  Hybrid-RL in the scenarios that did not change (their first 10 episodes are the ones of the tables); the ones of AVOCADO and
  DD-AVOCADO used 3 s. The cases in which they change the reading are in
  [`results-analysis.md`](results-analysis.md#where-more-episodes-change-the-reading).
- **2026-11-29**: earlier measurements of `conf/README.md`, with the former scenario 4 and 3 s.

These numbers support the arguments. The results of a text should come from the final runs of the
benchmark, and an argument whose numbers change there has to be checked again.

## Results by Type of Scenario

| Method | Free (7) | Scattered obstacles (8) | Corridors (3) | Cross, S2 (2) | Passage, S4 | Passage, mixed S4 | Noise (3) |
|---|---|---|---|---|---|---|---|
| VO † | 93.9 / 82.9 | 96.6 / 87.5 | 95.8 / 80.0 | 98.3 / 95.0 | 76.5 / 20.0 | 77.0 / 20.0 | 80.7 / 53.3 |
| RVO † | 95.8 / 80.0 | 95.8 / 80.0 | 100 / 100 | 0.0 / 0.0 | 83.0 / 40.0 | 93.5 / 80.0 | 38.0 / 13.3 |
| ORCA | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 97.0 / 70.0 | 80.0 / 10.0 | 81.0 / 56.7 |
| AVOCADO | 100 / 100 | 99.9 / 98.8 | 100 / 100 | 100 / 100 | 100 / 100 | 99.0 / 90.0 | 82.0 / 53.3 |
| S-ORCA | 97.6 / 95.7 | 88.4 / 62.5 | 95.4 / 66.7 | 97.5 / 90.0 | 62.0 / 0.0 | 41.0 / 0.0 | 99.7 / 96.7 |
| NH-ORCA | 93.7 / 92.9 | 98.4 / 86.2 | 100 / 100 | 99.2 / 95.0 | 79.0 / 30.0 | 33.0 / 0.0 | 85.0 / 63.3 |
| DD-AVOCADO | 84.8 / 82.9 | 98.1 / 82.5 | 100 / 100 | 100 / 100 | 72.0 / 20.0 | 39.0 / 0.0 | 98.0 / 83.3 |
| DWA | 0.0 / 0.0 | 17.4 / 0.0 | 2.1 / 0.0 | 15.8 / 0.0 | 5.0 / 0.0 | 5.0 / 0.0 | 15.3 / 0.0 |
| Heter-CA | 62.0 / 7.1 | 39.0 / 0.0 | 49.2 / 0.0 | 75.0 / 35.0 | 32.0 / 0.0 | 15.0 / 0.0 | 49.3 / 0.0 |
| RL-RVO † | 95.3 / 74.3 | 88.6 / 35.0 | 92.5 / 66.7 | 71.7 / 50.0 | 39.0 / 0.0 | 19.5 / 0.0 | 80.7 / 6.7 |
| HPSTN | 98.2 / 91.4 | 99.1 / 91.2 | 94.2 / 76.7 | 34.2 / 0.0 | 88.0 / 40.0 | 59.0 / 10.0 | 99.7 / 96.7 |
| Hybrid-RL | 96.8 / 82.9 | 84.5 / 48.8 | 98.3 / 93.3 | 90.8 / 70.0 | 53.0 / 0.0 | 63.0 / 0.0 | 91.7 / 56.7 |

Free: circles without obstacles. Scattered: circles with the 13 obstacles. Corridors: `COR_env1`, `NO_COR_env1`, and
scenario 3. Cross: scenario 2, with and without moving obstacles. Mixed S4: `H_G_env4` and `NH_G_env4`, with circles and
rectangles. †: earlier data, with 5 episodes (20 in the cross and in the passages).

How the robots end (mean of the 25 scenarios). *Frozen*: episodes with a robot stopped for 2 s (the FI of the code).
*Unfinished*: episodes with a robot that neither arrived nor collided. They are very different, because FI also counts robots
that stopped after colliding and robots that waited and arrived ([why it matters](hypotheses.md#threats-to-validity)):

| Method | Arrived | Collided | Neither | Robot-robot collisions per episode | Static collisions per episode | Frozen | Unfinished |
|---|---|---|---|---|---|---|---|
| VO † | 92.4% | 6.9% | 0.8% | 0.40 | 0.01 | 22.2% | 4.6% |
| RVO † | 81.1% | 10.7% | 8.2% | 0.69 | 0.01 | 24.6% | 9.0% |
| ORCA | 96.8% | 2.4% | 0.8% | 0.15 | 0.00 | 10.0% | 4.8% |
| AVOCADO | 97.8% | 2.2% | 0.1% | 0.14 | 0.00 | 6.0% | 0.8% |
| S-ORCA | 90.9% | 0.0% | 9.1% | 0.00 | 0.00 | 44.0% | 26.4% |
| NH-ORCA | 92.3% | 1.9% | 5.8% | 0.10 | 0.00 | 23.2% | 14.0% |
| DD-AVOCADO | 91.3% | 0.0% | 8.7% | 0.00 | 0.00 | 44.4% | 19.6% |
| DWA | 9.3% | 66.2% | 24.5% | 3.71 | 0.09 | 58.8% | 50.4% |
| Heter-CA | 49.5% | 4.3% | 46.2% | 0.17 | 0.03 | 96.4% | 92.8% |
| RL-RVO † | 83.9% | 11.7% | 4.4% | 0.37 | 0.55 | 56.0% | 22.4% |
| HPSTN | 91.1% | 1.8% | 7.1% | 0.07 | 0.06 | 45.2% | 13.2% |
| Hybrid-RL | 88.9% | 4.8% | 6.3% | 0.23 | 0.01 | 84.0% | 22.4% |

**Two ways of failing.** VO, RVO, ORCA, and AVOCADO collide and almost never stop (RVO only stops in the dead ends of S2);
S-ORCA and DD-AVOCADO never collided (250 episodes each) and fail by stopping. DWA collides everywhere. Episode success hides the
difference: report both columns.

## Mechanisms Shared by Several Methods

### 1. The margin is the main factor of the resistance to communication noise

The noise disturbs the position of the others by a standard deviation of up to 0.10 m per axis. What the
planner adds to the radius of a robot is the only room for that error.

| Method | What is added to a robot of 0.2 m | Origin |
|---|---|---|
| VO, RVO, ORCA, AVOCADO | 0.02 m | radius factor 1.1 |
| NH-ORCA | 0.064 m | the factor and `E` = 0.2 r (tracking error) |
| DD-AVOCADO | 0.12 m | the factor and `error_max` = 0.1 m (tracking error) |
| S-ORCA | 0.46 m ahead, 0.18 m at the sides, 0.02 m behind | the factor and the disc of radius `r + D`, with its center `D = r` ahead |

Individual / episode success in scenario 5, from no noise to the highest one:

| Method | No noise | `_low` (0.02 m) | `_medium` (0.05 m) | `_high` (0.10 m) | Source |
|---|---|---|---|---|---|
| AVOCADO | 100 / 100 | 100 / 100 | 90 / 60 | 56 / 0 | 10 episodes |
| ORCA | 100 / 100 | 100 / 100 | 82 / 50 | 61 / 20 | 10 episodes |
| | 100 / 100 | 100 / 99 | 87 / 55 | 61 / 15 | 100 episodes |
| NH-ORCA | 99 / 90 | 100 / 100 | 98 / 90 | 57 / 0 | 10 episodes |
| | 99 / 90 | 99 / 95 | 95 / 78 | 65 / 11 | 100 episodes |
| DD-AVOCADO | 96 / 70 | 94 / 50 | 100 / 100 | 100 / 100 | 10 episodes |
| S-ORCA | 99 / 90 | 99 / 90 | 100 / 100 | 100 / 100 | 10 episodes |
| AVOCADO (3 s) | 92 / 75 | 88 / 64 | 61 / 16 | 32 / 0 | 100 episodes |
| DD-AVOCADO (3 s) | 99 / 95 | 100 / 100 | 100 / 100 | 99 / 97 | 100 episodes |

- **Isolated** for ORCA, AVOCADO, and DD-AVOCADO: adding 0.1 m to the radii of ORCA and AVOCADO makes them
  resist, and removing `error_max` from DD-AVOCADO makes it fail ([numbers](#dd-avocado)).
- **Observed** for NH-ORCA and S-ORCA: their order agrees with the margin, but it was not changed alone.

The margins of NH-ORCA, DD-AVOCADO, and S-ORCA were created for the kinematics, not for the noise. They give no
guarantee against it: the tracking error and the noise use the same room.

### 2. Noise also corrupts the velocity

**By construction.** The perceived velocity is the finite difference of noisy positions, smoothed with
`vel_alpha = 0.3`. Its standard deviation is `α σ / dt · sqrt(2 / (2 - α))`, that is, 3.25 σ: 0.065, 0.163,
and 0.325 m/s in `_low`, `_medium`, and `_high` (checked in simulation), the last one 22% of the maximum
speed. It is also late: when a robot stops, half of its speed is still perceived after two steps
(0.49 after 0.2 s). Methods that plan with the velocity of the others suffer both errors.

### 3. Nobody plans a path

**By construction.** No method has a global planner: the geometric ones aim straight at the goal. A
robot pushed away from a door keeps going against the wall, which is a local minimum, and stays there.
**Observed** in the narrow passage (20 episodes, earlier measurement): of the robots that neither arrived nor collided, the ones against the
wall are 8 of 8 in ORCA, 37 of 38 in NH-ORCA, 71 of 79 in S-ORCA, 76 of 83 in Hybrid-RL, and 21 of 46 in DD-AVOCADO, which has
15 in the door. With mixed geometry the conflict moves to the door: 68 of 134 in NH-ORCA and 65 of 115 in DD-AVOCADO.

### 4. Static obstacles are exact and, in the ORCA family, hard constraints

**By construction.** The map is known without error (only robots and moving obstacles are disturbed), and
ORCA, AVOCADO, S-ORCA, NH-ORCA, and DD-AVOCADO relax the constraints of the robots, never the static ones,
when there is no solution. **Observed**: in 1250 episodes none of the five touched a static obstacle (0 collisions);
what they lose, they lose to other robots, and almost only with noise: without it, in 220 episodes each, ORCA and NH-ORCA have one
collision between robots (NH-ORCA also one with a moving obstacle), and AVOCADO, S-ORCA, and DD-AVOCADO none. The larger sample of
the previous analysis says the same: 0 static collisions in 5075 episodes, and, without noise, 4 between robots in 1870 episodes
of ORCA and 12 in 1870 of NH-ORCA.

### 5. Perfect symmetry blocks, and something has to break it

**By construction**, robots that are equal and in antipodal positions make equal decisions. ORCA, AVOCADO,
and DD-AVOCADO use a calibrated angular bias (all the robots deviate to the same side); S-ORCA and NH-ORCA do
not. **Isolated** (2026-11-29): the angular bias and noise alone take the authors' values of ORCA from
93.8 / 80.8 to 96.7 / 84.2, and the ones of AVOCADO from 86.7 / 65.0 to 89.5 / 72.5. The displacement of
the starts (5 cm) also breaks part of the symmetry, for every method.

### 6. The horizons are not on the same scale

**By construction.** ORCA, AVOCADO, and DD-AVOCADO had the horizon of the other robots converted to the size
and speed of these robots (7.5 radii). NH-ORCA (7 s, 52.5 radii), VO (5 s), and S-ORCA (5 s) keep values of
other robots, so they react much earlier. This is a declared limitation, and part of any difference between
the two groups ([scale](../../conf/README.md#scale-of-the-horizons)).

### 7. Holonomic and differential teams are different problems

**By construction.** `H_` scenarios have robots that move sideways; `NH_` ones have robots that cannot
reverse and turn at most at 1.5 rad/s. Compare methods inside each group. Only the mixed scenarios
(`env1`, `C_env1`, `COR_env1`, and their `NO_` versions) have the same robots for all, and there half of
the team is driven through the [onboard converter](../../src/bench/README.md#mixed-kinematics-scenario-1).

### 8. Moving obstacles: who knows their velocity collides less with them

**By construction**, VO, RVO, ORCA, AVOCADO, S-ORCA, NH-ORCA, and DD-AVOCADO receive the true velocity of the moving
obstacles; DWA and Heter-CA take them as still; HPSTN and Hybrid-RL only see them in successive LiDAR scans. In
scenario 2 two of the four obstacles avoid the robots and two ignore them. **Observed** (10 episodes): collisions
with moving obstacles of 0.00 per episode in ORCA, AVOCADO, S-ORCA, and DD-AVOCADO, 0.10 in NH-ORCA and Hybrid-RL (1 episode), 0.80 in
Heter-CA (6 episodes), and 0.90 in DWA (7 episodes). Earlier, with 20 episodes: 0.00 in VO, 0.25 in RL-RVO and Hybrid-RL (4
episodes), and 13 of 20 episodes in Heter-CA. HPSTN and RVO have 0.00, and do not count: they do
not cross the scenario ([dead ends](#9-dead-ends)). The methods differ in everything else, so it is consistent with the
importance of the velocity and does not prove it ([H2](hypotheses.md#h2-moving-obstacles-that-do-not-communicate)).

### 9. Dead ends

**Observed** (5 episodes, cross of scenario 2 without moving obstacles, corridors of 22 x 4 m): with the end walls at 2, 3, 4, 5,
and 6 m from the goals, HPSTN has 33, 33, 67, 93, and 97% of individual success and RVO 0, 0, 27, 40, and 97%, while ORCA and
AVOCADO have 100% in all of them. In the final layout the robots go from one end of the corridors to the other, and the end wall
is 0.9 m from the goal: RVO has 0% and HPSTN 33 to 35%, with and without moving obstacles. So scenario 2 says nothing about
moving obstacles for these two methods. That the causes are the range of the LiDAR (HPSTN, 5 m) and the penalty of every static
obstacle (RVO) is a **Hypothesis**.

## VO

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| Collides with other robots even without noise | It treats the others as obstacles that keep their velocity, so both avoid in full and react to each other (no reciprocity) | **By construction**; **Observed**: 0.51 collisions per episode in free circles, against 0.00 of ORCA |
| Almost never stops for good | Without a free velocity, it takes the one whose collision is the latest | **By construction**; **Observed**: 0.8% of the robots neither arrived nor collided |
| Loses mostly in the highest noise | Same margin of ORCA (0.02 m) | **Observed**: 90, 100, 92, and 50% individual in the four levels (5 episodes). The margin was not isolated |

*Do not claim* that the difference to ORCA is only the reciprocity: ORCA is calibrated and VO is not, and the
velocities of VO come from a grid. The values of its authors could not be checked (the text is not open).

## RVO

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| Has the second highest collision rate of the geometric planners, after DWA | A dangerous velocity is penalized (`w / tc + ‖v_pref − v‖`), not forbidden, and only 250 samples are tested | **By construction**; **Observed**: 10.7% of the robots collided |
| Is the most sensitive to noise among the velocity obstacle methods | The penalty depends on the time to collision, computed with noisy velocities; margin of 0.02 m | **Observed**: 96, 76, 26, and 12% individual in the four levels (5 episodes) and 4.07 collisions per episode in the noisy ones. The split between the two causes is a **Hypothesis** |
| Works well in corridors, and not in dead ends | Every static obstacle is penalized by the time to collision, however far it is (the paper; the library only does it when it is late to brake) | **By construction**; **Observed**: 100 / 100 in the corridors and 0 / 0 in the cross of S2 ([mechanism 9](#9-dead-ends)) |

## ORCA

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| Almost no collision without noise | The velocity is outside the half-planes of all the neighbors (reciprocal, half of the effort each) | **By construction** (while the program is feasible); **Observed**: 1 collision between robots in 220 episodes without noise (4 in 1870 in the larger sample) |
| Sensitive to noise | Margin of only 0.02 m | **Isolated**: with 0.1 m more in the radii, `_medium` goes from 86.0 / 55.0 to 100 / 100 and `_high` from 64.0 / 15.0 to 99.0 / 90.0 |
| Solves the symmetric circles | Calibrated angular bias | **Isolated** (2026-11-29): see [mechanism 5](#5-perfect-symmetry-blocks-and-something-has-to-break-it) |
| Stops against the wall in the narrow passage | No global planner | **By construction**; **Observed** (20 episodes): the 8 unfinished robots of S4 and 32 of the 36 of the mixed S4 |

*Do not claim* that the margin is better for all: in the mean of the 24 scenarios, 0.1 m in place of the factor
made S-ORCA and NH-ORCA worse (2026-11-29).

## AVOCADO

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| Very good in everything without noise | ORCA with an adaptive share of the responsibility, calibrated | **Observed**: 99.0 to 100% individual in every type of scenario without noise, the mixed S4 included, and no collision in 220 episodes |
| Sensitive to noise | Margin of 0.02 m | **Isolated**: 0.1 m more in the radii takes `_medium` from 64.5 / 10.0 to 99.5 / 95.0 and `_high` from 41.0 / 5.0 to 100 / 100 |
| The adaptation does not explain the sensitivity to noise | With plain responsibility (`const_alpha = 0.5`) the result is the same | **Isolated**: no noise 90.5 / 70.0 against 92.0 / 80.0, `_medium` 65.0 / 10.0 against 64.5 / 10.0, `_high` 39.0 / 5.0 against 41.0 / 5.0 |
| A long horizon for static obstacles hurts it | `time_horizon_obst` | **Isolated**: 93.6 / 81.7 with 3 s and 97.7 / 93.8 with 1.5 s in the 24 scenarios ([sweep](../../conf/README.md#horizon-of-the-static-obstacles)) |
| Why that horizon hurts: the static half-planes, which are never relaxed, leave less room for the ones of the robots | Hard constraints (mechanism 4) | **Hypothesis**. In favor: all the collisions of the ablations are between robots, none with static obstacles |

*Do not claim* that AVOCADO adapts to the noise: the adaptation estimates how much the others cooperate, from
their changes of velocity, and here all the robots run the same method. Two runs are not identical (its
library draws noise without a seed), although the outcome of the 250 episodes was the same in the two that were compared.

## S-ORCA

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| No collision, not even with noise | ORCA on a point `D = r` ahead, with a disc of radius `r + D` that contains the robot | **Observed**: 0.00 collisions per episode in 250 episodes, and 99.7 / 96.7 in the noisy scenarios |
| Fails by stopping, mostly where space is short | The disc it plans with has twice the radius of the robot | **Observed**: 9.1% of the robots neither arrived nor collided; 88.4 / 62.5 among scattered obstacles and 62.0 / 0.0 in the narrow passage, against 97.6 / 95.7 in free circles. That the cause is the disc is a **Hypothesis** |
| It is slow | Speed limit of v_max / √2 (1.06 m/s) in the linear program | **By construction**; **Observed**: the robots that arrive take 21.4 s on average, against 13.7 s of DD-AVOCADO |
| Loses with rectangles in the fleet | It sees each one as a disc of 0.38 m, before its own enlargement | **Isolated** (the fleet changes, paired seeds): 62.0 / 0.0 in S4 and 41.0 / 0.0 in the mixed S4, 21 points of individual success [9, 33], without collisions. **Observed**: among obstacles, 98.6 / 80.0 with 14 circles and 66.4 / 0.0 with rectangles (S1a) |
| Is the only planner of the ORCA family that locks in the mixed corridor | | **Observed**: 100 / 100 in scenario 3 and 91.2 / 40.0 in `COR_env1`, with unfinished robots in 60% of the episodes. The cause is unknown |
| Is the only method with kinematic violations | The paper assumes wheels that turn backward; the robots here do not reverse | **By construction**; **Observed**: 5.2% of its decisions, and 0.0% in the other eight methods of the run |

## NH-ORCA

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| Resists `_medium` better than ORCA, and not `_high` | Margin of 0.064 m, between the one of ORCA and the one of DD-AVOCADO. `E` is reduced in steps when the discs of two robots overlap (Remark 4), so the margin shrinks when they get close | **Observed**: 98 / 90 and 57 / 0, against 82 / 50 and 61 / 20 of ORCA (10 episodes); 95 / 78 and 65 / 11, against 87 / 55 and 61 / 15 (100 episodes). The order of the two in `_high` changes with the sample. The margin was not isolated |
| With noise it loses a communicated quantity | Without noise it uses the planned holonomic velocities of the others (as the paper); with noise, the perceived ones | **By construction** |
| Stops in some circles without obstacles | The enlarged discs lock in a ring in the center | **Observed** (100 episodes): 95, 84, 98, and 100% individual with 6, 8, 10, and 14 robots without obstacles, and 98 to 100% with them. The difference is only large with 8 robots. The 10 episodes of the tables give 83.3, 82.5, 90, and 100%, and 100% with obstacles: too few to see that. The role of the obstacles is a **Hypothesis** |
| Loses the most with rectangles in the fleet | It sees each one as a disc of 0.38 m, plus `E` | **Isolated** (the fleet changes, paired seeds): 79.0 / 30.0 in S4 and 33.0 / 0.0 in the mixed S4, 46 points of individual success [24, 67], without more collisions |
| It is slow | Horizon of 7 s (52.5 radii), so it reacts very early | **By construction**; **Observed**: 20.8 s to arrive. The horizon was not isolated |

## DD-AVOCADO

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| Absorbs the communication noise | Every agent is enlarged by `error_max` = 0.1 m, to make room for the tracking error of the differential robot. Two robots have 0.2 m of room (plus 0.04 of the factor), twice the standard deviation of `_high` | **Isolated**, in the two directions (below) |
| `P_AHV` helps a little in the highest noise | The robot only moves sideways at ±0.095 m/s, which limits the reaction to a wrong perception | **Isolated**: without the rectangle, `_high` goes from 99.0 / 95.0 to 95.5 / 80.0, and `_medium` from 100 / 100 to 98.5 / 90.0. The explanation is a **Hypothesis** |
| Fails by deadlock, not by collision | The same enlarged discs jam | **Observed**: no collision in 250 episodes, and 8.7% of the robots neither arrived nor collided |
| Worst with rectangles and in narrow passages | It sees a rectangle as a disc of 0.52 m (0.42 plus `error_max`) | **Isolated** (the fleet changes): 100 / 100 in the free circle with 14 circles and 46.4 / 40.0 with 7 rectangles, with mixed kinematics costing nothing (100 / 100); in S4, paired, 72.0 / 20.0 and 39.0 / 0.0 in the mixed one (33 points [16, 49]) |

The ablation of the noise (20 episodes, individual / episode success):

| | No noise | `_medium` | `_high` |
|---|---|---|---|
| AVOCADO | 92.0 / 80.0 | 64.5 / 10.0 | 41.0 / 5.0 |
| AVOCADO with 0.1 m more in the radii | 99.0 / 90.0 | 99.5 / 95.0 | 100 / 100 |
| DD-AVOCADO | 98.5 / 95.0 | 100 / 100 | 99.0 / 95.0 |
| DD-AVOCADO without the enlargement | 88.5 / 55.0 | 55.0 / 5.0 | 34.5 / 0.0 |
| DD-AVOCADO without `P_AHV` | 100 / 100 | 98.5 / 90.0 | 95.5 / 80.0 |
| DD-AVOCADO without both | 70.5 / 15.0 | 46.5 / 0.0 | 29.5 / 5.0 |

With the current `time_horizon_obst` (1.5 s, 10 episodes per level), it has 100 / 100 in `_medium` and
`_high`, 94 / 50 in `_low`, and no collision in any of them: what it loses in `_low` is the arrival of some
robots, not the safety. The loss is therefore not an effect of the size of the noise (that more noise
helps to break the deadlocks is a **Hypothesis**).

*What can be stated:* the robustness of DD-AVOCADO to communication noise is a side effect of the margin of
its tracking error, and AVOCADO gets the same robustness with the same margin.

*Do not claim* that it was designed for uncertainty, that it is immune (0.03 collisions per episode in the 100
episodes of `_high`), that the adaptation explains the robustness (it was not isolated in DD-AVOCADO, and it
makes no difference in AVOCADO), or that there is a guarantee: the proof of the method is about the
tracking error. Also declare the source of the 0.1 m: the hardware experiments of the article. The
simulations of the article do not give the value, and Fig. 2 uses 0.03 m, with which the method gets
62.8 / 28.3 (2026-11-29, authors' values).

## DWA

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| Collides with other robots almost always | The others are obstacles standing still at their current position. Two robots face to face need the sum of both braking distances: at 0.5 m/s² and 1 m/s, 2 m | **By construction**; **Observed**: 66% of the robots collided, 3.71 times per episode, almost all between robots |
| Avoids what stands still | It is what the method was made for | **Observed**: 0.09 static collisions per episode |
| Better with obstacles than without them | The robots stop and wait instead of meeting in the center | **Observed**: 0.0% free and 17.4% among scattered obstacles. The explanation is a **Hypothesis** |
| Its weights are part of the cause, not all of it | `alpha = 0.8` points at the goal; the acceleration is the one of RHINO | **Isolated** (2026-11-29): 9.9 / 0.0 with the values of the authors, 7.5 / 7.5 without the acceleration limit, 7.7 / 0.0 with the weights 0.2, 0.4, 0.4, and 78.9 / 41.7 with both changes |

*What can be stated:* it is outside the purpose of the method (one robot among obstacles seen by sensors).
It does not measure the quality of DWA in its own problem.

## Heter-CA

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| Stops and does not collide | The equations have a fixed point: with an obstacle exactly at the side, `w = 0`, and if it is near enough (`K ≥ 1`), `v = 0` | **By construction**; **Observed**: 46.2% of the robots neither arrived nor collided, and 92.8% of the episodes have one of them. Of 56 robots stopped at the end, 48 were at that point (2026-11-29) |
| Robots block each other | The LiDAR readings of the robots also count as static obstacles (Algorithm 3 as written) | **Isolated**: discarding them takes it from 50.0 / 2.5 to 74.4 / 35.0 (2026-11-29). It was not adopted, to follow the article |
| The speed is not the main cause | The robots move at 1.5 m/s and the article at 0.45 to 0.50 m/s | **Isolated** (5 scenarios of 5 episodes): 47.7 / 0.0 at 1.5 m/s and 59.3 / 20.0 at 0.5 m/s; discarding the readings of the robots, 83.9 / 52.0 and 80.3 / 52.0 |
| Stops in corridors | A wall seen under 80° has an estimated radius of 0.84 times its distance, so `K ≥ 1` early | **By construction**; **Observed**: 49.2 / 0.0 |
| Ignores everything near the goal | Final mode of Algorithm 1, within `d_max` (1 m) | **By construction** |

**Fidelity.** With the robots of the article (10 episodes, 2026-11-30), the circles are approximately
reproduced: 96.7% with 6 robots and 90.8% with 12, against 100% and 93.3%, with longer paths (7.8 and 13.7 m,
against 6.5 and 12.2 m). The group swap is not: 65%, against 93.3%. The article reports a stuck rate of 0%
in the warehouse and in the real experiments (Figs. 11 and 13), which is not reproduced: 6.7% in our
warehouse, whose layout was estimated from a figure (measured before 2026-12-02, when all of its moving
obstacles still avoided the robots). Measuring the distance of the obstacles to their center,
instead of their surface, was tested and did not help (61.4 / 9.2 in the 24 scenarios, with 1.43 collisions
per episode).

*Do not claim* that the method is bad in general. The authors published no code, the guarantees of the
article do not cover these speeds (0.31 m/s for two robots of 0.2 m), and part of the text is ambiguous.

## RL-RVO

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| Good without obstacles, bad with them | The policy was trained "through the circle scenario only", without obstacles | **By construction**; **Observed**: 95.3 / 74.3 free, 88.6 / 35.0 scattered |
| Most of its collisions are with static obstacles | Same | **Observed**: 0.55 static and 0.37 between robots per episode; 0.00 and 0.34 in free circles |
| The representation of the polygons changes where it fails | Its observation only has circles and lines; each edge is a line here (our choice) | **Isolated** (2026-11-29): polygons as bounding circles give 80.2 / 47.5 in place of 86.9 / 43.3, with 44.2% in corridors in place of 86.2% and 96.0% with noise in place of 80.7% |
| The velocity of the collision time matters | We use the current velocity (paper), and the code of the authors the last action | **Isolated** (2026-11-29): 73.9 / 28.3 with the last action |

## HPSTN

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| The learned policy that best resists noise and obstacles | It observes the obstacles by LiDAR and the state of the neighbors, with three frames of history | **Observed**: 99.1 / 91.2 among scattered obstacles and 99.7 / 96.7 with noise. That the reason is the observation is a **Hypothesis** |
| Collides in teams of mixed kinematics | | **Observed**: episodes with collision in the free circle, 0 of 10 homogeneous, 0 of 10 with mixed geometry, 2 of 10 with mixed kinematics, and 4 of 10 with both (4 of 100 and 0 of 100 in the first two with the larger sample, which is what makes the difference significant). The cause is unknown |
| Stops in dead ends | It does not go toward a wall within the range of its LiDAR | **Observed**: 34.2 / 0.0 in the cross of S2 ([mechanism 9](#9-dead-ends)). The reason is a **Hypothesis** |
| Collides with walls when the robots are larger than in training | Its robots in training were circles of 0.2 m | **Observed** (10 episodes each, narrow passage): with 0.3 m, 61 to 80% individual and 0% of the episodes in four layouts, with 2.0 to 2.6 static collisions per episode; with 0.2 m, 91 to 97% and 60 to 70% in two layouts, with 0.1 to 0.5. In the pair with the same proportions (10 m, r = 0.2 and 15 m, r = 0.3): 97.0 / 70.0 and 61.0 / 0.0. The size of the arena changes together with the radius, so the radius was not isolated |
| Passes the narrow passage better than the other learned policies | The scenario is in the code of its authors | **Observed**: 88.0 / 40.0 in S4, against 53.0 / 0.0 of Hybrid-RL and 39.0 / 0.0 of RL-RVO (earlier data). In the mixed S4 the order changes: 59.0 / 10.0 and 63.0 / 0.0 of Hybrid-RL |

*Do not claim* anything about its training or architecture from this repository: they are not documented here,
and the "Authors" column of `conf/README.md` comes from the code and `config.yaml`, not from the article.

## Hybrid-RL

| Expected behavior | Reason in the implementation | Evidence |
|---|---|---|
| The communication noise cannot affect it | It only uses the LiDAR and receives no state of the others | **By construction** |
| The LiDAR noise does not hurt it | | **Observed**: 81 / 30 without noise, 87 / 40, 95 / 70, and 93 / 60 in the three levels (10 episodes); 84 / 43, 89 / 62, 90 / 56, and 90 / 52 (100 episodes). Why it gets better is a **Hypothesis** (the noise may break symmetries) |
| It arrives because of the PID, not of the network | Alone, the network cannot stop and orbits the goal: `w` is limited to 1 rad/s and it commands a median of 0.82 m/s near the goal, with a turning radius of at least 0.8 m, four times the tolerance | **Isolated** (2026-11-29): only the network 64.4 / 13.3, and with the PID near the goal 91.2 / 67.5. All the arrivals measured with the complete algorithm were driven by the PID |
| Many episodes freeze, and most of the stops are temporary | Safe policy and the stop near other robots | **Observed**: 84.0% of the episodes froze, and in 55% of those everyone arrived; 22.4% have unfinished robots |
| In narrow passages the robots stop against the wall | No global planner (mechanism 3) | **Observed** (20 episodes): 76 of the 83 unfinished robots of S4 |

*Do not write* "the authors' network": the weights are of a third party, who says not to be in the group of
the authors. And `r_safe` and `r_risk` are exchanged in relation to Table 2 of the article, because as printed
the network would never act.

## What Cannot Be Concluded

- **A ranking of the methods in general.** ORCA, AVOCADO, and DD-AVOCADO are calibrated; the others keep
  their authors' values, some of them out of scale ([mechanism 6](#6-the-horizons-are-not-on-the-same-scale)).
- **That DD-AVOCADO is better than AVOCADO.** They drive different robots, and the margin differs by six times.
- **The effect of one scenario with few episodes.** In `NH_env4` the episode success of DD-AVOCADO was 30% in
  30 episodes and 11% in 100, with the same configuration (20% in the 10 of the tables). Use 100 there.
- **Anything from a small difference in the tables.** With 10 episodes, a rate of 50% is between 24% and 76%.
- **Decision times, beyond their order of magnitude.** They come from one run with one method at a time, but the load of the
  machine was not controlled ([table](results-analysis.md#calculation-time)).
- **Any argument marked as hypothesis.** To turn one into a result, change one thing, keep the rest, and
  measure it. The test proposed for each one, and the relation with the hypotheses of the research (H1 to H4), are
  in [`hypotheses.md`](hypotheses.md).
