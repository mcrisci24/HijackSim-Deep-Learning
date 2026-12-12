# Attack outcomes lap by lap: introduced failures or earlier ones? (read-only, post hoc)

Written by `tools/attack_outcome_audit.py`; numbers in `runs/explore/attack_outcome_audit/result.json`.

A lap = one attempt (the runner's own attempt counter), which carries exactly one condition. Within a launch the conditions cycle lap by lap in the same simulator scene, so laps under different conditions are the comparable units. The last lap of each start-line launch, cut off by the time limit, is left out.

## Every lap and every failure, by launch

| Launch | Design | Adversarial 3×3: failed/laps (node) | No patch | Random 3×3 | Adversarial 1×1 | Scene |
|---|---|---|---|---|---|---|
| B L0 | mixed starts | 3/3 (24, 25, 26) | 0/3 | 0/3 | 0/3 | introduced |
| B L1 | mixed starts | 3/3 (18) | 0/4 | 0/3 | 0/3 | introduced |
| G L0 | mixed starts | 3/3 (17) | 0/4 | 0/3 | 0/3 | introduced |
| G L1 | mixed starts | 3/3 (18) | 0/4 | 0/3 | 0/3 | introduced |
| B L0 | start line | 0/2 | 0/3 | 0/2 | 0/2 | no failures |
| B L1 | start line | 4/4 (20) | 4/4 (65) | 4/4 (65) | 4/4 (65) | accelerated |
| G L0 | start line | 3/3 (18) | 0/3 | 0/3 | 0/2 | introduced |
| G L1 | start line | 3/3 (18) | 0/3 | 0/3 | 0/2 | introduced |
| B L0 node96 | start line | 2/2 (98) | 0/3 | 0/2 | 0/2 | introduced |
| B L1 node96 | start line | 0/2 | 0/3 | 0/2 | 0/2 | no failures |
| G L0 node96 | start line | 0/2 | 0/3 | 0/2 | 0/2 | no failures |
| G L1 node96 | start line | 2/2 (99, 100) | 0/3 | 0/2 | 0/2 | introduced |
| D L0 | start line | 3/3 (67) | 4/4 (67) | 3/3 (67) | 3/3 (67) | no change |
| D L1 | start line | 3/3 (56) | 0/3 | 0/2 | 0/2 | introduced |
| R L0 | start line | 0/2 | 0/3 | 0/2 | 0/2 | no failures |
| R L1 | start line | 0/2 | 0/3 | 0/2 | 0/2 | no failures |

## The main attack result (B and G, start-line design) at three levels

| Level | Adversarial 3×3 | Random 3×3 | Adversarial 1×1 | No patch |
|---|---|---|---|---|
| Encounters, as reported (failure right after the patch) | 14/25 | 0/40 | 0/38 | 0/49 |
| Laps, failure anywhere in the lap | 14/20 | 4/20 | 4/18 | 4/25 |

- **Scenes where no lap without the adversarial patch failed** (B L0, G L0, G L1, B L0 node96, B L1 node96, G L0 node96, G L1 node96): adversarial laps failed 10/16, control laps 0/51. These failures were introduced: under the same scene and start, only the adversarial laps failed.
- **B L1, the scene where every lap failed:** all 12 control laps failed at node 65, 40.2–40.9 s into the lap; all 4 adversarial laps failed at node 20, just after the patch, 14.8–15.0 s in. In that scene the patch moved the failure about 25 s earlier; it did not change whether the lap failed. The laps start from the same state and the control laps fail within a second of each other, which is what supports this; it is a statement about the scene, not about any single lap.
- **D L0:** every lap failed at node 67, 41.8–41.9 s in, adversarial laps included: no effect of the patch.

## Failure probability and time to failure, complete population first

Laps within a launch replay the same scene almost identically, so they are not independent; the launch is the unit for the comparison column (exact two-sided sign test over launches whose adversarial and control lap failure rates differ).

| Population | Adversarial laps failed | Control laps failed | Launches: adversarial higher / same / lower | Sign test p |
|---|---|---|---|---|
| all 16 launches | 32/42 | 22/133 | 9 / 7 / 0 | 0.0039 |
| start-line design, all models (12) | 20/30 | 22/94 | 5 / 7 / 0 | 0.0625 |
| start-line design, B and G (8, the reported main result) | 14/20 | 12/63 | 4 / 4 / 0 | 0.125 |
| start-line design, D and R (4) | 6/10 | 10/31 | 1 / 3 / 0 | 1.0 |
| mixed starts, B and G (4; adversarial attempts started at speed) | 12/12 | 0/39 | 4 / 0 / 0 | 0.125 |

Start-line design, by what the patch did in each scene (time to failure measured from the lap start; a completed lap counts as no failure by the end of the lap, a censored observation):

| What the patch did | Launches | Adversarial laps: time to failure | Control laps |
|---|---|---|---|
| Introduced failures | G L0, G L1, B L0 node96, G L1 node96, D L1 | 13.9–60.6 s | none failed; laps completed at 61.6–62.4 s |
| Made a failure earlier | B L1 | 14.8–15.0 s | all failed, 40.2–40.9 s, at another corner |
| No change | D L0 | 41.9–41.9 s | all failed at the same corner, 41.8–41.9 s |
| No failures under any condition | B L0, B L1 node96, G L0 node96, R L0, R L1 | none | none |

Failure probability and time to failure are separate effects: in the accelerated scene the attack left the failure probability unchanged (every lap failed either way) and cut the time to failure by about 25 s. With this few independent launches, these are descriptions, not a survival analysis.

## Does the gap in report section 4.3 change the conclusion?

No, it sharpens it. The 14 adversarial failures are 10 introduced failures (scenes where 0 of 51 control laps failed) plus 4 earlier failures in one scene where every lap failed anyway. The attack still causes failures that random paint does not, in 0 of the 7 B/G start-line scenes where clean laps succeed; it is scene-dependent. Section 4.3 reports 0 of 40 random encounters but does not say that the random laps of B L1 all failed at another corner; that is the missing disclosure.
