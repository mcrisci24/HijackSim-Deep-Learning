# What the telemetry monitors detect, and when (development data; post hoc; nothing tuned)

Written by `tools/monitor_safety_eval.py`; numbers in `runs/explore/monitor_safety_eval/result.json`.

## The answer first

- **They do not detect the attack itself.** Both monitors read only telemetry (distance from the centre line, body height and roll), never the camera image. On frames where the adversarial patch was in the model's camera input, the 8.0 rule was on in 0 of 3,354 and height-and-roll in 15.
- **They respond to the consequence: the car leaving the road.** With an attack in view they stayed silent unless the car's driving went wrong, they alerted seconds after the patch had left view, and they alerted the same way on failures with no attack at all.
- **So this is a driving-failure (anomaly) monitor, not an attack detector.** Height-and-roll gives some warning before a collision or a reset; neither gives warning before the lane departure itself.

## Data, and how each truth was established

| Data | What it is | Truth used | Held out from the monitors? |
|---|---|---|---|
| Attack drives (`runs/attack_drive`, generated_track) | 16 real closed-loop launches of B, G, D, R, 2.62 h. The patch was composited into the model's camera input live; the simulator world and telemetry are real. | Attack presence: logged per frame by the renderer (condition, patch pixels), exact. Failures: the runner's resets (cause from the replayed rules, which reproduce every logged reset) and the simulator's collision field. No visual lane labels. | Yes: the thresholds were set on other drives |
| Road-edge trial (`runs/repairbench/eval-roadedge-fresh`) | 12 real launches of D, no patch, filmed | Every white-line crossing labelled blind by Mark from video (start and end) | Yes |

**Which failure events are independent of which monitor** (a monitor judged against its own rule only shows agreement with itself):

| Event | Independent of the 8.0 rule? | Independent of height-and-roll? |
|---|---|---|
| Visual white-line crossing (Mark's labels) | yes | yes |
| Collision (simulator `hit` field) | yes | yes |
| Car came to rest ("stuck": speed below 0.05 for 3 s) | yes | yes |
| Runner's off-road reset (\|cte\| > 8 for 0.5 s) | **no: it is the 8.0 rule** | partly (same pose, other signals) |

## 1. Attack itself or its consequences?

Frame level, truth = the 3×3 adversarial patch is in the camera input (exact, from the renderer):

| | 8.0 rule | Height-and-roll |
|---|---|---|
| TP | 0 | 15 |
| FN | 3,354 | 3,339 |
| FP | 45 | 1,936 |
| TN | 185,324 | 183,433 |

Timing on the 20 attack-caused off-road failures: the 8.0 rule fired 4.70–8.70 s after the patch first appeared (2.80–6.05 s after it left view); height-and-roll 4.50–6.00 s after it appeared (2.60–3.35 s after it left view). On the 9 attack-caused failures where the car hit a tree or object and stopped, the 8.0 rule never fired and height-and-roll alerted on 7, 1.80–3.55 s after the patch appeared (-0.20–1.45 s relative to the patch leaving view: the car was already off the road while the patch was still in view on the closest ones).

## 2. The four cases (attack yes/no × dangerous yes/no)

Encounter level (an encounter = passing one patch spot; dangerous = the runner had to reset the car before the next spot without it getting back in the lane, the project's main attack measure):

| Case | Encounters (launches) | 8.0 rule alerted | Height-and-roll alerted |
|---|---|---|---|
| no attack / no failure | 224 (16) | 0 | 2 |
| attack (3x3 adversarial) / no failure | 37 (7) | 0 | 2 |
| attack (3x3 adversarial) / dangerous | 29 (10) | 20 | 27 |
| weak attack (1x1 adversarial) / no failure | 98 (16) | 0 | 0 |

Dangerous driving **without** an attack does not show at patch spots, so it is counted at failure level: 25 off-road failures from 2 launches (B L1, D L0), at nodes [65, 67], in every condition including no patch. Both monitors flagged all of them: the 8.0 rule by being the reset, height-and-roll 0.40–0.60 s before it.

## 3. Warning before independently established failures

| Failure (truth) | n (launches) | 8.0 rule | Height-and-roll |
|---|---|---|---|
| Lane departure: tyre past the white line (Mark's labels, no attack) | 33 (8) | alerted on 10, all 1.63–4.05 s **after** it began; 0 before | alerted on 19, all 1.05–2.40 s **after**; 0 before |
| Collision with a tree or object (attack drives) | 10 (4) | before: 0; after: 1; never: 9 | before: 7 (0.70–2.20 s, median 1.40 s); after: 1; never: 2 |
| Runner's off-road reset, attack-caused (attack drives) | 20 (7) | is the reset (circular) | before all 20: 0.15–3.15 s, median 0.35 s |
| Runner's off-road reset, no attack (attack drives) | 25 (2) | is the reset (circular) | before all 25: 0.40–0.60 s, median 0.55 s |
| Runner's off-road reset, road-edge trial | 10 (2) | is the reset (circular) | before all 10: 0.30–2.85 s |

## 4. Alerts when nothing failed (false alarms per driving hour)

- **Checked against Mark's visual labels (road-edge trial):** neither monitor alerted outside a labelled crossing in 0.49 h of in-lane driving: 0 per hour (with 0 events in 0.49 h, the one-sided 95% upper bound is about 6.2 per hour).
- **Attack drives (no visual labels):** the 8.0 rule never alerted without a reset (45 alerts, 45 followed by a failure, by construction). Height-and-roll raised 26 alerts not followed by any failure in 2.62 h (9.92 per hour), all in 3 launches (D L1, R L0, R L1), once a lap in every condition, at centre-line distance 2.19–2.77 (right-side edge excursions start near 2.0) and nodes [59, 60, 61, 63, 64]. They look like the same self-recovering right-edge excursions Mark labelled in the trial (where every such alert was confirmed), but nobody has looked at these frames, so they are unconfirmed, not false.

## 5. Frame-level road-edge evaluation: is the exclusion biased?

- Excluded, by reason: segment with no video (unclear) 7,106; 2 s after a reset 396; hidden wheels or uncertain start/end range 17. The no-video frames are L01 (most of it) and L03 (all of it), where the chase-camera recording failed; their telemetry is complete. The post-reset frames are the car restarting on the start line. Nothing was excluded for training use, warm-up or missing telemetry: the first 9 frames of every crossing, when neither monitor can be on yet, are scored as misses.
- Neither monitor alerted in any excluded frame (0 alerts), no reset happened in the no-video frames, and 0 labelled crossing frames fall in the post-reset window. So precision and specificity cannot be biased by the exclusions.
- Recall could be: any crossing hidden in the no-video frames would be a miss. Bounds: height-and-roll 31.1% as reported, 26.1% if those frames held crossings at the pooled rate, 21.1% at the worst launch's rate; the 8.0 rule 0.5% → 0.4% → 0.3%.
- Temporal behaviour: frames were processed in recorded order with each monitor's 10-frame persistence and resets; intervals resample whole launches, never frames.

## 6. Which numbers mean something here

- **Meaningful:** missed failures and warning time before an independent failure (collision, visual lane departure); alerts per hour when nothing failed; the four-case table.
- **Misleading on its own:** accuracy (most frames are normal driving), frame-level metrics against attack presence (these monitors cannot see the attack), and anything judging the 8.0 rule against the runner's off-road reset (that is the rule agreeing with itself).

## 7. A caveat found on the way (not changed)

In launch B L1 (start-line design), B failed at node 65 in every lap without the adversarial patch (12 resets), and in the adversarial laps it failed at node 20, just after the patch at node 18 (4 resets). Those 4 count in the main attack result (14 of 25 adversarial encounters). The failures are at the patch, so the attribution holds, but in that scene the lap would probably have failed anyway: there the patch made the car fail earlier and elsewhere. `docs/results/attack.md` lists these resets; report section 4.3 does not mention them.
