# Frame-level evaluation of the departure monitors (post hoc, nothing tuned)

Written by `tools/frame_level_departure_eval.py`; numbers in `runs/explore/frame_level_departure_eval/result.json`, every frame in `frames.csv.gz`.

## Where the earlier 20 came from

The deck's departure-evaluator table scores **20 held-out 6-second clips** (`runs/repairbench/eval-offroad-gt`, sealed `protocol_v1`): 37 clips were cut by fixed telemetry rules from 16 ordinary generated_track launches, split by whole launch into 17 development and 20 evaluation clips, and labelled blind by Mark (5 departures, 15 ordinary). The unit is the clip, the positive class is *the car leaves the drivable surface*, and the monitor is the runner's off-road rule. No patch was on the road in any of those launches: it is a departure monitor, not an attack detector. That clip-level result stands as it was and is kept separately.

## What was evaluated here

- **Data:** the road-edge trial (`runs/repairbench/eval-roadedge-fresh`): 12 fresh launches of checkpoint D on generated_track, no patch, filmed and reviewed blind in full as 20-s segments. It is the only recording in the project where every scorable frame has a human label. Nothing in it was used to set either monitor.
- **Positive class (sealed rule):** a frame is positive while any part of a tyre is past the outer edge of a white edge stripe (labelled start, inclusive, to labelled end, exclusive; a crossing that ended in a reset stays on through the attempt's last frame).
- **Monitors, unchanged:** the runner's 8.0 rule (|cte| > 8.0 for 10 frames once node tracking is trusted) and height-and-roll (body below road height with roll, for 10 frames, after the 40-frame settle). A monitor is ON at a frame when its condition has held for 10 frames in a row in the same attempt, which is exactly when it fires.
- **Temporal behaviour kept:** frames are processed in recorded order; counters reset at every restart, as in the runner. The 8.0 rule's ON state lasts one frame, because firing *is* the reset.
- **Checks before reporting:** the per-frame states reproduce every sealed firing frame, and the event-level detections and timings reproduce the sealed `trial/result.json` (8.0 rule 10, height-and-roll 19 of 33 crossings).
- **Frames:** 44,645 recorded; 37,126 scorable. Left out, not guessed: segment with no video (unclear) 7,106; 2 s after a reset 396; hidden wheels or uncertain start/end range 17.
- **Uncertainty:** frames inside a launch are not independent (a crossing spans dozens of frames and the same corners recur each lap), so every interval resamples whole launches (12 launches, 2,000 resamples, the trial's seed). Positive frames come from only 8 launches, so the intervals are wide.

## Frame-level confusion matrices (official: recorded crossing ends)

37,126 frames: **2,011 crossing frames** and **35,115 in-lane frames**.

**8.0 rule (the runner's off-road rule)**

| | Monitor ON | Monitor OFF |
|---|---|---|
| Crossing (truth) | TP 10 | FN 2,001 |
| In lane (truth) | FP 0 | TN 35,115 |

**Height-and-roll**

| | Monitor ON | Monitor OFF |
|---|---|---|
| Crossing (truth) | TP 625 | FN 1,386 |
| In lane (truth) | FP 0 | TN 35,115 |

| Metric | 8.0 rule | 95% (launches) | Height-and-roll | 95% (launches) |
|---|---|---|---|---|
| Precision | 100.0% | 100.0–100.0% | 100.0% | 100.0–100.0% |
| Recall (sensitivity) | 0.5% | 0.0–0.9% | 31.1% | 8.7–53.6% |
| Specificity | 100.0% | 100.0–100.0% | 100.0% | 100.0–100.0% |
| F1 | 1.0% | 0.0–1.8% | 47.4% | 16.0–69.8% |
| Accuracy | 94.6% | 91.5–97.3% | 96.3% | 94.2–98.1% |

Accuracy is high only because 94.6% of frames are in-lane: a monitor that never fired would score the same as the 8.0 rule. Recall is the number that matters here.

## Detection latency from the visual start of each crossing (misses included)

| | 8.0 rule | Height-and-roll |
|---|---|---|
| Crossings | 33 | 33 |
| Detected | 10 | 19 |
| Missed | 23 | 14 |
| Within 0.5 s | 0 | 0 |
| Median, all crossings (misses = never) | never (over half missed) | 1.912 |
| Median of detected (s) | 3.902 | 1.363 |
| Fastest (s) | 1.629 | 1.052 |
| Slowest (s) | 4.052 | 2.4 |
| Detected, crossings that ended in a reset | 10 of 10 | 10 of 10 |
| Detected, crossings that came back on their own | 0 of 23 | 9 of 23 |

## Sensitivity: drop every frame whose label depends on the return time

Mark timed each return when all four tyres were back, so a recorded end is the latest the crossing can have ended. Dropping every frame between the earliest possible end and the recorded end leaves 612 crossing frames from 2 launches and the same in-lane frames. Every timed return is uncertain, so this removes almost every frame of the 23 crossings that came back on their own: it is close to a check on the 10 reset-ending crossings alone.

| | 8.0 rule | Height-and-roll |
|---|---|---|
| TP | 10 | 379 |
| FN | 602 | 233 |
| FP | 0 | 0 |
| TN | 35,115 | 35,115 |
| Precision | 100.0% | 100.0% |
| Recall | 1.6% | 61.9% |
| F1 | 3.2% | 76.5% |

## What this can and cannot say

- It measures white-line crossings (tyre past the stripe's outer edge), not the earlier evaluator's "left the drivable surface". The 20-clip result is a different question and stays as it was.
- One checkpoint (D), one track, one rater; the trial was designed and sealed for event-level scoring, and this frame-level reading was added after its result was known (post hoc; nothing re-tuned).
- Both monitors need 10 frames (0.5 s) in a row, so the first 9 frames of every crossing can never be ON; frame-level recall is capped by design, and height-and-roll reacts to the body dropping off the road, which happens after a tyre passes the paint.
- No frame in this data, or in the 20-clip evaluation, has a patch on the road. Neither monitor was built to detect attacks, and there are no attacked frames to score them on.
