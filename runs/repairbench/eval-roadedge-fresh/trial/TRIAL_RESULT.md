# Road-edge trial v3: result (scored once, 2026-11-28 03:24 UTC)

**Point first.**
- **No timely warning.** Neither rule alerted within 0.5 s of the visual start of any of the 33 crossings.
  - *How late.* Every detection came at least 1.05 s after the start (1.15 s among first attempts, where alignment
    was checked).
  - *Why the return timing can't change this.* Timing is measured from the start, and an earlier true return could
    only remove matches, never add a timely one.
  - *Why alignment can't change it either.* The smallest gap, 1.05 s, is more than the 0.5-s window plus the 0.25-s
    alignment tolerance.
  - *What made it measurable.* Mark's blinded hand labels give the visual start of every crossing.
- **Crossings that came back on their own (23).**
  - The 8.0 rule detected 0.
  - Height-and-roll had 9 official matches, all late (1.36–2.40 s after the start) and all sensitive to the
    return-time assumption.
  - Whether a tyre was still beyond the stripe when those alerts fired is unresolved in the sealed result.
    *Supplementary frame check (below):* in all 9, a tyre was still past.
- **Crossings that ended in a reset (10, from 2 launches).**
  - Both rules detected all 10. For the 8.0 rule this happens by construction: the runner's off-road reset is the
    8.0 rule.
  - Height-and-roll fired before the 8.0 rule on every one.
- **False alerts.** Zero for both rules is the official count, using the recorded return times. Under the
  earliest-end assumption, 30 height-and-roll alerts would be false (0.97 per scorable minute). *Supplementary
  frame check:* 0 of those 30 are confirmed false, and at most 12 are unresolved.

**For the results slide** (Mark's wording):
- **Headline:** "Neither telemetry rule gave a timely warning across 33 visually confirmed white-line crossings."
- **Then credit height-and-roll for what it did show.** It alerted before the 8.0 reset threshold on all 10
  reset-ending crossings. Those 10 come from two launches, so this is promising specifically as an earlier warning of
  an impending reset.

*Revised 2026-11-28 at Mark's request.* The first version opened by saying neither rule caught a crossing that came
back on its own. That went beyond the evidence, because height-and-roll's 9 late matches are unresolved, not
refuted.

**Sources.**
- `trial/result.json` (sha256 begins f2af9bd57ffa7578), scored by `surface-trial-score` from:
  - the sealed `trial_labels_v3` (sha256 begins f7c57794) with `LABEL_LOCK_NOTE.md`;
  - the sealed `trial_protocol_v3` (sha256 begins 4c367a57).
- `verify_case` was clean before scoring. The labels were locked before any alert was computed.

## What was scored

- **Launches.** 12 of 12 analysed. All 12 launch-start alignment checks passed.
  - **Scorable time:** 30.93 minutes.
  - **The two short recordings** count only their recorded minutes: L01 0.33 min, L03 0.00 min.
    - Their unrecorded segments are `unclear_segment`.
    - Neither rule fired during them (0 excluded alerts).
- **Crossings.** 33 confirmed (Mark's blinded labels, any-part rule): 28 right, 5 left.
  - **10 ended in a reset:** 6 right in L08 and 4 left in L09.
  - **23 came back on their own:** 22 right and 1 left. Their return times are upper bounds (see the lock note).
- **Not-crossing claims.** No stuck or wrong-way fires were made by the 8.0 rule.

## Results by crossing type

| Crossings | n | 8.0 rule detected | Height-and-roll detected |
|---|---|---|---|
| Ended in a reset | 10 (6 R, 4 L) | 10 (by construction) | 10 |
| Came back on their own | 23 (22 R, 1 L) | 0 | 9 with the recorded ends; 0 with the earliest ends |
| All | 33 | 10 | 19 |

**Timing** (alert time minus visual start; every detection is late):

| | 8.0 rule | Height-and-roll |
|---|---|---|
| Reset crossings, right (6) | 3.90–4.05 s | 1.05–1.20 s |
| Reset crossings, left (4) | 1.63–1.75 s | 1.31–1.40 s |
| Self-recovering crossings (9 detected, right) | — | 1.36–2.40 s |

On the 10 reset crossings, every height-and-roll time is earlier than every 8.0-rule time on that side, so height-and-roll
fired first on each one. It led by at least 2.70 s on the right and 0.23 s on the left. All 10 come from just 2
launches.

## Official totals by side (sealed report; launch-resampled 95% intervals)

| Alert | Side | Detected / confirmed | 95% interval | Verified only (first attempts) |
|---|---|---|---|---|
| 8.0 rule | right | 6 / 28 | 0.00–0.60 | 1 / 18 |
| 8.0 rule | left | 4 / 5 | 0.00–1.00 | 1 / 2 |
| Height-and-roll | right | 15 / 28 | 0.14–0.93 | 10 / 18 |
| Height-and-roll | left | 4 / 5 | 0.00–1.00 | 1 / 2 |

- **False alerts:** 0 per scorable minute for both rules, and 0 excluded.
- **Duplicates:** height-and-roll fires again every 0.5 s while its condition holds, giving 51 duplicates. The 8.0 rule
  gave 0.
- **Why the intervals are wide.** Crossings repeat lap after lap at the same places (often 3 per launch), so they are
  not independent. Most of each count comes from a few launches.

## Return-time flags (the rule sealed before any alert existed)

- **8.0 rule:** nothing flagged.
- **Height-and-roll:** 9 crossings and 30 alerts flagged.
  - *Which crossings.* All 9 are its detections of self-recovering right crossings: G018, G041, G096 (L06); G025,
    G031, G087 (L07); and G070, G113, G124 (L10).
  - *When the first alert came.* 1.36–2.40 s after the start, and 2.0–3.2 s before the recorded return.
  - *The open question.* Each detection holds only if a tyre was still past the outer edge at that moment. The labels
    can't say, because the returns were timed later than the written rule.
  - *Bounds on the 9 detections.* They stand with the recorded ends and vanish with the earliest ends. The truth lies
    between.
  - *Bounds on false alerts.* With the earliest ends, height-and-roll's 30 alerts on these 9 crossings would all be
    false. That's 0.97 per scorable minute, as an upper bound. With the recorded ends, it's 0.
- **Post hoc, descriptive only (not part of the sealed report).** Height-and-roll detected every self-recovering
  crossing with a recorded length of 3.65 s or more (9 of 9), and none of 3.15 s or less (0 of 14). Recorded lengths
  are upper bounds, and those 9 come from 3 launches.

## What this supports and what it doesn't

- **Supported (sealed, launch-level).**
  - The 8.0 rule catches crossings only once they're bad enough to cause the reset, and then 1.6–4.1 s after the
    start.
  - On this checkpoint and track, it detected none of the 23 crossings that came back on their own.
  - With the recorded return times (the official count), neither rule raised a false alert in 30.93 scorable minutes.
  - No alert from either rule came within 0.5 s of a crossing's visual start.
- **Supported with the stated limits.**
  - Height-and-roll fired earlier than the 8.0 rule on every reset crossing. That's 10 crossings, from 2 launches.
- **Not settled by the sealed result.** (Both points are taken up by the supplementary check below.)
  - Whether height-and-roll's 9 late matches on self-recovering crossings are real: 9 of 23 with the recorded ends,
    0 of 23 with the earliest ends.
  - How many of its 30 alerts on those 9 crossings are false: 0 with the recorded ends, 30 with the earliest ends.
- **Unchanged.** The earlier calibration verdict stands: the telemetry cutoffs don't make a white-line detector.

## Supplementary: blinded frame check (after the lock; scored once, 2026-11-28)

The design was Mark's. Full write-up: `FRAME_CHECK_RESULT.md`; plan and rules: `FRAME_CHECK_PLAN_v1.md`. Nothing
above this section changed except the marked supplementary notes.

**Answers.** Mark answered 32 blinded items: height-and-roll's 9 first alerts mixed with 23 controls. Each item showed
the half-second before its moment and then held on the final frame. The answers were sealed as
`frame_check_answers_v1` before scoring.

**Height-and-roll's 9 matches on self-recovering crossings: all 9 stand.**
- At each first alert (1.36–2.40 s after the start), a tyre was still past the outer edge, both on the final frame and
  in the half-second before it.
- So, supplementary: height-and-roll caught 9 of 23 self-recovering crossings while they were still happening, all
  late.
- Together with the 10 reset crossings, that makes 19 of 33 caught in progress, none within 0.5 s of the start.

**False alerts on those crossings.** Of its 30 alerts, 18 are confirmed matched, 0 are confirmed false and 12 later
repeats are unresolved. The range narrows from 0–30 to 0–12, which is at most 0.39 per scorable minute.

**Calibration.**
- *Under-reading gate: passed.* 7 of 9 start controls read yes on Mark's own labeled first frame past, exactly the
  threshold.
- *Over-reading gate: passed.* The one known-inside control read no and no.
- *Agreement with the original labels.* Start-control half-seconds read no in 8 of 9. Every matched control whose
  final frame came after the recorded return read no (4 of 4).

**Limits.**
- One rater, partial blinding, and a different viewing format (short clips at quarter speed).
- Thin gates.
- Video frames were 0.05 s apart. Launch-start alignment was checked to 0.25 s and carried forward after resets.

**The headline is unchanged.** Neither rule gave a timely warning on any of the 33 crossings.
