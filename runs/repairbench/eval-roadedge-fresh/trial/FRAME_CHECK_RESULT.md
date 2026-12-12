# Frame check: result (supplementary; scored once, 2026-11-28 04:28 UTC)

**Point first.**
- **All 9 of height-and-roll's late matches on self-recovering crossings hold up.** In every one, Mark's blind answer
  was that a tyre was still past the outer edge when the alert fired, and in the half-second before it.
- **So height-and-roll caught 9 of the 23 self-recovering crossings while they were still happening.** It fired
  1.4–2.4 s after each one began, which is too late to count as timely.
- **Its false alerts on those crossings:** 0 confirmed and up to 12 unresolved (all later repeat alerts). The range
  narrows from 0–30 to 0–12.

**Supplementary.**
- This check ran after the trial labels were sealed and the trial was scored.
- It changes no sealed record. `trial/result.json` is unchanged (sha256 begins f2af9bd57ffa7578).

**Sources.**
- Mark's answers, sealed as `frame_check_answers_v1` (sha256 begins c7cadccf), together with the key's sha256 and the
  rules in `FRAME_CHECK_PLAN_v1.md`.
- The scored output, `trial/frame_check/result.json`.
- `verify_case` is clean.

## Targets: height-and-roll's first alert on each crossing

| Crossing | Launch | Alert after start | Final frame | Half-second | Outcome | Alerts on the crossing |
|---|---|---|---|---|---|---|
| G018 | L06 | 1.50 s | yes | yes | stands | 2 matched, 3 unresolved |
| G041 | L06 | 1.36 s | yes | yes | stands | 2 matched, 3 unresolved |
| G096 | L06 | 1.41 s | yes | yes | stands | 2 matched, 3 unresolved |
| G025 | L07 | 1.65 s | yes | yes | stands | 2 matched |
| G031 | L07 | 1.74 s | yes | yes | stands | 2 matched |
| G087 | L07 | 1.59 s | yes | yes | stands | 2 matched |
| G070 | L10 | 1.91 s | yes | yes | stands | 2 matched, 1 unresolved |
| G113 | L10 | 2.00 s | yes | yes | stands | 2 matched, 1 unresolved |
| G124 | L10 | 2.40 s | yes | yes | stands | 2 matched, 1 unresolved |

How the alert column follows from the rules fixed before the answers:
- *The first two alerts match.* A tyre was past at the first alert, so the second alert, 0.5 s later, falls within
  0.5 s of the crossing still being on.
- *The rest are unresolved.* The packet showed nothing after the first alert, so later repeats can't be checked.
- *Totals across the 30 alerts:* 18 matched, 0 false and 12 unresolved.

## Calibration

| Check | Expected | Answered | Use |
|---|---|---|---|
| Start controls, final frame (Mark's own labeled first frame past) | yes | 7 yes, 1 unclear (G018), 1 no (G124) | Under-reading gate: passed, exactly at the threshold of 7 |
| Known-inside matched control (G001) | no, no | no, no | Over-reading gate: passed (it rests on one item) |
| Start controls, half-second before the start | no | 8 no, 1 yes (G070) | Reported, not a gate |
| Post hoc: matched controls whose final frame came after the recorded return | no | 4 of 4 no (G086, G043, G037, G001) | Reported, not a gate |

**What the calibration means for the targets.**
- *Under-reading.* The under-reading gate guards "no" answers, and no target answer was a no.
- *Over-reading.* This is the risk for "stands", and every check on it agreed with Mark's earlier labels except one:
  G070's half-second before its labeled start. That means either a borderline tyre was read as past there, or the
  original start label was a little late. Either way it can only move G070's start earlier.

## Descriptive: crossings height-and-roll missed

These are 13 matched controls, each taken from a crossing height-and-roll missed, at the same time after its start
as a target's alert.
- **Still past on the final frame in 7 of the 13:** G103, G076, G114, G075, G050, G092 and G108, with recorded
  lengths 2.85–3.15 s. So its misses aren't explained just by those crossings being over already. At comparable
  moments, half of them were still in progress and it didn't fire.
- **One inconsistency:** G092 read past on the final frame but not in the half-second before it, which doesn't fit
  one continuous crossing. It's descriptive only.
- **How far the recorded returns lag.** In three missed crossings the tyres had already read "no" before Mark's
  recorded return:
  - G068: by at least 0.29 s;
  - G109: by at least 0.61 s;
  - G040: by at least 1.09 s.

  This fits the lock note's point that the recorded returns are upper bounds.

## What changes in the story (supplementary, beside the sealed result)

- **Unchanged headline.** Neither rule gave a timely warning (within 0.5 s of the visual start) on any of the 33
  crossings.
- **Height-and-roll** detected 19 of 33 crossings while the tyres were still over the line, all late:
  - 10 of 10 reset-ending crossings, 1.05–1.40 s after the start;
  - 9 of 23 self-recovering crossings, 1.36–2.40 s after the start.
- **The 8.0 rule** detected 10 of 33, all of them reset-ending (by construction), 1.6–4.1 s after the start.
- **Height-and-roll's false alerts on those 9 crossings:**
  - official: 0;
  - supplementary: 0 confirmed, up to 12 unresolved (at most 0.39 per scorable minute).
- **A possible credit line for the slide** (Mark's call): "Height-and-roll warned earlier than the 8.0 rule on all 10
  reset-ending departures, and caught 9 of 23 self-recovering crossings while the tyres were still over the line, but
  1.4–2.4 s after they crossed."

## Limits

- **One rater.** Mark made both these answers and the original labels.
  - Another AI tool produced its own readings of items F01–F21 outside this session.
  - Mark confirmed on 2026-11-28 that he did not see them before finalizing his answers, so the sealed answers are his alone.
- **Blinding was partial.** Each target shared its scene with a start control.
- **The format differs from the original labeling.** Mark judged short clips at quarter speed with a held frame, not
  the full-speed video he labeled from.
- **The gates are thin.** The under-reading gate passed exactly at its threshold, and the over-reading gate rests on
  one item.
- **Video frames were 0.05 s apart.** Launch-start alignment between video and telemetry was checked to a 0.25-s
  tolerance, and attempts after a reset carried that alignment forward. (Corrected 2026-11-28; this line first said
  timing was exact to one frame.)
- **The later repeat alerts were never shown.** The 12 unresolved ones would need frames after each first alert.
