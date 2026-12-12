# Label lock note (2026-11-27): written before the lock, sealed with the labels

This note is sealed word for word with `trial_labels_v3`, together with its sha256. It names segment IDs only; which
launch a segment came from is in `withheld/`. No alert had been computed when it was written.

## 1. How the returns were timed

Mark, at the end of labeling:

> I timed returns when all four tyres were fully back in the lane. For those rows, end_s is the latest time by which
> I know the crossing had ended. I'm keeping my original observations. … I don't want to guess earlier timestamps.

- **What the written rule asked for.** `end_s` = the first frame with no tyre past the stripe's outer (shoulder-side)
  edge. Under that rule a tyre back on the paint already counts as back.
- **What that means.** "All four tyres fully back in the lane" comes at that moment or later. So each timed `end_s` is
  an **upper bound**: the true end lies between the moment the crossing was certainly on and the recorded `end_s`.
- **Kept as recorded.** `labels.csv` is not edited, and no earlier time is guessed.
- **Starts are not affected.** Each `start_s` is the first frame with any tyre part past the outer edge (the any-part
  rule). Three starts are ranges: G001 left, G010 and G037 left.

**Which rows carry a timed return: 23** (all on `crossing` rows; none of the `continuing` rows has a timed end):
G001 right, G018, G025, G031, G037 right, G040, G041, G043 (left), G050, G068, G070, G075, G076, G086 right, G087,
G092, G096, G103, G108, G109, G113, G114, G124. That is 22 right and 1 left. Start to recorded end: 0.90 to 4.86 s,
median 3.10 s.

**Not timed returns, so not affected: 10.** These crossings were still past when the attempt ended, so they end at
the reset:
- G015, G036, G048, G061, G094, G126 (right);
- G001, G010, G037 and G086 (left), each carried through the next segment's `continuing, left, after_clip` row
  (G059, G104, G100 and G085).

No row uses `end_sure = no`, so there are no end ranges.

## 2. What the upper bound can change, and the flag rule

The official result uses the recorded ends, and the sealed matching rules are unchanged. An alert matches a crossing
on the same side when it falls within [start − 0.5 s, end + 0.5 s]. If the true end came earlier than recorded, that
window runs too long at the far end. That can change only two things:

- **A late detection.** If the first alert comes more than 0.5 s after the start, it may count as a detection only
  because the recorded end keeps it inside the window.
- **A duplicate.** A later alert may count as a duplicate when it would otherwise be a false alert.

It cannot change:
- detections within 0.5 s of the start;
- timing errors, which are measured from the start;
- scorable minutes, which don't use ends;
- exclusions near ambiguous intervals, since there are no end ranges.

**Flag rule (fixed now, before any alert exists).**
- **The two runs.** The official result uses the recorded ends. The same sealed matching is then run a second time,
  with every timed return moved to its earliest possible time: the late end of its start range, or the start itself
  when the start is sure. Ends at a reset or at a clip end are not timed returns and stay as they are.
- **Flagged alert.** An alert is flagged when its outcome differs between the two runs: it counts as a detection or a
  duplicate with the recorded ends, but would be a false or excluded alert with the earliest ends.
- **Flagged crossing.** A crossing is flagged when its detection, timing error, late flag or duplicate count differs.
- **The flags never change the official counts.** They are reported next to them.
- **In practice,** this flags any alert that falls more than 0.5 s after the certain start of a timed crossing on the
  same side, and no more than 0.5 s after its recorded return.

**What the score report will show** (`result.json`):
- **For each launch and each alert type,** every flagged alert: its time and side, the seconds after the start and
  before the recorded return, and its outcome with the recorded ends and with the earliest ends.
- **Also for each launch and alert type,** every flagged crossing.
- **Totals:**
  - detections with the recorded ends and with the earliest ends;
  - false alerts with the recorded ends and with the earliest ends;
  - the number of flagged alerts and flagged crossings.

The rule is coded as `END_FLAG_RULE`, `earliest_end_events` and `end_time_flags` in
`repairbench/adapters/roadedge_trial.py`, and is run inside the single scoring step.

## 3. Pre-lock check (no alert computed)

- **The labels read cleanly** under the sealed reader:
  - 130 rows, covering all 127 segments: 33 `crossing`, 4 `continuing`, 74 `none` and 19 `unclear_segment`;
  - 3 start ranges, no end ranges and no hidden intervals.
- **G058's note now reads** "No crossing observed in the visible footage. Video ends before the full segment can be
  reviewed." It is still `unclear_segment`, so the whole segment stays excluded, as agreed.
- **Joining: 33 crossings, each counted once.** 23 have timed returns and 10 end at a reset.
- **Joining bug, found and fixed before the lock. No end time changed.**
  - *What Mark wrote.* For the four left crossings above, he wrote `after_clip` on the owner's row and
    `continuing, left, after_clip` in the next segment, exactly as the instructions say.
  - *The sealed rule.* `after_clip` takes its end from the next segment's `continuing` row. `after_clip` in the last
    segment of an attempt ends the crossing at the reset.
  - *The bug.* The first version of `join_events` followed only one segment. So it ended these crossings at the
    owner clip's last frame and tagged them "end not recorded". It also reported Mark's `continuing` rows as
    inconsistent.
  - *Why no time changed.* In all four cases, the next segment is a 0.9-s tail that ends at the reset. So the
    owner's last frame is the reset anyway.
  - *The fix.* The code now applies the same sealed rules segment by segment, and these four are tagged "ends at a
    reset".
  - *What is unchanged.* The rule text sealed in `trial_protocol_v3` and the labels.
  - *Tests.* 7 were added (RepairBench 119 passed, project 88 passed).
