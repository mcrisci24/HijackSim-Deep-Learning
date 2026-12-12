# Frame check plan v1 (2026-11-28): supplementary, after the lock and the score

**Design: Mark's (2026-11-28).** This is a blinded, shuffled packet covering height-and-roll's 9 first alerts on
self-recovering crossings, mixed with controls.
- **Each item** shows the half-second before its moment and then holds on the final frame.
- **Hidden:** clip IDs, timestamps and alert status.
- **Two questions per item,** each answered yes, no or unclear:
  - (1) Is any tyre past the stripe's shoulder-side edge on the final frame?
  - (2) Was one past at any point in the preceding half-second?
- **How it's reported:** as a supplementary check next to the sealed result. It reads `trial_labels_v3` and
  `trial/result.json` and changes neither.

This plan replaces my unfinished 30-frame draft of the same check; that draft was never used.

## Why the half-second

The sealed matching counts an alert if it falls no more than 0.5 s after its crossing ends. So each of the 9 matches
stands exactly when a tyre was still past the outer edge at some point in the half-second before the alert (or at the
alert itself). The final frame tells you where the tyres were when the alert fired. The half-second before it is what
decides the sealed rule, as Mark pointed out.

## Items (32; 9 targets and 23 controls, all made the same way)

- **9 targets.** Each ends at one of height-and-roll's first alerts on G018, G041, G096, G025, G031, G087, G070, G113
  and G124.
- **9 start controls.** Each ends at the labeled start (first frame past) of one of those same 9 crossings.
  - *Known answer:* final frame yes, half-second no. (Checked at build: no other labeled crossing falls in that
    half-second.)
  - *Purpose:* they test whether a barely-past tyre still reads as past in this format, and they put every target
    scene into non-target items too.
- **14 matched controls.** One for each self-recovering crossing that height-and-roll didn't detect.
  - *Timing:* each ends the same time after its start as a target's first alert (the 9 target offsets, shuffled with
    seed 20261128 and reused in turn).
  - *Known answer, when it ends late enough:* when the whole half-second comes after Mark's recorded return (all four
    tyres fully back in the lane) and no other crossing overlaps it, the answer is no and no.
  - *Otherwise:* they're descriptive (were the tyres still past at the same moment in crossings it missed?).

**How each item plays:**
- 1 s still on the first frame;
- the half-second at quarter speed (about 2 s);
- 4 s held on the final frame, marked FINAL FRAME.

**What it's cut from:**
- *Source and clock.* Each item is cut from the original launch video (HUD already masked), on exactly the clock the
  sealed scoring used (clip start + label time).
- *Frames.* The final frame is the one nearest the item's moment. The half-second begins at the last frame at or
  before 0.5 s earlier. Frames are 0.05 s apart, so outcomes are exact to within one frame.

**Blinding:**
- Items are named F01–F32 in shuffled order (seed 20261128), with no clock, segment ID or alert mark, and metadata is
  stripped.
- The key is in `withheld/frame_check_key.json`.
- I don't read `answers.csv` until Mark says "lock".

## Rules, fixed before any answer

**Each target's first alert:**
- **stands** (meets the sealed rule) if either answer is yes;
- **fails** if both are no;
- **unresolved** otherwise.

Final frame yes with half-second no would mean a new crossing began inside the half-second. It's listed and counted
as unresolved.

**Height-and-roll's later alerts on those crossings** (one every 0.5 s; 21 in all):
- *If the first alert fails,* all of that crossing's alerts are false.
- *If the final frame is yes,* the second alert also matches, and the rest are unresolved.
- *If the final frame is no but the half-second is yes,* the crossing ended within that half-second, so the later
  alerts are false.

**Calibration gates:**
- **Under-reading.** If fewer than 7 of the 9 start controls get a yes on the final frame, a no can't be trusted.
  Every no on a target is then treated as unclear.
- **Over-reading.** If any known-inside matched control gets a yes on either question, a yes can't be trusted. Every
  yes on a target is then treated as unclear.

## What gets reported (beside the sealed result, labeled supplementary)

- **Height-and-roll on the 23 self-recovering crossings:** confirmed, refuted and unresolved matches. Official: 9.
  Earliest-end assumption: 0.
- **False alerts among its 30 alerts on those 9 crossings:** a range. Official: 0. Earliest-end assumption: 30.
- **Calibration:** agreement on the 9 start controls and on the known-inside controls.
- **The descriptive matched controls,** as counts.
- **The 8.0 rule:** nothing to check; it had no flagged alerts.

## Built (2026-11-28) and its limits (recorded before any answer)

**What's in the packet.** 32 items: 9 targets, 9 start controls and 14 matched controls. Every item passed its
checks:
- it decodes end to end;
- every frame of the half-second appears, in order;
- the FINAL FRAME label is on the held frames only.

Measured across items:
- **Hold:** 4.2–4.4 s.
- **Half-second shown:** 0.50–0.60 s.
- **Final frame:** within 0.013 s of each item's moment.
- **Start controls:** all 9 end on the exact frame of Mark's labeled start.
- **Metadata:** none beyond generic encoder tags.

**Limits:**
- **Over-reading check.** Only 1 of the 14 matched controls ends late enough to have a known answer (no and no). So
  the over-reading gate rests on that one item. The 9 start controls give a second over-reading check: their
  half-second should be no. That check is reported, but it isn't a gate, because a yes there could also mean the
  original start label was a frame or two late.
- **Blinding is partial.** Each target shares its crossing, and so its scene, with a start control. So the packet
  hides which item is a target and what the alert said, but not which crossings are involved. Nothing in an item
  shows the answer.
- **Precision.** Timing is exact to within one video frame (0.05 s). One target's half-second spans 0.6 s because
  the capture skipped a frame there.

## Steps

1. **Build the packet.** Done on Mark's word: `python -m repairbench hijacksim surface-framecheck-packet`.
2. **Mark answers.** Fill in `trial/frame_check/packet/answers.csv`.
3. **"lock":** seal the answers with the key's sha256 and these rules (`surface-framecheck-lock --answers …`).
4. **Score once:** `surface-framecheck-score`. That writes `trial/frame_check/result.json`, and then
   `FRAME_CHECK_RESULT.md` plus a supplementary section in `TRIAL_RESULT.md`.
