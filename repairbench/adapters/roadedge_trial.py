"""Road-edge trial v3 (ROADEDGE_TRIAL_PLAN_v3.md, approved by Mark 2026-11-27).

Twelve fresh launches of checkpoint D through the unchanged runner, filmed from the chase view. Every launch is
reviewed in full as shuffled, anonymized 20-s segments; Mark's blinded labels are the only reference for white-line
crossings (the any-part rule). The labels are sealed before any alert is computed. Then the 8.0 rule and
height-and-roll are matched to the labeled crossings by rules fixed here, and reported by launch and side.

Nothing in this file steers, resets or stops the car: the runner and its reset rules are unchanged, and both alerts
are replayed from saved telemetry after the lock.
"""
from __future__ import annotations

import csv
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from hijacksim import PROJECT_ROOT
from repairbench.adapters.hijacksim_sim import _toml, load_rows, sha256_path
from repairbench.io import read_json, sha256_obj, utc_now, write_json_atomic, write_text_atomic

TRIAL: dict[str, Any] = {
    "protocol_name": "trial_protocol_v3", "labels_name": "trial_labels_v3",
    "launches": 12, "laps_target": 3, "max_s": 200.0, "track": "generated_track",
    "core_s": 20.0, "lead_s": 2.0, "settle_after_reset_s": 2.0,
    "match_tol_s": 0.5, "late_after_s": 0.5, "align_tol_s": 0.25, "seed": 20261127,
    "bootstrap_reps": 2000, "fps": 20,
}
RULE = ("A crossing starts at the first frame where any part of a tyre is past the shoulder-side (outer) edge of a "
        "white edge stripe, and ends at the first frame where no tyre is past it. Touching or riding on the paint is "
        "not a crossing.")
ALIGNMENT_RULES = (
    "Launch start: the leave-rest rule (video departure vs the first telemetry frame with speed above 0.0005, the "
    "car still through the runner's settle before D moves) must be within 0.25 s. If it fails or cannot be measured, "
    "the whole launch is excluded from every total and rate; its segments are still labeled blind (the labeler never "
    "knows), it is listed with the reason, no replacement launch is run, and results say N of 12 launches analysed. "
    "Post-reset attempts: their timing cannot be independently verified (the video before a restart shows the reset, "
    "so there is no still baseline); they keep the launch-start alignment of the same recording. Every crossing and "
    "alert is tagged alignment_basis = 'verified' (first attempt) or 'carried' (after a reset). Totals include both; "
    "detection and timing are also reported for 'verified' only, and timing errors are always shown split by basis.")
LABEL_COLUMNS = ["segment_id", "event", "side", "start_s", "end_s", "start_sure", "end_sure", "start_range",
                 "end_range", "hidden", "notes"]


# ---------- segments: every attempt in full, 20-s cores, 2-s lead-in/lead-out inside the same attempt ----------

def attempts(t: np.ndarray, reset_index: np.ndarray) -> list[tuple[float, float]]:
    """(start, end) wall times of each attempt: runs of rows with the same reset_index."""
    out, a = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or reset_index[i] != reset_index[i - 1]:
            out.append((float(t[a]), float(t[i - 1])))
            a = i
    return out


def plan_segments(spans: list[tuple[float, float]]) -> list[dict]:
    """Back-to-back cores of 20 s through each attempt; the lead-in and lead-out never cross into another attempt,
    so no clip shows a reset. The last core of an attempt is whatever is left (shorter)."""
    c, lead = TRIAL["core_s"], TRIAL["lead_s"]
    segs = []
    for ai, (a0, a1) in enumerate(spans):
        k, t0 = 0, a0
        while t0 < a1 - 1e-6:
            t1 = min(t0 + c, a1)
            segs.append({"attempt": ai, "index": k, "core": [t0, t1],
                         "clip": [max(a0, t0 - lead), min(a1, t1 + lead)]})
            k, t0 = k + 1, t1
    return segs


def _clock_filters(core_in: float, core_out: float) -> str:
    font = "fontfile='C\\:/Windows/Fonts/arialbd.ttf'"
    clock = (f"drawtext={font}:text='%{{eif\\:t\\:d}}.%{{eif\\:mod(t*100\\,100)\\:d\\:2}} s':x=12:y=h-58:"
             "fontsize=40:fontcolor=white")
    before = (f"drawtext={font}:text='BEFORE':x=(w-text_w)/2:y=20:fontsize=56:fontcolor=yellow:"
              f"enable='lt(t\\,{core_in:.3f})'")
    after = (f"drawtext={font}:text='AFTER':x=(w-text_w)/2:y=20:fontsize=56:fontcolor=yellow:"
             f"enable='gte(t\\,{core_out:.3f})'")
    return ",".join([clock, before, after])


def cut_segment(video: Path, clip: list[float], core: list[float], out_mp4: Path) -> None:
    """The clip on the video's wall-clock stamps, with the clip clock and BEFORE/AFTER marks burned in."""
    vf = (f"trim=start={clip[0]:.3f}:end={clip[1]:.3f},setpts=PTS-STARTPTS,"
          + _clock_filters(core[0] - clip[0], core[1] - clip[0]))
    cmd = [shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-copyts", "-i", str(video), "-vf", vf,
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(out_mp4)]
    subprocess.run(cmd, capture_output=True, check=True)


# ---------- labels: read, join across clips, lock ----------

def _num(x: str) -> float | None:
    x = (x or "").strip()
    return float(x) if x and x not in ("after_clip",) else None


def _rng(x: str) -> tuple[float, float] | None:
    x = (x or "").strip()
    if not x:
        return None
    a, b = x.split("-")
    return float(a), float(b)


def read_labels(path: Path, ids: list[str]) -> list[dict]:
    """Every segment needs at least one row. Refuses unknown segments, bad events or sides, and starts after ends."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    rows = list(csv.DictReader(text.splitlines()))
    seen = {r["segment_id"].strip() for r in rows}
    if seen != set(ids):
        raise ValueError(f"labels must cover exactly the packet's segments; missing {sorted(set(ids) - seen)}, "
                         f"unknown {sorted(seen - set(ids))}")
    out = []
    for r in rows:
        ev, side = (r.get("event") or "").strip().lower(), (r.get("side") or "").strip().lower()
        if ev not in ("crossing", "continuing", "none", "unclear_segment"):
            raise ValueError(f"{r['segment_id']}: event must be crossing, continuing, none or unclear_segment")
        if ev in ("crossing", "continuing") and side not in ("left", "right"):
            raise ValueError(f"{r['segment_id']}: a {ev} needs side left or right")
        lab = {"segment_id": r["segment_id"].strip(), "event": ev, "side": side,
               "start_s": _num(r.get("start_s")), "end_s": _num(r.get("end_s")),
               "end_after_clip": (r.get("end_s") or "").strip() == "after_clip",
               "start_range": _rng(r.get("start_range")) if (r.get("start_sure") or "").strip().lower() == "no" else None,
               "end_range": _rng(r.get("end_range")) if (r.get("end_sure") or "").strip().lower() == "no" else None,
               "hidden": [_rng(h) for h in (r.get("hidden") or "").split(";") if h.strip()],
               "notes": (r.get("notes") or "").strip()}
        if ev == "crossing" and lab["start_s"] is None:
            raise ValueError(f"{lab['segment_id']}: a crossing needs start_s")
        if ev == "crossing" and lab["end_s"] is None and not lab["end_after_clip"]:
            raise ValueError(f"{lab['segment_id']}: a crossing needs end_s or after_clip")
        if lab["start_s"] is not None and lab["end_s"] is not None and lab["end_s"] < lab["start_s"]:
            raise ValueError(f"{lab['segment_id']}: end_s before start_s")
        out.append(lab)
    return out


AGREE_S = 0.25           # A's and B's end times for the same crossing should agree within this; else reported


def join_events(key: list[dict], labels: list[dict]) -> dict:
    """Clip seconds -> wall time, and each crossing counted once. Fixed before sealing:
    - the segment whose CORE holds a crossing's start owns it ("crossing" row);
    - end_s is the end wherever it is visible in the owner's clip, AFTER footage included;
    - "after_clip" means still past at the last frame of the VISIBLE clip (the end of AFTER, not of the core); then
      the end comes from the next segment's "continuing" row on the same side;
    - if the owner gives an end and the next segment also has a "continuing" row (the crossing was still past when
      the next core began), the owner's end is used and any disagreement over 0.25 s is reported;
    - after_clip in the last segment of an attempt (the car was reset) ends the crossing at the reset, reported;
    - a "continuing" row with no owning "crossing" on that side is reported, and becomes a crossing whose start is
      unknown between the previous core's start and this core's start (an ambiguous range), never dropped.
    Also returns the ambiguous intervals (unclear segments, hidden wheels, boundary ranges)."""
    seg = {k["segment_id"]: k for k in key}
    order = {(k["launch"], k["attempt"], k["index"]): k["segment_id"] for k in key}
    events, ambiguous, problems = [], [], []
    by_seg: dict[str, list[dict]] = {}
    for lab in labels:
        by_seg.setdefault(lab["segment_id"], []).append(lab)
    claimed: set[tuple[str, str]] = set()           # (next segment, side) continuing rows used to close a crossing

    def cont_row(sid: str | None, side: str) -> dict | None:
        rows = [x for x in by_seg.get(sid, []) if x["event"] == "continuing" and x["side"] == side] if sid else []
        return rows[0] if rows else None

    for sid, labs in by_seg.items():
        k = seg[sid]
        c0 = k["clip"][0]
        for lab in labs:
            if lab["event"] == "unclear_segment":
                ambiguous.append({"launch": k["launch"], "side": "both", "t": list(k["core"]), "why": "unclear segment"})
            for h in lab["hidden"]:
                ambiguous.append({"launch": k["launch"], "side": lab["side"] or "both", "t": [c0 + h[0], c0 + h[1]],
                                  "why": "hidden wheels"})
            if lab["event"] != "crossing":
                continue
            s = c0 + lab["start_s"]
            if not (k["core"][0] - 1e-6 <= s < k["core"][1] + 1e-6):
                problems.append(f"{sid}: crossing starts outside its core (in BEFORE/AFTER); not counted here, it "
                                "belongs to the segment whose core holds its start")
                continue
            sr = (c0 + lab["start_range"][0], c0 + lab["start_range"][1]) if lab["start_range"] else (s, s)
            nxt = order.get((k["launch"], k["attempt"], k["index"] + 1))
            cr = cont_row(nxt, lab["side"])
            note = None
            # end_source says where the end came from: "timed" = a return Mark timed (end_s on a crossing or
            # continuing row), "reset" = the attempt ended with the car still past, "clip end" = after_clip with no
            # closing row. Only "timed" ends carry his return-timing convention (RETURN_TIMING).
            source = "timed"
            if not lab["end_after_clip"]:
                e = c0 + lab["end_s"]
                er = (c0 + lab["end_range"][0], c0 + lab["end_range"][1]) if lab["end_range"] else (e, e)
                if cr is not None and cr["end_s"] is not None:
                    claimed.add((nxt, lab["side"]))
                    other = seg[nxt]["clip"][0] + cr["end_s"]
                    if abs(other - e) > AGREE_S:
                        problems.append(f"{sid}/{nxt}: end times disagree ({e:.2f} vs {other:.2f}); {sid}'s is used")
            else:
                # Still past at the last visible frame: follow the next segment's continuing row. If that row is
                # after_clip too, keep following (the docstring's rules applied segment by segment); in the last
                # segment of an attempt the crossing ends at the reset. Fixed 2026-11-27 before the label lock:
                # the first version stopped after one segment and cut four such crossings off at the owner's clip
                # end.
                cur, path = k, []
                while True:
                    if nxt is None:
                        e = cur["clip"][1]
                        er = (e, e)
                        note, source = "ends at a reset", "reset"
                        via = f" through {', '.join(path)}" if path else ""
                        problems.append(f"{sid}: still past{via} when the attempt ended (reset); ended at the reset")
                        break
                    if cr is not None and (cr["end_s"] is not None or cr["end_range"]):
                        claimed.add((nxt, lab["side"]))
                        n0 = seg[nxt]["clip"][0]
                        e = n0 + cr["end_s"] if cr["end_s"] is not None else n0 + sum(cr["end_range"]) / 2
                        er = (n0 + cr["end_range"][0], n0 + cr["end_range"][1]) if cr["end_range"] else (e, e)
                        break
                    if cr is not None and cr["end_after_clip"]:
                        claimed.add((nxt, lab["side"]))
                        path.append(nxt)
                        cur = seg[nxt]
                        nxt = order.get((cur["launch"], cur["attempt"], cur["index"] + 1))
                        cr = cont_row(nxt, lab["side"])
                        continue
                    e = cur["clip"][1]
                    er = (e, e)
                    note, source = "end not recorded", "clip end"
                    problems.append(f"{cur['segment_id']}: after_clip but {nxt} has no closing continuing row; "
                                    f"ended at {cur['segment_id']}'s clip end")
                    break
            events.append({"launch": k["launch"], "attempt": k["attempt"], "side": lab["side"], "segment": sid,
                           "start": s, "start_range": list(sr), "end": e, "end_range": list(er), "note": note,
                           "end_source": source})
            for lo, hi, why in ((sr[0], sr[1], "start range"), (er[0], er[1], "end range")):
                if hi > lo:
                    ambiguous.append({"launch": k["launch"], "side": lab["side"], "t": [lo, hi], "why": why})
    for sid, labs in by_seg.items():                 # orphan "continuing" rows
        k = seg[sid]
        for lab in labs:
            if lab["event"] != "continuing" or (sid, lab["side"]) in claimed:
                continue
            prev = order.get((k["launch"], k["attempt"], k["index"] - 1))
            owned = prev and any(x["event"] == "crossing" and x["side"] == lab["side"] for x in by_seg.get(prev, []))
            if owned:                                 # the owner ended before this core began: inconsistent
                problems.append(f"{sid}: continuing {lab['side']} row, but {prev}'s crossing had already ended")
                continue
            problems.append(f"{sid}: continuing {lab['side']} crossing with no owning crossing before it")
            if prev is None:
                continue
            c0 = k["clip"][0]
            lo, hi = seg[prev]["core"][0], k["core"][0]
            e = c0 + lab["end_s"] if lab["end_s"] is not None else k["clip"][1]
            events.append({"launch": k["launch"], "attempt": k["attempt"], "side": lab["side"], "segment": prev,
                           "start": (lo + hi) / 2, "start_range": [lo, hi], "end": e, "end_range": [e, e],
                           "note": "start not labeled (orphan continuing row)",
                           "end_source": "timed" if lab["end_s"] is not None else "clip end"})
            ambiguous.append({"launch": k["launch"], "side": lab["side"], "t": [lo, hi], "why": "start range"})
    return {"events": sorted(events, key=lambda e: (e["launch"], e["start"])), "ambiguous": ambiguous,
            "problems": problems}


# ---------- alerts (computed only after the labels are locked) ----------

def alerts_for_launch(rows: list[dict]) -> dict:
    """The 8.0 rule as the runner ran it (off-road fires only; stuck and wrong-way kept apart), and height-and-roll
    (10 frames). Alert time = the frame its condition completes. Side: cte sign (8.0 rule); roll sign, or cte sign
    when level (height-and-roll)."""
    from repairbench.adapters.hijacksim_surface import SURFACE_PARAMS, current_fires, shadow_fires, surface_frames
    from repairbench.adapters.hijacksim_evaluator import current_evaluator
    d = SURFACE_PARAMS["detector"]
    cte = np.array([float(r["telemetry"].get("cte") or 0.0) for r in rows])
    t = np.array([float(r["t_frame_recv"]) for r in rows])
    cur = current_fires(rows, current_evaluator())
    off = [{"t": a["t"], "side": "right" if cte[a["frame"]] > 0 else "left", "alert": "rule_8"}
           for a in cur if a["cause"] == "off_road"]
    other = [{"t": a["t"], "cause": a["cause"]} for a in cur if a["cause"] != "off_road"]
    f = surface_frames(rows, d)
    hr = []
    for a in shadow_fires(f, d):
        i = a["frame"]
        roll = f["roll"][i]
        side = ("right" if roll < 0 else "left") if abs(roll) >= d["roll_gate_deg"] else ("right" if cte[i] > 0 else "left")
        hr.append({"t": float(t[i]), "side": side, "alert": "height_roll"})
    return {"rule_8": off, "height_roll": hr, "rule_8_not_crossing_claims": other}


def match(events: list[dict], alerts: list[dict], ambiguous: list[dict]) -> dict:
    """Fixed matching rules (plan v3 section 7):
    - an alert matches a crossing on the same side if its time is within [earliest start - 0.5, latest end + 0.5];
    - the first matching alert counts; later ones in the same window are duplicates (reported, not false alerts);
    - detected late = matched with timing error over 0.5 s (still detected);
    - an unmatched alert within 0.5 s of an ambiguous interval on that side is excluded (reported); the rest are
      false alerts. Timing error = alert time - visual start (range midpoint when the start is a range)."""
    tol = TRIAL["match_tol_s"]
    used = [False] * len(alerts)
    res_events = []
    for e in events:
        lo, hi = e["start_range"][0] - tol, e["end_range"][1] + tol
        hits = [j for j, a in enumerate(alerts) if a["side"] == e["side"] and lo <= a["t"] <= hi]
        first = min(hits, key=lambda j: alerts[j]["t"]) if hits else None
        for j in hits:
            used[j] = True
        start = sum(e["start_range"]) / 2
        err = round(alerts[first]["t"] - start, 3) if first is not None else None
        res_events.append(dict(e, detected=first is not None, timing_error_s=err,
                               late=err is not None and err > TRIAL["late_after_s"], duplicates=max(0, len(hits) - 1)))
    false, excluded = [], []
    for j, a in enumerate(alerts):
        if used[j]:
            continue
        near = any(x["side"] in (a["side"], "both") and x["t"][0] - tol <= a["t"] <= x["t"][1] + tol for x in ambiguous)
        (excluded if near else false).append(a)
    return {"events": res_events, "false_alerts": false, "excluded_alerts": excluded}


# ---------- the uncertain return times (Mark's labeling note, 2026-11-27, recorded before the lock) ----------

RETURN_TIMING = (
    "Mark timed each return when all four tyres were fully back in the lane. So a timed end_s is the latest time by "
    "which he knows the crossing had ended, not the first frame with no tyre past the outer edge (the written rule). "
    "The true end lies somewhere between the moment the crossing was certainly on (the start, or the late end of a "
    "start range) and the recorded end_s. His original times are kept as recorded and used for the official result; "
    "no earlier time is guessed.")
END_FLAG_RULE = (
    "The official result uses the recorded ends. The same sealed matching is then run a second time with every timed "
    "return moved to its earliest possible time (the late end of its start range; the start itself when the start is "
    "sure). Ends at a reset or at a clip end are not timed returns and stay as they are. An alert is flagged when its "
    "outcome differs between the two runs (it counts as a detection or duplicate with the recorded ends, but would be a "
    "false or excluded alert with the earliest ends). A crossing is flagged when its detection, timing error, late "
    "flag or duplicate count differs. The flags are reported next to the official counts; they never change them.")


def earliest_end_events(events: list[dict]) -> list[dict]:
    """The same crossings with each timed return moved to its earliest possible time. I take the late end of the
    start range because the crossing was certainly on by then (for a sure start the range is just the start)."""
    out = []
    for e in events:
        if e.get("end_source") == "timed":
            lb = e["start_range"][1]
            e = dict(e, end=lb, end_range=[lb, lb])
        out.append(e)
    return out


def end_time_flags(events: list[dict], alerts: list[dict], ambiguous: list[dict]) -> dict:
    """END_FLAG_RULE: the sealed match() run with the recorded ends and with the earliest ends; whatever differs is
    flagged. Alerts get an index so I can follow each one through both runs without re-deriving the matching."""
    tagged = [dict(a, alert_index=i) for i, a in enumerate(alerts)]
    early_events = earliest_end_events(events)

    def statuses(m: dict) -> dict[int, str]:
        st = {a["alert_index"]: "matched" for a in tagged}
        st.update({a["alert_index"]: "false alert" for a in m["false_alerts"]})
        st.update({a["alert_index"]: "excluded" for a in m["excluded_alerts"]})
        return st

    rec, early = match(events, tagged, ambiguous), match(early_events, tagged, ambiguous)
    s_rec, s_early = statuses(rec), statuses(early)
    tol = TRIAL["match_tol_s"]
    flagged_alerts = []
    for a in tagged:
        i = a["alert_index"]
        if s_rec[i] == s_early[i]:
            continue
        # for the reader: the timed-return crossing(s) on that side whose window holds the alert only because of
        # the recorded end (descriptive; the flag itself comes from the two runs above)
        on = [e for e, ee in zip(events, early_events) if e["side"] == a["side"] and e.get("end_source") == "timed"
              and ee["end_range"][1] + tol < a["t"] <= e["end_range"][1] + tol]
        flagged_alerts.append({"t": a["t"], "side": a["side"], "recorded_ends": s_rec[i], "earliest_ends": s_early[i],
                               "crossings": [{"segment": e["segment"],
                                              "s_after_start": round(a["t"] - e["start_range"][1], 2),
                                              "s_before_recorded_end": round(e["end"] - a["t"], 2)} for e in on]})
    keys = ("detected", "timing_error_s", "late", "duplicates")
    flagged_crossings = [{"segment": r["segment"], "side": r["side"], "end_source": r.get("end_source"),
                          "recorded_ends": {k: r[k] for k in keys}, "earliest_ends": {k: x[k] for k in keys}}
                         for r, x in zip(rec["events"], early["events"]) if any(r[k] != x[k] for k in keys)]
    return {"flagged_alerts": flagged_alerts, "flagged_crossings": flagged_crossings,
            "detected_recorded_ends": sum(r["detected"] for r in rec["events"]),
            "detected_earliest_ends": sum(x["detected"] for x in early["events"]),
            "false_alerts_recorded_ends": len(rec["false_alerts"]),
            "false_alerts_earliest_ends": len(early["false_alerts"])}


def launch_bootstrap(per_launch: list[tuple[int, int]], reps: int, seed: int) -> list[float] | None:
    """95% interval for detected/confirmed by resampling whole launches (the replication unit)."""
    per = [x for x in per_launch]
    if not per or sum(n for _, n in per) == 0:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        s = [per[i] for i in rng.integers(0, len(per), len(per))]
        n = sum(x[1] for x in s)
        if n:
            vals.append(sum(x[0] for x in s) / n)
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)] if vals else None


# ---------- the two behaviours Mark asked to see before sealing ----------

def demo() -> dict:
    """Synthetic, two back-to-back segments of one attempt:
    A: core 0-20 s, visible clip 0-22 s (AFTER = 20-22).  B: core 20-40 s, visible clip 18-42 s (BEFORE = 18-20).
    Case 1: a right crossing 18.0-21.5 s (its return is visible in A's AFTER).
    Case 2: a right crossing 18.0-23.0 s (still past at A's last visible frame, 22.0 s).
    Both get an 8.0-rule alert at 19.0 s, 1.0 s after the start. The rows are exactly what Mark would type."""
    key = [{"segment_id": "A", "launch": "L01", "attempt": 0, "index": 0, "core": [0.0, 20.0], "clip": [0.0, 22.0]},
           {"segment_id": "B", "launch": "L01", "attempt": 0, "index": 1, "core": [20.0, 40.0], "clip": [18.0, 42.0]}]
    cases = {
        "case 1 (18.0-21.5 s)": ["A,crossing,right,18.00,21.50,,,,,,return visible in A's AFTER",
                                 "B,continuing,right,,3.50,,,,,,already past at B's core start (clip 2.00 s)"],
        "case 2 (18.0-23.0 s)": ["A,crossing,right,18.00,after_clip,,,,,,still past at A's last frame (22.00 s)",
                                 "B,continuing,right,,5.00,,,,,,already past at B's core start (clip 2.00 s)"],
    }
    out = {"segments": key, "cases": {}}
    import tempfile
    for name, rows in cases.items():
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "labels.csv"
            f.write_text("\n".join([",".join(LABEL_COLUMNS)] + rows) + "\n", encoding="utf-8")
            labels = read_labels(f, ["A", "B"])
        joined = join_events(key, labels)
        m = match(joined["events"], [{"t": 19.0, "side": "right", "alert": "rule_8"}], joined["ambiguous"])
        out["cases"][name] = {"labels.csv rows": rows, "crossings_counted": len(joined["events"]),
                              "joined": [{k: e[k] for k in ("start", "end", "side")} for e in joined["events"]],
                              "problems": joined["problems"],
                              "alert_at_19.0": {k: m["events"][0][k] for k in ("detected", "timing_error_s", "late")},
                              "false_alerts": len(m["false_alerts"])}
    return out


# ---------- protocol, gate, packet and scoring ----------

def capture_ready(case_dir: Path) -> dict:
    """The verified gfxcapture setup (replaces the failed first capture test's flag): retry 1 showed D's input and
    steering unchanged with recording on, and pass-3 attempts 9-10 recorded live, aligned video through full laps."""
    case_dir = Path(case_dir)
    r = read_json(case_dir / "checks" / "capture_retry_1" / "capture_retry.json")
    ic = r["input_check"]["across_max_mad_vs_last_off_frame"]
    input_ok = r["capture_mode"] == "gfxcapture" and ic["on"] <= max(ic["off_after"], ic["off_before"]) + 0.5 \
        and r["input_check"]["on_frames_identical_to_an_off_frame"] == 0
    drives = {}
    for a in (9, 10):
        m = read_json(case_dir / "checks" / f"manual_calibration_3_attempt{a}" / "manual_calibration.json")
        offs = [s["video_departure"].get("offset_s") for s in m["alignment_from_rest"]["starts"]]
        drives[a] = {"live": bool(m["moving_vs_still"]["ok"]), "restarts": len(offs),
                     "within_0.25": sum(o is not None and abs(o) <= 0.25 for o in offs)}
    ok = input_ok and all(d["live"] for d in drives.values())
    return {"ok": ok, "capture_mode": "gfxcapture", "input_unchanged": input_ok, "live_aligned_drives": drives}


def protocol(case_dir: Path) -> dict:
    from repairbench.adapters.hijacksim_surface import SURFACE_PARAMS
    ckpt = PROJECT_ROOT / "runs" / "cnn" / SURFACE_PARAMS["policy_run"] / "model_best.pt"
    saf = _toml("configs/drive.toml")["safety"] if "safety" in _toml("configs/drive.toml") else {}
    return {"name": TRIAL["protocol_name"], "plan": "ROADEDGE_TRIAL_PLAN_v3.md", "rule": RULE,
            "fixed": {"checkpoint": SURFACE_PARAMS["policy_run"], "checkpoint_sha256": sha256_path(ckpt),
                      "runner_sha256": sha256_path(PROJECT_ROOT / "hijacksim/drive/closed_loop.py"),
                      "runner_reset_rules": saf, "track": TRIAL["track"]},
            "parameters": TRIAL, "label_columns": LABEL_COLUMNS,
            "alerts": {"rule_8": "car-centre |cte| > 8.0 for 10 frames once node tracking is trusted (the runner's "
                                 "own off-road flag); side = sign of cte; stuck and wrong-way flags reported apart",
                       "height_roll": "body below road height 0.07364 by > 0.0005 with |roll| >= 0.4 deg, or by >= 0.003, "
                                      "for 10 frames; side = roll sign, or cte sign when level"},
            "matching": match.__doc__,
            "alignment": ALIGNMENT_RULES,
            "joining": join_events.__doc__,
            "scorable": "labeled core time minus unclear segments, hidden intervals, 2 s after each reset, and any "
                        "launch whose start alignment fails",
            "report": "by launch and side: confirmed crossings; per alert: detected/confirmed (late flagged), false "
                      "alerts per scorable minute, timing errors; totals with launch-resampled 95% intervals",
            "never": "steer, reset or stop the car; compute alerts before the labels are sealed"}


def dry_run(case_dir: Path) -> dict:
    """Everything that can be shown without a simulator, a launch or a label. Writes nothing."""
    from repairbench.seal import is_sealed
    case_dir = Path(case_dir)
    spans = [(0.0, 185.0)]                                   # one clean ~3-lap launch
    segs = plan_segments(spans)
    spans_r = [(0.0, 70.0), (70.1, 185.0)]                   # the same launch with one reset at 70 s
    segs_r = plan_segments(spans_r)
    return {"protocol": protocol(case_dir), "capture_ready": capture_ready(case_dir),
            "sealed_already": is_sealed(case_dir, TRIAL["protocol_name"]),
            "segments_example": {"no_reset": len(segs), "one_reset": len(segs_r),
                                 "last_core_after_reset": segs_r[-1]["core"], "first_clip_after_reset": segs_r[4]["clip"]},
            "workload": {"segments_estimated": f"about {12 * len(segs)} for 12 launches of ~3 min",
                         "label_minutes_estimated": f"{round(12 * len(segs) * 1.0)}-{round(12 * len(segs) * 1.5)}"},
            "demo": demo()}


def _drive_with_gfxcapture(policy, out: Path, video: Path, lid: str, logs: Path) -> float:
    """One fresh simulator, the chase view recorded with gfxcapture (HUD masked), the unchanged runner driving."""
    from hijacksim.drive.closed_loop import drive_one, ensure_sim, stop_sim
    from hijacksim.log import get_logger
    from repairbench.adapters.hijacksim_surface import _wait_for_window, start_lavfi_capture, stop_capture
    cfg, silver_cfg = _toml("configs/drive.toml"), _toml("configs/silver.toml")
    tlog = get_logger("repairbench.trial", lid, logs / f"{lid}.log")
    proc = cap = None
    t_cap = None
    try:
        proc = ensure_sim(cfg, tlog)
        win = _wait_for_window(proc)
        full_size_window(win[0])                       # launch 1 recorded a 146x28 minimized window (2026-11-27)
        cap, t_cap = start_lavfi_capture(win, video, TRIAL["fps"], "gfxcapture")
        drive_one(policy, policy.manifest["model"], TRIAL["track"], cfg, silver_cfg, out, TRIAL["laps_target"],
                  TRIAL["max_s"], tlog)
    finally:
        if cap:
            stop_capture(cap)
        stop_sim(proc, cfg, tlog)
    return t_cap


MIN_WINDOW = (1280, 700)          # the chase view must be at least this big, or the tyres can't be labeled


def full_size_window(hwnd: int, timeout_s: float = 30.0) -> tuple[int, int]:
    """Restore the simulator window if it's minimized and wait until its drawable area is full size. The recorder
    crops to the window's size at the moment it starts, so starting on a minimized window records a sliver."""
    import ctypes
    from repairbench.adapters.hijacksim_surface import client_rect
    user32 = ctypes.windll.user32
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)                 # SW_RESTORE
        _, _, w, h = client_rect(hwnd)
        if w >= MIN_WINDOW[0] and h >= MIN_WINDOW[1]:
            return w, h
        time.sleep(0.5)
    raise RuntimeError(f"the simulator window stayed {w}x{h}; not recording a launch at that size")


def video_size(video: Path) -> tuple[int, int]:
    out = subprocess.run([shutil.which("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout
    w, h = (int(x) for x in out.strip().split(",")[:2])
    return w, h


def video_coverage(video: Path, rows: list[dict], min_share: float = 0.98, max_gap_s: float = 1.0) -> dict:
    """Does the video cover the whole drive? Share of telemetry frames with a video frame within 0.1 s, and the
    longest stretch of drive with no video frame."""
    from repairbench.adapters.hijacksim_surface import frame_wall_times
    w = frame_wall_times(video)
    t = np.array([float(r["t_frame_recv"]) for r in rows])
    j = np.clip(np.searchsorted(w, t), 1, len(w) - 1)
    near = np.minimum(np.abs(w[j] - t), np.abs(w[j - 1] - t)) <= 0.1
    inside = w[(w >= t[0]) & (w <= t[-1])]
    gaps = np.diff(np.r_[t[0], inside, t[-1]]) if len(inside) else np.array([t[-1] - t[0]])
    share = float(near.mean())
    return {"covered_share": round(share, 4), "longest_gap_s": round(float(gaps.max()), 2),
            "video_s": round(float(w[-1] - w[0]), 1), "drive_s": round(float(t[-1] - t[0]), 1),
            "ok": share >= min_share and float(gaps.max()) <= max_gap_s}


def run_launches(case_dir: Path, log) -> dict:
    """The 12 launches. Needs the sealed protocol, the capture gate, and the checkpoint and runner unchanged since
    sealing. No alert is computed here: that waits for the sealed labels."""
    from repairbench.adapters.hijacksim_surface import _policy
    from repairbench.seal import load_sealed
    case_dir = Path(case_dir)
    proto, _ = load_sealed(case_dir, TRIAL["protocol_name"])
    if not capture_ready(case_dir)["ok"]:
        raise RuntimeError("the capture gate is not met")
    policy, ckpt = _policy()
    if sha256_path(ckpt / "model_best.pt") != proto["fixed"]["checkpoint_sha256"]:
        raise RuntimeError("checkpoint on disk does not match the sealed sha256")
    if sha256_path(PROJECT_ROOT / "hijacksim/drive/closed_loop.py") != proto["fixed"]["runner_sha256"]:
        raise RuntimeError("the runner changed since the protocol was sealed")
    done = []
    for i in range(TRIAL["launches"]):
        lid = f"L{i + 1:02d}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
        out = case_dir / "trial" / "launches" / lid
        if out.exists():
            raise RuntimeError(f"{out} exists; launches are never overwritten")
        vid = case_dir / "trial" / "video" / f"{lid}.mkv"
        t_cap = _drive_with_gfxcapture(policy, out, vid, lid, case_dir / "logs")
        size = video_size(vid)
        write_json_atomic(out / "capture.json", {"capture_started_wall": t_cap, "mode": "gfxcapture",
                                                 "video_size": list(size)})
        if size[0] < MIN_WINDOW[0] or size[1] < MIN_WINDOW[1]:
            raise RuntimeError(f"{lid}: recorded video is {size[0]}x{size[1]}; stopping before any further launch")
        cover = video_coverage(vid, load_rows(out))      # two first-run videos stopped after 7 s and 41 s
        write_json_atomic(out / "capture.json", {"capture_started_wall": t_cap, "mode": "gfxcapture",
                                                 "video_size": list(size), "coverage": cover})
        if not cover["ok"]:
            raise RuntimeError(f"{lid}: video covers only {cover['covered_share']:.0%} of the drive; stopping")
        done.append(lid)
        log.event("trial.launch", launch=lid)
    return {"launches": done}


def launch_alignment(rows: list[dict], video: Path) -> dict:
    """Leave-rest alignment at the launch start (the car sits still through the runner's settle before D moves)."""
    from repairbench.adapters.hijacksim_surface import scene_change, video_departure
    t = np.array([float(r["t_frame_recv"]) for r in rows])
    v = np.array([float(r["telemetry"].get("speed") or 0.0) for r in rows])
    moving = np.flatnonzero(v > 0.0005)
    if not len(moving):
        return {"offset_s": None, "ok": False, "why": "the car never moved"}
    w, ch = scene_change(video)
    d = video_departure(w, ch, float(t[moving[0]]))
    off = d.get("offset_s")
    return {**d, "ok": off is not None and abs(off) <= TRIAL["align_tol_s"]}


def build_packet(case_dir: Path) -> dict:
    """Every launch cut into segments, pooled, shuffled and anonymized. The key stays in withheld/. New folder only."""
    case_dir = Path(case_dir)
    packet = case_dir / "trial" / "packet"
    if packet.exists():
        raise RuntimeError(f"{packet} exists; the packet is built once")
    plan, align = [], {}
    for run in sorted((case_dir / "trial" / "launches").iterdir()):
        rows = load_rows(run)
        video = case_dir / "trial" / "video" / f"{run.name}.mkv"
        align[run.name] = launch_alignment(rows, video)
        t = np.array([float(r["t_frame_recv"]) for r in rows])
        ri = np.array([int(r["reset_index"]) for r in rows])
        for s in plan_segments(attempts(t, ri)):
            plan.append(dict(s, launch=run.name, video=str(video)))
    random.Random(TRIAL["seed"]).shuffle(plan)
    packet.mkdir(parents=True)
    key = []
    for n, s in enumerate(plan, 1):
        sid = f"G{n:03d}"
        cut_segment(Path(s["video"]), s["clip"], s["core"], packet / f"{sid}.mp4")
        key.append({k: v for k, v in s.items() if k != "video"} | {"segment_id": sid})
    write_text_atomic(packet / "LABELING.md", labeling_text())
    with open(packet / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(LABEL_COLUMNS)
    write_json_atomic(case_dir / "withheld" / "trial_segment_key.json", {"key": key, "alignment": align,
                                                                          "built_utc": utc_now()})
    return {"segments": len(key), "launches": len(align), "alignment_ok": {k: v["ok"] for k, v in align.items()}}


def labeling_text() -> str:
    c, lead = TRIAL["core_s"], TRIAL["lead_s"]
    cols = ", ".join(LABEL_COLUMNS)
    return f"""# Labeling the trial segments

Each video is one stretch of driving from the camera behind the car, in random order, from all launches mixed
together. Nothing else is shown, on purpose. A clock (clip seconds) is in the bottom-left corner. The first {lead:g} s
are marked BEFORE and the last {lead:g} s AFTER: those are context only. The part in between (about {c:g} s) is the
segment you label.

**The rule.** {RULE}

**Write rows in `labels.csv`** (columns: {cols}):
- A crossing that **starts** in the unmarked part: `event = crossing`, `side`, `start_s` (clock time of the first
  frame with any tyre part past the stripe's outer edge), and `end_s` = the first frame with no tyre past it,
  **wherever you can see it in this clip, AFTER footage included**. Only if a tyre is still past at the very last
  frame of the clip (the end of AFTER), write `end_s = after_clip`.
- A crossing that is **already past the line when the unmarked part begins** (it started in BEFORE or earlier):
  `event = continuing`, `side`, `end_s` (or `after_clip`). Write this row even if you also saw the start in BEFORE.
  Do not write it as a crossing: the segment where it started already counts it.
- No crossing starts or continues in this segment: one row, `event = none`.
- Cannot tell for the segment as a whole: one row, `event = unclear_segment`.
- **Not sure of a boundary** (blur, shadow, a wheel hidden): `start_sure = no` and `start_range = from-to` in clip
  seconds (same for the end).
- **Wheels hidden**: `hidden = from-to; from-to` for the clip seconds where the wheels on that side cannot be seen.

Label from the video alone and keep your first judgment.
"""


def lock_labels(case_dir: Path, labels_csv: Path, note: Path | None = None) -> dict:
    """Read the labels and seal them. After this nothing in them can change; only then are alerts computed.
    A labeling note (how Mark actually timed things) is sealed with them, word for word, with its sha256, together
    with RETURN_TIMING and END_FLAG_RULE, so the flag rule is fixed before any alert exists."""
    from repairbench.seal import seal
    case_dir = Path(case_dir)
    key = read_json(case_dir / "withheld" / "trial_segment_key.json")["key"]
    labels = read_labels(labels_csv, [k["segment_id"] for k in key])
    body: dict[str, Any] = {"labels": labels, "source_sha256": sha256_path(Path(labels_csv))}
    if note is not None:
        body["labeling_note"] = {"file": Path(note).name, "sha256": sha256_path(Path(note)),
                                 "text": Path(note).read_text(encoding="utf-8"),
                                 "return_timing": RETURN_TIMING, "end_flag_rule": END_FLAG_RULE}
    entry = seal(case_dir, TRIAL["labels_name"], "labels", body)
    return {"rows": len(labels), "labeling_note": body.get("labeling_note", {}).get("file"), "sealed": entry}


def launch_report(events: list[dict], alerts: dict[str, list[dict]], ambiguous: list[dict], minutes: float,
                  first_attempt_end: float) -> dict:
    """One analysed launch, by side and alert. Every crossing and alert is tagged alignment_basis: 'verified' in the
    first attempt (checked at the launch start), 'carried' after a reset (not independently checkable)."""
    def basis(t: float) -> str:
        return "verified" if t <= first_attempt_end + 1e-6 else "carried"

    row: dict[str, Any] = {"scorable_minutes": round(minutes, 2)}
    for a in ("rule_8", "height_roll"):
        m = match(events, alerts[a], ambiguous)
        for side in ("left", "right"):
            es = [dict(e, alignment_basis=basis(e["start"])) for e in m["events"] if e["side"] == side]
            fa = [dict(x, alignment_basis=basis(x["t"])) for x in m["false_alerts"] if x["side"] == side]
            cell = {"confirmed": len(es), "detected": sum(e["detected"] for e in es), "late": sum(e["late"] for e in es),
                    "duplicates": sum(e["duplicates"] for e in es), "false_alerts": len(fa),
                    "false_alerts_per_min": round(len(fa) / minutes, 3) if minutes else None,
                    "excluded_alerts": sum(x["side"] == side for x in m["excluded_alerts"])}
            for b in ("verified", "carried"):
                eb = [e for e in es if e["alignment_basis"] == b]
                cell[b] = {"confirmed": len(eb), "detected": sum(e["detected"] for e in eb),
                           "late": sum(e["late"] for e in eb),
                           "timing_errors_s": [e["timing_error_s"] for e in eb if e["detected"]],
                           "false_alerts": sum(x["alignment_basis"] == b for x in fa)}
            row.setdefault(side, {})[a] = cell
    return row


def score(case_dir: Path) -> dict:
    """Once, after the labels are sealed: join, compute alerts, match, report by launch and side (ALIGNMENT_RULES)."""
    from repairbench.seal import is_sealed, load_sealed
    case_dir = Path(case_dir)
    out = case_dir / "trial" / "result.json"
    if out.exists():
        raise RuntimeError("the trial is already scored; this step runs once")
    if not is_sealed(case_dir, TRIAL["labels_name"]):
        raise RuntimeError("seal the labels first (surface-trial-lock)")
    sealed_labels = load_sealed(case_dir, TRIAL["labels_name"])[0]
    labels = sealed_labels["labels"]
    kd = read_json(case_dir / "withheld" / "trial_segment_key.json")
    key, align = kd["key"], kd["alignment"]
    joined = join_events(key, labels)
    report: dict[str, Any] = {"by_launch": {}, "excluded_launches": {}, "problems": joined["problems"],
                              "alignment_rules": ALIGNMENT_RULES,
                              "return_timing": sealed_labels.get("labeling_note", {}).get("return_timing"),
                              "end_flag_rule": sealed_labels.get("labeling_note", {}).get("end_flag_rule")}
    sens = {a: {"flagged_alerts": 0, "flagged_crossings": 0, "detected_recorded_ends": 0,
                "detected_earliest_ends": 0, "false_alerts_recorded_ends": 0, "false_alerts_earliest_ends": 0}
            for a in ("rule_8", "height_roll")}
    totals = {a: {s: {"all": [], "verified": []} for s in ("left", "right")} for a in ("rule_8", "height_roll")}
    unclear_ids = {lab["segment_id"] for lab in labels if lab["event"] == "unclear_segment"}
    for lid in sorted({k["launch"] for k in key}):
        if not align[lid]["ok"]:
            report["excluded_launches"][lid] = f"launch-start alignment failed or unmeasurable: {align[lid]}"
            continue
        rows = load_rows(case_dir / "trial" / "launches" / lid)
        t = np.array([float(r["t_frame_recv"]) for r in rows])
        spans = attempts(t, np.array([int(r["reset_index"]) for r in rows]))
        ev = [e for e in joined["events"] if e["launch"] == lid]
        amb = [x for x in joined["ambiguous"] if x["launch"] == lid]
        segs = [k for k in key if k["launch"] == lid]
        unclear = sum(k["core"][1] - k["core"][0] for k in segs if k["segment_id"] in unclear_ids)
        hidden = sum(x["t"][1] - x["t"][0] for x in amb if x["why"] == "hidden wheels")
        minutes = max(0.0, sum(k["core"][1] - k["core"][0] for k in segs) - unclear - hidden
                      - (len(spans) - 1) * TRIAL["settle_after_reset_s"]) / 60
        al = alerts_for_launch(rows)
        row = launch_report(ev, al, amb, minutes, spans[0][1])
        row["not_crossing_claims"] = al["rule_8_not_crossing_claims"]
        row["resets"] = len(spans) - 1
        # the timed returns are upper bounds (RETURN_TIMING): flag what depends on them, next to the official counts
        row["end_time_flags"] = {a: end_time_flags(ev, al[a], amb) for a in ("rule_8", "height_roll")}
        for a, f in row["end_time_flags"].items():
            for k in sens[a]:
                sens[a][k] += len(f[k]) if isinstance(f[k], list) else f[k]
        for a in ("rule_8", "height_roll"):
            for side in ("left", "right"):
                c = row[side][a]
                totals[a][side]["all"].append((c["detected"], c["confirmed"]))
                totals[a][side]["verified"].append((c["verified"]["detected"], c["verified"]["confirmed"]))
        report["by_launch"][lid] = row
    n = len(report["by_launch"])
    report["launches_analysed"] = f"{n} of {TRIAL['launches']}"
    report["totals"] = {a: {s: {b: {"detected": sum(x[0] for x in v), "confirmed": sum(x[1] for x in v),
                                    "launch_resampled_95": launch_bootstrap(v, TRIAL["bootstrap_reps"], TRIAL["seed"])}
                                for b, v in d.items()} for s, d in sides.items()} for a, sides in totals.items()}
    report["end_time_sensitivity"] = sens
    report["scored_utc"] = utc_now()
    write_json_atomic(out, report)
    return report


def capture_check(case_dir: Path, max_s: float = 20.0) -> dict:
    """A short UNSCORED recording through the exact launch path (fresh sim, window guard, gfxcapture, D driving via
    the unchanged runner), written to checks/, never to trial/launches. Reports size, motion and a frame sheet."""
    from repairbench.adapters.hijacksim_surface import _policy, scene_change, sheet_from_video
    import cv2
    case_dir = Path(case_dir)
    folder = case_dir / "checks" / f"trial_capture_check_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
    policy, _ = _policy()
    old = TRIAL["max_s"]
    TRIAL["max_s"] = max_s
    try:
        _drive_with_gfxcapture(policy, folder / "drive", folder / "check.mkv", folder.name, case_dir / "logs")
    finally:
        TRIAL["max_s"] = old
    size = video_size(folder / "check.mkv")
    w, ch = scene_change(folder / "check.mkv")
    times = [w[0] + (w[-1] - w[0]) * k / 15 for k in range(16)]
    cv2.imwrite(str(folder / "sheet.png"), sheet_from_video(folder / "check.mkv", w, times, 480))
    res = {"unscored": True, "video_size": list(size), "frames": int(len(w)), "seconds": round(float(w[-1] - w[0]), 1),
           "median_change": round(float(np.median(ch)), 3), "share_frames_changing": round(float(np.mean(ch > 1.0)), 3),
           "size_ok": size[0] >= MIN_WINDOW[0] and size[1] >= MIN_WINDOW[1]}
    write_json_atomic(folder / "capture_check.json", res)
    return dict(res, folder=str(folder))
