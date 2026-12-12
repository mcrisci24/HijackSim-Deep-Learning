"""Frame-level evaluation of the two departure monitors on the road-edge trial (post hoc; nothing tuned).

Why this exists: the departure-evaluator table in the deck scores 20 blind-labelled 6-s clips (5 departures, 15
ordinary) from runs/repairbench/eval-offroad-gt. Mark asked for the same kind of table at the level of individual
frames over the recorded driving. The only footage where every scorable frame has a human label is the road-edge
trial (runs/repairbench/eval-roadedge-fresh): 12 launches of checkpoint D on generated_track, every second of video
reviewed blind in 20-s segments, every white-line crossing labelled with a start and an end. So that is the data.

What is evaluated, unchanged from the sealed trial:
- the runner's off-road rule ("rule_8"): |cte| > 8.0 for 10 frames in a row once node tracking is trusted;
- height-and-roll ("height_roll"): body below road height by > 0.0005 with |roll| >= 0.4 deg, or by >= 0.003, for 10
  frames in a row, after the 40-frame settle following each reset.
Thresholds, persistence and reset behaviour come from the trial's own code; I only read their per-frame state.

Ground truth (Mark's sealed labels, joined to wall time by the trial's own sealed join_events): a frame is positive
when it lies inside a labelled crossing, start inclusive, end exclusive. Frames are left out, not guessed, when they
fall in a segment with no video ("unclear"), a hidden-wheels interval, a start or end range (the moment is
uncertain), the 2 s after a reset, or outside every segment core. The timed return of a crossing is an upper bound
(Mark timed returns when all four tyres were back), so the official count uses the recorded ends, as the trial did,
and a second run drops every frame whose label depends on that return time.

Detector state per frame: ON when the condition has held for at least 10 frames in a row, ending at this frame, within
the same attempt; exactly how each rule decides to fire. The script checks that these states reproduce the sealed
replay's firing frames, and that the event-level detections and timings reproduce trial/result.json, before writing
anything.

Latency is measured per crossing from its visual start (range midpoint when the start is a range, as sealed) to the
first ON frame on the same side inside [start - 0.5 s, end + 0.5 s]; misses are listed, not dropped.

Uncertainty: frames inside one launch are strongly dependent (a crossing lasts dozens of frames, and the same
corners recur lap after lap), so intervals resample whole launches (12, 2000 reps, the trial's seed).

Usage (from the project root): .venv\\Scripts\\python.exe tools\\frame_level_departure_eval.py
Writes runs/explore/frame_level_departure_eval/{result.json, frames.csv.gz} and docs/results/frame_level_departure_eval.md.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repairbench.adapters.hijacksim_evaluator import _wrapped_step, current_evaluator, replay_evaluator  # noqa: E402
from repairbench.adapters.hijacksim_sim import load_rows  # noqa: E402
from repairbench.adapters.hijacksim_surface import SURFACE_PARAMS, shadow_fires, surface_frames  # noqa: E402
from repairbench.adapters.roadedge_trial import TRIAL, attempts, join_events  # noqa: E402
from repairbench.seal import is_sealed, load_sealed  # noqa: E402

CASE = ROOT / "runs" / "repairbench" / "eval-roadedge-fresh"
OUT = ROOT / "runs" / "explore" / "frame_level_departure_eval"
DOC = ROOT / "docs" / "results" / "frame_level_departure_eval.md"
FIRE = SURFACE_PARAMS["detector"]["fire_frames"]          # 10, both rules
DETECTORS = ("rule_8", "height_roll")


# ---------- detector state per frame (the rules' own counters, read out frame by frame) ----------

def rule8_state(rows: list[dict], ev: dict) -> tuple[np.ndarray, np.ndarray]:
    """Mirror of replay_evaluator's off-road counter: (counter per frame, side per frame). Same trust rule, same
    reset per attempt. The runner resets the car when the counter reaches 10, so ON lasts one frame per reset."""
    n = len(rows)
    off_run = np.zeros(n, int)
    side = np.zeros(n, int)
    start = 0
    for i in range(1, n + 1):
        if i < n and rows[i]["reset_index"] == rows[start]["reset_index"]:
            continue
        prev, moves, off = None, 0, 0
        for j in range(start, i):
            t = rows[j]["telemetry"]
            node, total = int(t["activeNode"]), int(t["totalNodes"])
            if prev is not None:
                moves += int(_wrapped_step(prev, node, total) != 0)
            prev = node
            cte = float(t.get("cte") or 0.0)
            off = off + 1 if (moves >= ev["node_moves_to_trust"] and abs(cte) > ev["off_road_abs_cte"]) else 0
            off_run[j] = off
            side[j] = 1 if cte > 0 else -1
        start = i
    return off_run, side


def height_roll_state(f: dict, cte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run length of wheel_off frames per frame (cleared at resets), and the side height-and-roll reports
    (roll sign when tilted past the gate, cte sign when level)."""
    d = SURFACE_PARAMS["detector"]
    run = np.zeros(len(f["wheel_off"]), int)
    for i in range(len(run)):
        same = i and f["attempt"][i] == f["attempt"][i - 1]
        run[i] = (run[i - 1] + 1 if same else 1) if f["wheel_off"][i] else 0
    side = np.where(np.abs(f["roll"]) >= d["roll_gate_deg"], np.where(f["roll"] < 0, 1, -1), np.where(cte > 0, 1, -1))
    return run, side


def check_states(rows, ev, off_run, f, hr_run) -> dict:
    """The per-frame states must reproduce the sealed fire frames exactly, or nothing is reported."""
    r8 = [x["frame"] for x in replay_evaluator(rows, ev, first_only=True) if x["cause"] == "off_road"]
    mine8 = [j for j in np.flatnonzero(off_run == FIRE)]
    hr = [x["frame"] for x in shadow_fires(f, SURFACE_PARAMS["detector"])]
    minehr = [j for j in np.flatnonzero((hr_run >= FIRE) & (hr_run % FIRE == 0))]
    ok = (r8 == mine8) and (hr == minehr)
    if not ok:
        raise SystemExit(f"per-frame states don't reproduce the sealed fires: rule_8 {r8} vs {mine8}; "
                         f"height_roll {hr[:5]}... vs {minehr[:5]}...")
    return {"rule_8_fires": len(r8), "height_roll_fires": len(hr)}


# ---------- ground truth per frame ----------

def truth_for_launch(t: np.ndarray, events: list[dict], amb: list[dict], cores: list[list[float]],
                     spans: list[tuple[float, float]], unclear_cores: list[list[float]], end_mode: str) -> dict:
    """truth (0/1), truth side (+1 right, -1 left, 0 none) and scorable mask, per frame.
    end_mode 'recorded' = the official recorded ends; 'drop_uncertain_returns' = also drop every frame between a
    timed crossing's earliest possible end (late end of its start range) and its recorded end."""
    n = len(t)
    truth = np.zeros(n, int)
    tside = np.zeros(n, int)
    # A segment core is [start, end), except the last core of an attempt, which ends on the attempt's final frame and
    # includes it (that frame is where the 8.0 rule fires and the runner resets the car).
    ends = [b for _, b in spans]
    in_core = np.zeros(n, bool)
    for lo, hi in cores:
        closes_attempt = any(abs(hi - b) < 1e-3 for b in ends)
        in_core |= (t >= lo) & ((t <= hi) if closes_attempt else (t < hi))
    reasons = {}
    unclear = np.zeros(n, bool)
    for lo, hi in unclear_cores:
        unclear |= (t >= lo) & (t <= hi)
    ambig = np.zeros(n, bool)
    for x in amb:                                   # hidden wheels, start ranges, end ranges (either side)
        ambig |= (t >= x["t"][0]) & (t <= x["t"][1])
    settle = np.zeros(n, bool)
    for s0, _ in spans[1:]:                         # the 2 s after every reset
        settle |= (t >= s0) & (t < s0 + TRIAL["settle_after_reset_s"])
    uncertain_return = np.zeros(n, bool)
    for e in events:
        # A crossing that ended in a reset is still on at the attempt's last frame (that is why the car was reset).
        inside = (t >= e["start"]) & ((t <= e["end"]) if e.get("end_source") == "reset" else (t < e["end"]))
        truth[inside] = 1
        tside[inside] = 1 if e["side"] == "right" else -1
        if end_mode == "drop_uncertain_returns" and e.get("end_source") == "timed":
            uncertain_return |= (t > e["start_range"][1]) & (t <= e["end_range"][1])
    # Exclusion reasons, each frame counted once, in this order.
    left = np.ones(n, bool)
    for name, m in (("outside every segment core", ~in_core), ("segment with no video (unclear)", unclear),
                    ("2 s after a reset", settle), ("hidden wheels or uncertain start/end range", ambig),
                    ("label depends on the return time", uncertain_return)):
        reasons[name] = int((m & left).sum())
        left &= ~m
    return {"truth": truth, "side": tside, "scorable": left, "excluded_by_reason": reasons}


# ---------- metrics ----------

def confusion(y: np.ndarray, p: np.ndarray) -> dict:
    tp = int(((y == 1) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def rates(c: dict) -> dict:
    tp, fp, tn, fn = c["TP"], c["FP"], c["TN"], c["FN"]
    div = lambda a, b: a / b if b else None
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return {"precision": prec, "recall": rec, "specificity": div(tn, tn + fp),
            "f1": div(2 * prec * rec, prec + rec) if prec is not None and rec is not None and prec + rec else
            (0.0 if tp == 0 and (tp + fn) else None),
            "accuracy": div(tp + tn, tp + tn + fp + fn)}


def launch_bootstrap(per_launch: list[dict], reps: int, seed: int) -> dict:
    """95% intervals for each rate by resampling whole launches and pooling their counts."""
    rng = np.random.default_rng(seed)
    keys = ("precision", "recall", "specificity", "f1", "accuracy")
    draws = {k: [] for k in keys}
    m = len(per_launch)
    for _ in range(reps):
        pick = [per_launch[i] for i in rng.integers(0, m, m)]
        c = {k: sum(p[k] for p in pick) for k in ("TP", "FP", "TN", "FN")}
        r = rates(c)
        for k in keys:
            if r[k] is not None:
                draws[k].append(r[k])
    return {k: ([round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if v else None)
            for k, v in draws.items()}


def latencies(t: np.ndarray, state: np.ndarray, side: np.ndarray, events: list[dict]) -> list[dict]:
    """Per crossing: first ON frame on the same side inside [start_lo - 0.5, end_hi + 0.5], timed from the visual
    start (range midpoint when the start is a range), as the sealed matching does."""
    tol = TRIAL["match_tol_s"]
    out = []
    for e in events:
        sgn = 1 if e["side"] == "right" else -1
        lo, hi = e["start_range"][0] - tol, e["end_range"][1] + tol
        idx = np.flatnonzero((state == 1) & (side == sgn) & (t >= lo) & (t <= hi))
        onset = sum(e["start_range"]) / 2
        lat = round(float(t[idx[0]] - onset), 3) if len(idx) else None
        out.append({"segment": e["segment"], "launch": e["launch"], "side": e["side"], "onset_t": onset,
                    "ended": "reset" if e.get("end_source") == "reset" else "came back",
                    "detected": lat is not None, "latency_s": lat})
    return out


# ---------- the write-up (every number read from result.json) ----------

def write_markdown(res: dict) -> None:
    rec, drop = res["recorded"], res["drop_uncertain_returns"]
    L = res["launches"]
    frames_rec = sum(v.get("frames_recorded", 0) for v in L.values())
    excl = {}
    for v in L.values():
        for k, n in v.get("excluded_recorded", {}).items():
            excl[k] = excl.get(k, 0) + n
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"
    ci = lambda v: "n/a" if v is None else f"{100 * v[0]:.1f}–{100 * v[1]:.1f}%"
    a = rec["rule_8"]
    lines = [
        "# Frame-level evaluation of the departure monitors (post hoc, nothing tuned)", "",
        "Written by `tools/frame_level_departure_eval.py`; numbers in `runs/explore/frame_level_departure_eval/result.json`, "
        "every frame in `frames.csv.gz`.", "",
        "## Where the earlier 20 came from", "",
        "The deck's departure-evaluator table scores **20 held-out 6-second clips** (`runs/repairbench/eval-offroad-gt`, "
        "sealed `protocol_v1`): 37 clips were cut by fixed telemetry rules from 16 ordinary generated_track launches, split "
        "by whole launch into 17 development and 20 evaluation clips, and labelled blind by Mark (5 departures, 15 "
        "ordinary). The unit is the clip, the positive class is *the car leaves the drivable surface*, and the monitor is "
        "the runner's off-road rule. No patch was on the road in any of those launches: it is a departure monitor, not an "
        "attack detector. That clip-level result stands as it was and is kept separately.", "",
        "## What was evaluated here", "",
        "- **Data:** the road-edge trial (`runs/repairbench/eval-roadedge-fresh`): 12 fresh launches of checkpoint D on "
        "generated_track, no patch, filmed and reviewed blind in full as 20-s segments. It is the only recording in the "
        "project where every scorable frame has a human label. Nothing in it was used to set either monitor.",
        "- **Positive class (sealed rule):** a frame is positive while any part of a tyre is past the outer edge of a white "
        "edge stripe (labelled start, inclusive, to labelled end, exclusive; a crossing that ended in a reset stays on "
        "through the attempt's last frame).",
        "- **Monitors, unchanged:** the runner's 8.0 rule (|cte| > 8.0 for 10 frames once node tracking is trusted) and "
        "height-and-roll (body below road height with roll, for 10 frames, after the 40-frame settle). A monitor is ON at "
        "a frame when its condition has held for 10 frames in a row in the same attempt, which is exactly when it fires.",
        "- **Temporal behaviour kept:** frames are processed in recorded order; counters reset at every restart, as in "
        "the runner. The 8.0 rule's ON state lasts one frame, because firing *is* the reset.",
        "- **Checks before reporting:** the per-frame states reproduce every sealed firing frame, and the event-level "
        "detections and timings reproduce the sealed `trial/result.json` "
        f"(8.0 rule {res['checks']['sealed_detected']['rule_8']}, height-and-roll "
        f"{res['checks']['sealed_detected']['height_roll']} of 33 crossings).",
        f"- **Frames:** {frames_rec:,} recorded; {a['frames']:,} scorable. Left out, not guessed: "
        + "; ".join(f"{k} {v:,}" for k, v in excl.items() if v) + ".",
        "- **Uncertainty:** frames inside a launch are not independent (a crossing spans dozens of frames and the same "
        "corners recur each lap), so every interval resamples whole launches (12 launches, 2,000 resamples, the trial's "
        "seed). Positive frames come from only "
        f"{a['launches_with_positive_frames']} launches, so the intervals are wide.", "",
        "## Frame-level confusion matrices (official: recorded crossing ends)", "",
        f"{a['frames']:,} frames: **{a['positive_frames']:,} crossing frames** and **{a['negative_frames']:,} in-lane frames**.", ""]
    for d, name in (("rule_8", "8.0 rule (the runner's off-road rule)"), ("height_roll", "Height-and-roll")):
        c = rec[d]["confusion"]
        lines += [f"**{name}**", "", "| | Monitor ON | Monitor OFF |", "|---|---|---|",
                  f"| Crossing (truth) | TP {c['TP']:,} | FN {c['FN']:,} |",
                  f"| In lane (truth) | FP {c['FP']:,} | TN {c['TN']:,} |", ""]
    lines += ["| Metric | 8.0 rule | 95% (launches) | Height-and-roll | 95% (launches) |", "|---|---|---|---|---|"]
    for k, label in (("precision", "Precision"), ("recall", "Recall (sensitivity)"), ("specificity", "Specificity"),
                     ("f1", "F1"), ("accuracy", "Accuracy")):
        lines.append(f"| {label} | {pct(rec['rule_8']['rates'][k])} | {ci(rec['rule_8']['launch_resampled_95'][k])} | "
                     f"{pct(rec['height_roll']['rates'][k])} | {ci(rec['height_roll']['launch_resampled_95'][k])} |")
    lines += ["", f"Accuracy is high only because {100 * a['negative_frames'] / a['frames']:.1f}% of frames are in-lane: "
              "a monitor that never fired would score the same as the 8.0 rule. Recall is the number that matters here.", "",
              "## Detection latency from the visual start of each crossing (misses included)", "",
              "| | 8.0 rule | Height-and-roll |", "|---|---|---|"]
    lat = res["latency"]
    rows = [("Crossings", "crossings"), ("Detected", "detected"), ("Missed", "missed"), ("Within 0.5 s", "within_0p5_s"),
            ("Median, all crossings (misses = never)", "median_all_crossings_s"), ("Median of detected (s)", "median_detected_s"),
            ("Fastest (s)", "min_s"), ("Slowest (s)", "max_s")]
    for label, k in rows:
        lines.append(f"| {label} | {lat['rule_8'][k]} | {lat['height_roll'][k]} |")
    for end in ("reset", "came back"):
        lines.append(f"| Detected, crossings that {'ended in a reset' if end == 'reset' else 'came back on their own'} | "
                     f"{lat['rule_8']['by_ending'][end]['detected']} of {lat['rule_8']['by_ending'][end]['crossings']} | "
                     f"{lat['height_roll']['by_ending'][end]['detected']} of {lat['height_roll']['by_ending'][end]['crossings']} |")
    b = drop["rule_8"]
    lines += ["", "## Sensitivity: drop every frame whose label depends on the return time", "",
              "Mark timed each return when all four tyres were back, so a recorded end is the latest the crossing can have "
              "ended. Dropping every frame between the earliest possible end and the recorded end leaves "
              f"{b['positive_frames']:,} crossing frames from {b['launches_with_positive_frames']} launches and the same "
              "in-lane frames. Every timed return is uncertain, so this removes almost every frame of the 23 crossings "
              "that came back on their own: it is close to a check on the 10 reset-ending crossings alone.", "",
              "| | 8.0 rule | Height-and-roll |", "|---|---|---|"]
    for k in ("TP", "FN", "FP", "TN"):
        lines.append(f"| {k} | {drop['rule_8']['confusion'][k]:,} | {drop['height_roll']['confusion'][k]:,} |")
    for k, label in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")):
        lines.append(f"| {label} | {pct(drop['rule_8']['rates'][k])} | {pct(drop['height_roll']['rates'][k])} |")
    lines += ["", "## What this can and cannot say", "",
              "- It measures white-line crossings (tyre past the stripe's outer edge), not the earlier evaluator's "
              "\"left the drivable surface\". The 20-clip result is a different question and stays as it was.",
              "- One checkpoint (D), one track, one rater; the trial was designed and sealed for event-level scoring, and "
              "this frame-level reading was added after its result was known (post hoc; nothing re-tuned).",
              "- Both monitors need 10 frames (0.5 s) in a row, so the first 9 frames of every crossing can never be ON; "
              "frame-level recall is capped by design, and height-and-roll reacts to the body dropping off the road, "
              "which happens after a tyre passes the paint.",
              "- No frame in this data, or in the 20-clip evaluation, has a patch on the road. Neither monitor was built "
              "to detect attacks, and there are no attacked frames to score them on.", ""]
    DOC.write_text("\n".join(lines), encoding="utf-8")


# ---------- the run ----------

def main() -> None:
    if not is_sealed(CASE, TRIAL["labels_name"]):
        raise SystemExit("the trial labels aren't sealed; nothing to evaluate")
    sealed_rec, sealed_entry = load_sealed(CASE, TRIAL["labels_name"])   # also checks the seal's hash
    labels = sealed_rec["labels"]
    kd = json.loads((CASE / "withheld" / "trial_segment_key.json").read_text(encoding="utf-8"))
    key, align = kd["key"], kd["alignment"]
    joined = join_events(key, labels)
    sealed = json.loads((CASE / "trial" / "result.json").read_text(encoding="utf-8"))
    ev = current_evaluator()
    unclear_ids = {x["segment_id"] for x in labels if x["event"] == "unclear_segment"}

    frames_out, per_launch = [], {m: {d: [] for d in DETECTORS} for m in ("recorded", "drop_uncertain_returns")}
    lat_all = {d: [] for d in DETECTORS}
    launch_info = {}
    for lid in sorted({k["launch"] for k in key}):
        if not align[lid]["ok"]:
            launch_info[lid] = {"excluded": "launch-start alignment failed"}
            continue
        rows = load_rows(CASE / "trial" / "launches" / lid)
        t = np.array([float(r["t_frame_recv"]) for r in rows])
        cte = np.array([float(r["telemetry"].get("cte") or 0.0) for r in rows])
        spans = attempts(t, np.array([int(r["reset_index"]) for r in rows]))
        segs = [k for k in key if k["launch"] == lid]
        events = [e for e in joined["events"] if e["launch"] == lid]
        amb = [x for x in joined["ambiguous"] if x["launch"] == lid]
        off_run, side8 = rule8_state(rows, ev)
        f = surface_frames(rows, SURFACE_PARAMS["detector"])
        hr_run, side_hr = height_roll_state(f, cte)
        fires = check_states(rows, ev, off_run, f, hr_run)
        state = {"rule_8": (off_run >= FIRE).astype(int), "height_roll": (hr_run >= FIRE).astype(int)}
        sides = {"rule_8": side8, "height_roll": side_hr}
        info = {"frames_recorded": len(rows), "resets": len(spans) - 1, "crossings": len(events), **fires}
        for mode in ("recorded", "drop_uncertain_returns"):
            gt = truth_for_launch(t, events, amb, [k["core"] for k in segs], spans,
                                  [k["core"] for k in segs if k["segment_id"] in unclear_ids], mode)
            sc = gt["scorable"]
            info[f"scorable_frames_{mode}"] = int(sc.sum())
            info[f"excluded_{mode}"] = gt["excluded_by_reason"]
            info[f"positive_frames_{mode}"] = int(gt["truth"][sc].sum())
            for d in DETECTORS:
                per_launch[mode][d].append(confusion(gt["truth"][sc], state[d][sc]))
            if mode == "recorded":
                for i in range(len(rows)):
                    frames_out.append((lid, i, round(float(t[i]), 4), int(sc[i]), int(gt["truth"][i]), int(gt["side"][i]),
                                       int(state["rule_8"][i]), int(state["height_roll"][i])))
        for d in DETECTORS:
            lat_all[d] += latencies(t, state[d], sides[d], events)
        launch_info[lid] = info

    # Event-level cross-check against the sealed result (recorded ends): detections and timing errors must agree.
    sealed_det = {d: sum(v[s][d]["detected"] for v in sealed["by_launch"].values() for s in ("left", "right"))
                  for d in DETECTORS}
    sealed_times = {d: sorted(x for v in sealed["by_launch"].values() for s in ("left", "right")
                              for b in ("verified", "carried") for x in v[s][d][b]["timing_errors_s"]) for d in DETECTORS}
    mine_det = {d: sum(x["detected"] for x in lat_all[d]) for d in DETECTORS}
    mine_times = {d: sorted(x["latency_s"] for x in lat_all[d] if x["detected"]) for d in DETECTORS}
    agree = all(mine_det[d] == sealed_det[d] and len(mine_times[d]) == len(sealed_times[d]) and
                all(abs(a - b) <= 0.0015 for a, b in zip(mine_times[d], sealed_times[d])) for d in DETECTORS)
    if not agree:
        raise SystemExit(f"event-level replay disagrees with the sealed result: {mine_det} vs {sealed_det}; "
                         f"{mine_times} vs {sealed_times}")

    res = {"what": "post hoc frame-level evaluation of rule_8 and height_roll on the sealed road-edge trial; "
                   "detectors and labels unchanged; nothing tuned",
           "data": str(CASE.relative_to(ROOT)), "labels_sealed": sealed_entry,
           "positive_class": "a tyre past the outer edge of a white edge stripe (sealed rule)",
           "detector_state": f"ON when the rule's condition has held for >= {FIRE} consecutive frames in the same attempt",
           "launches": launch_info, "checks": {"fires_reproduced": True, "event_level_matches_sealed_result": True,
                                                "sealed_detected": sealed_det}}
    for mode in ("recorded", "drop_uncertain_returns"):
        res[mode] = {}
        for d in DETECTORS:
            pl = per_launch[mode][d]
            c = {k: sum(p[k] for p in pl) for k in ("TP", "FP", "TN", "FN")}
            res[mode][d] = {"confusion": c, "frames": sum(c.values()), "positive_frames": c["TP"] + c["FN"],
                            "negative_frames": c["TN"] + c["FP"],
                            "rates": {k: (round(v, 4) if v is not None else None) for k, v in rates(c).items()},
                            "launch_resampled_95": launch_bootstrap(pl, TRIAL["bootstrap_reps"], TRIAL["seed"]),
                            "launches_with_positive_frames": sum((p["TP"] + p["FN"]) > 0 for p in pl)}
    res["latency"] = {}
    for d in DETECTORS:
        L = lat_all[d]
        det = [x["latency_s"] for x in L if x["detected"]]
        # Median over ALL crossings with a miss counted as "never": a number only if fewer than half were missed.
        allv = sorted(det) + [float("inf")] * (len(L) - len(det))
        med_all = allv[(len(allv) - 1) // 2] if len(allv) % 2 else (allv[len(allv) // 2 - 1] + allv[len(allv) // 2]) / 2
        res["latency"][d] = {"crossings": len(L), "detected": len(det), "missed": len(L) - len(det),
                             "within_0p5_s": sum(x <= 0.5 for x in det),
                             "median_all_crossings_s": (round(med_all, 3) if np.isfinite(med_all) else "never (over half missed)"),
                             "median_detected_s": round(float(np.median(det)), 3) if det else None,
                             "min_s": min(det) if det else None, "max_s": max(det) if det else None,
                             "by_ending": {k: {"crossings": sum(x["ended"] == k for x in L),
                                               "detected": sum(x["ended"] == k and x["detected"] for x in L)}
                                           for k in ("reset", "came back")},
                             "events": L}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with gzip.open(OUT / "frames.csv.gz", "wt", encoding="utf-8", newline="") as g:
        g.write("launch,frame,t,scorable,truth_crossing,truth_side,rule_8_on,height_roll_on\n")
        for row in frames_out:
            g.write(",".join(map(str, row)) + "\n")
    write_markdown(res)
    code = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
            ("tools/frame_level_departure_eval.py", "repairbench/adapters/roadedge_trial.py",
             "repairbench/adapters/hijacksim_surface.py", "repairbench/adapters/hijacksim_evaluator.py")}
    (OUT / "code_sha256.json").write_text(json.dumps(code, indent=1), encoding="utf-8")
    print(json.dumps({m: {d: {"confusion": res[m][d]["confusion"], "rates": res[m][d]["rates"],
                              "ci": res[m][d]["launch_resampled_95"]} for d in DETECTORS}
                      for m in ("recorded", "drop_uncertain_returns")}, indent=1))
    print(json.dumps({d: {k: v for k, v in res["latency"][d].items() if k != "events"} for d in DETECTORS}, indent=1))
    print("launch frames:", {k: (v.get("frames_recorded"), v.get("scorable_frames_recorded"),
                                 v.get("positive_frames_recorded")) for k, v in launch_info.items()})


if __name__ == "__main__":
    main()
