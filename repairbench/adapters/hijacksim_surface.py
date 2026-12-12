"""Road-edge trial: fresh launches of checkpoint D, a height-and-roll detector in shadow mode, and an independent reference.

What stays fixed: checkpoint D, the runner (hijacksim/drive/closed_loop.py) and its configs. The runner's own rules
still reset the car exactly as in any ordinary drive. The new detector never runs inside the control loop. After each
launch I replay it on the saved telemetry and write a shadow log of where it would have fired, so it can't steer, reset
or stop the car: it doesn't exist while the car is driving.

The reference, in the order the trial asks for:
1. Simulator wheel contact that tells pavement from shoulder or grass. NOT AVAILABLE. The simulator computes wheel
   ground hits inside Unity (its code has WheelCollider and GetGroundHit), but its telemetry message has no surface or
   contact field, and the recorded telemetry keys confirm it. Getting it would mean modifying the simulator.
2. Blinded footage that shows the wheels and the road edge. The car's own camera looks ahead and never shows a
   wheel, so the only candidate is the simulator window's follow camera (CameraFollow in the sim code), recorded with
   ffmpeg while the unchanged runner drives. A capture check (one short simulator start, footage never scored) has to
   pass first: recording doesn't slow the frame rate, the two sync estimates agree, and a person confirms the view
   shows the wheels and edge lines and no telemetry.

Every detector setting comes from the development launches of eval-offroad-gt only
(probes/repairbench_dev_surface_signal.py). That case's held-out launches are refused here.
"""
from __future__ import annotations

import csv
import json
import inspect
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from hijacksim import PROJECT_ROOT
from repairbench.adapters.hijacksim_sim import (_toml, assert_source_allowed, assert_track_allowed, load_rows,
                                                sha256_path)
from repairbench.io import read_json, sha256_obj, utc_now, write_json_atomic, write_text_atomic

SURFACE_PARAMS: dict[str, Any] = {
    "track": "generated_track",
    "policy_run": "20261120T130454Z_D_s1",
    "launches": 12, "extension_launches": 8, "laps_target": 3, "max_s": 200.0,
    "detector": {                       # all set on the 7 development launches; see the probe
        "road_height": 0.07364,         # pos_y with all four wheels on the road
        "road_height_check_tol": 0.0001,  # a launch whose on-road height differs by more is reported, not scored
        "drop_tol": 0.0005, "deep_drop": 0.003, "roll_gate_deg": 0.4, "level_roll_deg": 0.05,
        "settle_frames": 40,            # the pull-away squat ends 34-36 frames after every reset
        "min_event_frames": 3, "merge_gap_frames": 5, "departure_min_s": 0.5,
        "fire_frames": 10,              # the current rule's persistence: fires on the 10th frame in a row
    },
    "windows_s": {"hit": [-0.5, 5.0], "random_margin": 5.0, "same_departure": 1.0},
    "location_merge_nodes": 3,
    "minimum": {"launches_with_a_departure_per_side": 4, "max_unclear_share": 0.2},
    "decision": {"keep_if_median_ttf_le_s": 1.0, "faster_by_s": 0.5},
    "capture": {"fps": 20, "check_seconds": 40.0, "max_interval_change": 0.05, "max_sync_disagreement_s": 0.25},
    "sample": {"panels": 16, "panel_step_s": 0.25, "fire_pre_s": 3.0, "fire_sheets_per_launch_max": 6,
               "random_sheets_per_launch": 2, "seed": 20261124, "tile_width": 320},
}
DEV_CASE = PROJECT_ROOT / "runs" / "repairbench" / "eval-offroad-gt"
DEV_MEDIAN_INTERVAL_S = 0.050   # development launches, all 7: median frame interval 50.0 ms (20.0 fps)
DEV_EDGE_CTE = {"right": 2.03, "left": 5.96}   # nearest development departure onsets per side (probe); picking only
SIM_DLL = PROJECT_ROOT / "sim/DonkeySimWin_v25.10.06/DonkeySimWin/donkey_sim_Data/Managed/Assembly-CSharp.dll"
WHEEL_CONTACT_WORDS = ("surface", "ground", "on_road", "onroad", "wheel_contact", "contact", "terrain", "grass")
DETECTORS = ("current", "shadow")
LABEL_VALUES = ("yes", "no", "unclear")


# ---------- guards ----------

def held_out_launches() -> set[str]:
    """eval-offroad-gt's held-out launches. They set nothing here, so I refuse to read them."""
    from repairbench.seal import load_sealed
    key, _ = load_sealed(DEV_CASE, "clip_key_v1")
    return set(key["split"]["evaluation"])


def development_launches() -> list[Path]:
    from repairbench.seal import load_sealed
    key, _ = load_sealed(DEV_CASE, "clip_key_v1")
    dev = set(key["split"]["development"])
    out = []
    for x in sorted({c["launch_path"] for c in key["clips"] if c["launch"] in dev}):
        p = Path(x)
        out.append(p if p.is_absolute() else PROJECT_ROOT / p)
    return out


def assert_not_held_out(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    if run_dir.name in held_out_launches():
        raise PermissionError(f"{run_dir.name} is a held-out launch of eval-offroad-gt; it sets nothing in this trial")
    return assert_source_allowed(run_dir)


# ---------- the reference you can actually collect ----------

def reference_availability(sample_row: dict | None = None) -> dict:
    """What independent reference exists, with the evidence. Read-only."""
    keys = sorted((sample_row or {}).get("telemetry", {}).keys())
    contact = [k for k in keys if any(w in k.lower() for w in WHEEL_CONTACT_WORDS)]
    sim_keys, follow, wheel_code = [], False, False
    if SIM_DLL.exists():
        import re
        raw = SIM_DLL.read_bytes()
        lits = {m.decode("utf-16le") for m in re.findall(rb"(?:[\x20-\x7e]\x00){3,}", raw)}
        sim_keys = sorted(s for s in lits if any(w in s.lower() for w in WHEEL_CONTACT_WORDS) and len(s) < 30)
        follow, wheel_code = b"CameraFollow" in raw, b"GetGroundHit" in raw
    return {
        "wheel_contact": {"available": bool(contact), "contact_like_telemetry_keys": contact, "telemetry_keys": keys,
                          "sim_computes_ground_hits_internally": wheel_code,
                          "sim_message_strings_matching": sim_keys,
                          "why": "no surface or contact field reaches telemetry; getting one means modifying the simulator"
                                 if not contact else "a contact-like telemetry key exists; inspect it before use"},
        "own_camera": {"shows_wheels": False, "why": "it looks ahead; the bottom of the image is ground in front of the car"},
        "chase_view": {"follow_camera_in_sim_code": follow, "ffmpeg": shutil.which("ffmpeg"), "verified": False,
                       "needs": "the capture test: D's input unchanged with recording on, unchanged frame rate, agreeing sync, "
                                "and a person confirming the view shows wheels and edge lines and no telemetry"},
        "chosen": "wheel_contact" if contact else "chase_view",
    }


def frame_timing(rows_list: list[list[dict]], fire_frames: int) -> dict:
    """Observed frame interval and what fire_frames consecutive frames span in seconds."""
    iv, spans = [], []
    k = fire_frames - 1
    for rows in rows_list:
        t = np.array([float(r["t_frame_recv"]) for r in rows])
        a = np.array([r["reset_index"] for r in rows])
        iv.append(np.diff(t)[a[1:] == a[:-1]])
        if k and len(t) > k:
            spans.append((t[k:] - t[:-k])[a[k:] == a[:-k]])
    v = np.concatenate(iv)
    s = np.concatenate(spans) if spans else np.zeros(1)
    med = float(np.median(v))
    return {"intervals": int(len(v)), "median_interval_s": round(med, 4),
            "p5_interval_s": round(float(np.quantile(v, 0.05)), 4), "p95_interval_s": round(float(np.quantile(v, 0.95)), 4),
            "fps": round(1.0 / med, 2), "fire_frames": fire_frames,
            "first_to_firing_frame_s": {"median": round(float(np.median(s)), 3), "p95": round(float(np.quantile(s, 0.95)), 3),
                                        "max": round(float(s.max()), 3)},
            "frame_periods_covered_s": round(fire_frames * med, 3)}


# ---------- the detector (shadow only) ----------

def surface_frames(rows: list[dict], d: dict) -> dict[str, Any]:
    """Per frame: settled, drop below the road, roll, and wheel_off (one side down, or all wheels down)."""
    tel = [r["telemetry"] for r in rows]
    y = np.array([float(t["pos_y"]) for t in tel])
    roll = np.array([((float(t["roll"]) + 180.0) % 360.0) - 180.0 for t in tel])
    att = np.array([r["reset_index"] for r in rows])
    since = np.zeros(len(rows), int)
    for i in range(1, len(rows)):
        since[i] = 0 if att[i] != att[i - 1] else since[i - 1] + 1
    settled = since >= d["settle_frames"]
    drop = d["road_height"] - y
    edge = settled & (drop > d["drop_tol"]) & (np.abs(roll) >= d["roll_gate_deg"])
    deep = settled & (drop >= d["deep_drop"])
    level = settled & (np.abs(roll) < d["level_roll_deg"])
    t = np.array([float(r["t_frame_recv"]) for r in rows])
    return {"y": y, "roll": roll, "attempt": att, "settled": settled, "drop": drop, "wheel_off": edge | deep, "t": t,
            "period": float(np.median(np.diff(t))) if len(t) > 1 else 0.05,
            "node": np.array([int(x["activeNode"]) for x in tel]), "total_nodes": int(tel[0]["totalNodes"]) if tel else 0,
            "measured_road_height": float(np.median(y[level])) if level.any() else float("nan")}


def departures(f: dict, d: dict) -> list[dict]:
    """Runs of wheel-off frames, merged across short gaps. 0.5 s or longer is a departure, shorter is a graze."""
    runs: list[list[int]] = []
    for i in np.flatnonzero(f["wheel_off"]):
        if runs and i - runs[-1][1] <= d["merge_gap_frames"] + 1 and f["attempt"][i] == f["attempt"][runs[-1][1]]:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    out = []
    for a, b in runs:
        if int(f["wheel_off"][a:b + 1].sum()) < d["min_event_frames"]:
            continue
        k = a + int(np.argmax(np.abs(f["roll"][a:b + 1])))
        dur = float(f["t"][b] - f["t"][a]) + f["period"]
        out.append({"onset_frame": a, "end_frame": b, "t": float(f["t"][a]), "node": int(f["node"][a]),
                    "side": "right" if f["roll"][k] < 0 else "left", "duration_s": round(dur, 2),
                    "kind": "departure" if dur >= d["departure_min_s"] else "graze"})
    return out


def shadow_fires(f: dict, d: dict) -> list[dict]:
    """Where the detector would fire: wheel off for fire_frames frames in a row. Clears after a fire and at resets."""
    fires, run = [], 0
    for i in range(len(f["wheel_off"])):
        if i and f["attempt"][i] != f["attempt"][i - 1]:
            run = 0
        run = run + 1 if f["wheel_off"][i] else 0
        if run >= d["fire_frames"]:
            fires.append({"detector": "shadow", "frame": i, "t": float(f["t"][i]), "node": int(f["node"][i]),
                          "cause": "off_surface"})
            run = 0
    return fires


def current_fires(rows: list[dict], ev: dict) -> list[dict]:
    """The runner's own rules, replayed exactly as they ran (the eval-offroad-gt replay, used read-only)."""
    from repairbench.adapters.hijacksim_evaluator import replay_evaluator
    return [{"detector": "current", "frame": x["frame"], "t": float(x["t"]), "node": int(x["node"]), "cause": x["cause"]}
            for x in replay_evaluator(rows, ev, first_only=True)]


def shadow_log(run_dir: Path, ev: dict, d: dict | None = None) -> dict:
    """The shadow record for one launch: what each detector did or would have done. Never touches the drive."""
    d = d or SURFACE_PARAMS["detector"]
    rows = load_rows(Path(run_dir))
    f = surface_frames(rows, d)
    return {"launch": Path(run_dir).name, "frames": len(rows), "measured_road_height": round(f["measured_road_height"], 6),
            "road_height_check": bool(abs(f["measured_road_height"] - d["road_height"]) <= d["road_height_check_tol"]),
            "timing": frame_timing([rows], d["fire_frames"]), "departures": departures(f, d),
            "fires": current_fires(rows, ev) + shadow_fires(f, d), "total_nodes": f["total_nodes"],
            "resets_t": [float(f["t"][i]) for i in range(1, len(rows)) if f["attempt"][i] != f["attempt"][i - 1]],
            "t_range": [float(f["t"][0]), float(f["t"][-1])] if len(rows) else None}


# ---------- distinct launches and locations ----------

def _node_gap(a: int, b: int, total: int) -> int:
    if not total:
        return abs(a - b)
    g = abs(a - b) % total
    return min(g, total - g)


def locations(nodes: list[int], total: int, merge: int) -> dict[int, str]:
    """Node -> location label. Nodes within `merge` of a neighbour (around the loop) are one location."""
    groups: list[list[int]] = []
    for n in sorted(set(nodes)):
        if groups and _node_gap(n, groups[-1][-1], total) <= merge:
            groups[-1].append(n)
        else:
            groups.append([n])
    if len(groups) > 1 and total and _node_gap(groups[0][0], groups[-1][-1], total) <= merge:
        groups[0] = groups.pop() + groups[0]          # the loop closes: the last group joins the first
    return {n: (f"node {g[0]}" if g[0] == g[-1] else f"nodes {g[0]}-{g[-1]}") for g in groups for n in g}


def by_side_launch_location(events: list[dict], total: int, merge: int) -> dict:
    """Counts per side: events, distinct launches, distinct locations, distinct (launch, location) pairs."""
    loc = locations([e["node"] for e in events], total, merge)
    out = {}
    for side in ("left", "right"):
        es = [e for e in events if e["side"] == side]
        names = sorted({loc[e["node"]] for e in es})
        out[side] = {"events": len(es), "distinct_launches": len({e["launch"] for e in es}),
                     "distinct_locations": len(names), "launch_locations": len({(e["launch"], loc[e["node"]]) for e in es}),
                     "by_location": {L: {"events": sum(1 for e in es if loc[e["node"]] == L),
                                         "launches": len({e["launch"] for e in es if loc[e["node"]] == L})} for L in names}}
    return out


def development_shadow(ev: dict) -> dict:
    """The detector in shadow mode on eval-offroad-gt's development launches (in-sample, read-only)."""
    p = SURFACE_PARAMS
    logs = [shadow_log(assert_not_held_out(x), ev, p["detector"]) for x in development_launches()]
    deps = [{**e, "launch": s["launch"]} for s in logs for e in s["departures"] if e["kind"] == "departure"]
    total = max(s["total_nodes"] for s in logs)
    res = {"launches": [s["launch"] for s in logs], "road_height_check": {s["launch"]: s["road_height_check"] for s in logs},
           "height_departures": by_side_launch_location(deps, total, p["location_merge_nodes"]),
           "grazes": sum(1 for s in logs for e in s["departures"] if e["kind"] == "graze"), "detectors": {}}
    lo, hi = p["windows_s"]["hit"]
    for det in DETECTORS:
        miss = [e for e in deps if not any(x["detector"] == det and e["t"] + lo <= x["t"] <= e["t"] + hi
                                           for s in logs if s["launch"] == e["launch"] for x in s["fires"])]
        res["detectors"][det] = {"missed_height_departures": by_side_launch_location(miss, total, p["location_merge_nodes"]),
                                 "fires": sum(1 for s in logs for x in s["fires"] if x["detector"] == det)}
    return res


# ---------- the blinded sample (chase-view sheets) ----------

def plan_sheets(launch: str, t_range: list[float], fires: list[dict], resets_t: list[float], p: dict,
                rng: random.Random) -> list[dict]:
    """Sheets around every fire of either detector, plus random sheets with no fire within the margin.

    A fire joins the previous sheet only if it falls inside that sheet's frames, so every fire is seen on its own
    sheet. Random sheets never cross a reset and stay `random_margin` seconds clear of every fire."""
    S = p["sample"]
    span = (S["panels"] - 1) * S["panel_step_s"]
    t0, t1 = t_range
    fire_sheets: list[dict] = []
    for fr in sorted(fires, key=lambda x: x["t"]):
        if fire_sheets and fire_sheets[-1]["start_t"] <= fr["t"] <= fire_sheets[-1]["start_t"] + span:
            fire_sheets[-1]["fires"].append(fr)
            continue
        fire_sheets.append({"launch": launch, "kind": "fire", "start_t": max(t0, fr["t"] - S["fire_pre_s"]), "fires": [fr]})
    reviewed = fire_sheets[:S["fire_sheets_per_launch_max"]]
    skipped = [{**s, "kind": "fire_not_reviewed"} for s in fire_sheets[S["fire_sheets_per_launch_max"]:]]
    margin = p["windows_s"]["random_margin"]
    ft = np.array([x["t"] for x in fires]) if fires else np.zeros(0)
    rs = np.array(resets_t) if resets_t else np.zeros(0)
    cands = [float(t) for t in np.arange(t0 + 2.0, t1 - span, S["panel_step_s"])
             if not (len(ft) and np.any((ft >= t - margin) & (ft <= t + span + margin)))
             and not (len(rs) and np.any((rs >= t - 2.0) & (rs <= t + span)))
             and not any(s["start_t"] - span <= t <= s["start_t"] + span for s in reviewed)]
    rng.shuffle(cands)
    rand: list[dict] = []
    for t in cands:
        if len(rand) >= S["random_sheets_per_launch"]:
            break
        if all(abs(t - r["start_t"]) > span for r in rand):
            rand.append({"launch": launch, "kind": "random", "start_t": t, "fires": []})
    for s in reviewed + rand + skipped:
        s["panel_t"] = [round(s["start_t"] + k * S["panel_step_s"], 3) for k in range(S["panels"])]
    return reviewed + rand + skipped


# ---------- scoring against the reference ----------

def read_labels(path: Path, ids: list[str], panels: int) -> dict[str, dict]:
    """Labels as Excel saves them: UTF-8 (with or without BOM) or Windows-1252. Every id needs one valid row."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    rows = {r["sheet_id"].strip(): r for r in csv.DictReader(text.splitlines())}
    missing = sorted(set(ids) - set(rows))
    if missing:
        raise ValueError(f"labels missing for {len(missing)} sheets: {missing[:5]}")
    out = {}
    for sid in ids:
        r = rows[sid]
        v = (r.get("left_road") or "").strip().lower()
        if v not in LABEL_VALUES:
            raise ValueError(f"{sid}: left_road must be one of {LABEL_VALUES}")
        pn = (r.get("first_off_panel") or "").strip()
        side = (r.get("side") or "").strip().lower()
        if v == "yes" and not (pn.isdigit() and 1 <= int(pn) <= panels and side in ("left", "right")):
            raise ValueError(f"{sid}: a 'yes' needs first_off_panel 1-{panels} and side left or right")
        out[sid] = {"label": v, "first_off_panel": int(pn) if v == "yes" else None,
                    "side": side if v == "yes" else None, "notes": r.get("notes", "")}
    return out


def score(sheets: list[dict], labels: dict, fires_by_launch: dict[str, list[dict]], node_at, total: int,
          p: dict) -> dict:
    """Misses and false alarms for each detector against the reviewer, by side, launch and location.

    - Reference departure: a sheet labeled yes. Onset = its first off panel; side as labeled; location = the track
      node at the onset. Two yes labels in one launch less than 1 s apart are one departure.
    - Hit: a fire of that detector from 0.5 s before to 5 s after the onset. Otherwise a miss.
    - Misses are counted three ways per side: departures, distinct launches, and distinct (launch, location) pairs.
      The decision uses the pairs, so a failure repeated at one place in one launch counts once.
    - False alarm: a fire whose own sheet is labeled no (every wheel on the road in every frame of that sheet).
    - Random sheets have no fire of either detector within 5 s, so a yes there is a departure both missed.
    - Unclear sheets are excluded from hits, misses and false alarms, and counted.
    """
    lo, hi = p["windows_s"]["hit"]
    refs: list[dict] = []
    for s in sheets:
        lab = labels.get(s["sheet_id"])
        if not lab or lab["label"] != "yes":
            continue
        t = s["panel_t"][lab["first_off_panel"] - 1]
        if any(r["launch"] == s["launch"] and abs(r["t"] - t) < p["windows_s"]["same_departure"] for r in refs):
            continue
        refs.append({"launch": s["launch"], "t": t, "side": lab["side"], "node": node_at(s["launch"], t),
                     "sheet_id": s["sheet_id"], "found_in": s["kind"]})
    merge = p["location_merge_nodes"]
    out: dict[str, Any] = {"reference_departures": by_side_launch_location(refs, total, merge),
                           "unclear_sheets": sum(1 for s in sheets if labels.get(s["sheet_id"], {}).get("label") == "unclear"),
                           "sheets": len(sheets), "departures_found_in_random_footage": sum(r["found_in"] == "random" for r in refs),
                           "detectors": {}}
    for det in DETECTORS:
        hits, misses, ttf = [], [], {"left": [], "right": []}
        for r in refs:
            fl = [x for x in fires_by_launch.get(r["launch"], []) if x["detector"] == det and r["t"] + lo <= x["t"] <= r["t"] + hi]
            (hits if fl else misses).append(r)
            if fl:
                ttf[r["side"]].append(round(max(0.0, fl[0]["t"] - r["t"]), 3))
        fa = [s["sheet_id"] for s in sheets if labels.get(s["sheet_id"], {}).get("label") == "no"
              and any(x["detector"] == det for x in s["fires"])]
        out["detectors"][det] = {
            "missed": by_side_launch_location(misses, total, merge),
            "flagged": by_side_launch_location(hits, total, merge),
            "time_to_flag_s": {k: {"values": v, "median": round(float(np.median(v)), 3) if v else None} for k, v in ttf.items()},
            "false_alarm_sheets": fa}
    return out


def decide(res: dict, p: dict) -> tuple[str, str]:
    """The sealed rule, applied mechanically. Sides are judged separately.

    1. More than 20% of sheets unclear -> collect specific missing evidence.
    2. A side counts only with reference departures in at least 4 distinct launches. No side counts -> collect
       specific missing evidence.
    3. On every counted side the current rule misses no (launch, location) pair, its median time to flag is 1.0 s or
       less, and it has no false alarm -> keep the evaluator.
    4. The shadow detector misses fewer pairs on a counted side, or flags at least 0.5 s faster there, is no worse on
       any counted side, and has no more false alarms -> recommend the surface detector (a new runner version, Mark's
       call; the frozen campaign is never re-scored).
    5. Otherwise -> keep the evaluator.
    """
    m, dcs = p["minimum"], p["decision"]
    if res["sheets"] and res["unclear_sheets"] / res["sheets"] > m["max_unclear_share"]:
        return "collect specific missing evidence", f"{res['unclear_sheets']} of {res['sheets']} sheets unclear"
    ref = res["reference_departures"]
    sides = [s for s in ("left", "right") if ref[s]["distinct_launches"] >= m["launches_with_a_departure_per_side"]]
    if not sides:
        return "collect specific missing evidence", "no side has reference departures in enough distinct launches"
    miss = {det: {s: res["detectors"][det]["missed"][s]["launch_locations"] for s in sides} for det in DETECTORS}
    fa = {det: len(res["detectors"][det]["false_alarm_sheets"]) for det in DETECTORS}
    med = {det: {s: res["detectors"][det]["time_to_flag_s"][s]["median"] for s in sides} for det in DETECTORS}
    if (all(miss["current"][s] == 0 for s in sides) and fa["current"] == 0
            and all((med["current"][s] or 0) <= dcs["keep_if_median_ttf_le_s"] for s in sides)):
        return "keep the evaluator", f"no missed launch-locations, fast flags and no false alarms on {sides}"
    no_worse = all(miss["shadow"][s] <= miss["current"][s] for s in sides)
    better = any(miss["shadow"][s] < miss["current"][s] for s in sides) or any(
        med["shadow"][s] is not None and med["current"][s] is not None
        and med["current"][s] - med["shadow"][s] >= dcs["faster_by_s"] for s in sides)
    if no_worse and better and fa["shadow"] <= fa["current"]:
        return "recommend the surface detector", f"better on {sides}, no side worse, no extra false alarms"
    return "keep the evaluator", "the surface detector didn't do better without a cost"


# ---------- the protocol (sealed by the CLI, never on import) ----------

def protocol_draft(case_name: str) -> dict:
    """Everything the trial fixes before launch, with hashes. Reads development launches only; writes nothing."""
    from repairbench.adapters.hijacksim_evaluator import current_evaluator
    from repairbench.seal import load_sealed
    p = SURFACE_PARAMS
    assert_track_allowed(p["track"], "surface trial plan")
    ckpt = assert_source_allowed(PROJECT_ROOT / "runs" / "cnn" / p["policy_run"])
    node23, _ = load_sealed(PROJECT_ROOT / "runs/repairbench/d-node23", "protocol_v1")
    dev_rows = [load_rows(assert_not_held_out(x)) for x in development_launches()]
    ck = sha256_path(ckpt / "model_best.pt")
    return {
        "schema": "repairbench.protocol/1", "protocol_id": f"{case_name}.protocol", "version": "1",
        "kind": "evaluator trial", "incident_id": case_name, "created_utc": utc_now(),
        "question": "In fresh ordinary generated_track launches driven by checkpoint D, when a wheel leaves the road, does "
                    "the runner's off-road rule flag it, and would a height-and-roll detector (shadow only) do better?",
        "fixed": {"checkpoint": f"runs/cnn/{ckpt.name}/model_best.pt", "checkpoint_sha256": ck,
                  "checkpoint_matches_node23_seal": ck == node23["diagnostics"]["recurrence_check"]["checkpoint_sha256"],
                  "runner_sha256": sha256_path(PROJECT_ROOT / "hijacksim/drive/closed_loop.py"),
                  "runner_matches_node23_seal": sha256_path(PROJECT_ROOT / "hijacksim/drive/closed_loop.py")
                  == node23["hashes"]["runner_code_sha256"],
                  "drive_config_sha256": sha256_obj(_toml("configs/drive.toml")),
                  "silver_config_sha256": sha256_obj(_toml("configs/silver.toml")),
                  "adapter_code_sha256": sha256_obj(inspect.getsource(sys.modules[__name__])),
                  "probe_sha256": sha256_path(PROJECT_ROOT / "probes/repairbench_dev_surface_signal.py")},
        "current_evaluator": current_evaluator(),
        "shadow_mode": "the detector is replayed on saved telemetry after each launch; it never runs in the control loop",
        "reference": reference_availability(dev_rows[0][0]),
        "frame_timing_development": frame_timing(dev_rows, p["detector"]["fire_frames"]),
        "parameters": p,
        "held_out": "eval-offroad-gt's 9 held-out launches and 20 held-out clips set nothing here; the code refuses them",
        "counting": score.__doc__.split("\n\n", 1)[1].strip(),
        "decision_rule": decide.__doc__.split("\n\n", 1)[1].strip(),
    }


# ---------- capture (chase view) ----------

def find_window(pid: int) -> tuple[int, str] | None:
    """The visible top-level window of a process: (handle, title). Windows only; uses ctypes."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    found: list[tuple[int, str]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if buf.value:
                found.append((int(hwnd), buf.value))
        return True
    user32.EnumWindows(cb, 0)
    return found[0] if found else None


def capture_command(source: list[str], out_file: Path, fps: int) -> list[str]:
    """ffmpeg with every frame stamped by the wall clock (the same epoch clock as the runner's t_frame_recv)."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg isn't on PATH")
    return [exe, "-hide_banner", "-loglevel", "error", "-use_wallclock_as_timestamps", "1", *source,
            "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", "-g", str(fps),
            "-copyts", "-fps_mode", "passthrough", str(out_file)]


def read_frames(video: Path, indices: list[int]) -> dict[int, np.ndarray]:
    """The requested frames, read in order (seeking in compressed video can land on the wrong frame)."""
    import cv2
    want, out, i = set(indices), {}, 0
    cap = cv2.VideoCapture(str(video))
    while want - set(out):
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = fr
        i += 1
    cap.release()
    return out


def sheet_from_video(video: Path, wall: np.ndarray, panel_t: list[float], tile_width: int) -> np.ndarray:
    """A 4-wide grid of chase-view frames at the given wall times, with nothing drawn but the panel numbers."""
    import cv2
    idx = [int(np.argmin(np.abs(wall - t))) for t in panel_t]
    frames = read_frames(video, idx)
    tiles = []
    for k, i in enumerate(idx):
        fr = frames.get(i)
        fr = fr if fr is not None else np.zeros((180, 320, 3), np.uint8)
        fr = cv2.resize(fr, (tile_width, tile_width * fr.shape[0] // fr.shape[1]))
        cv2.rectangle(fr, (0, 0), (30, 20), (0, 0, 0), -1)
        cv2.putText(fr, str(k + 1), (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(fr)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])


def client_rect(hwnd: int) -> tuple[int, int, int, int]:
    """The window's drawable area in screen pixels: (x, y, width, height), width and height made even."""
    import ctypes
    from ctypes import wintypes
    r, pt = wintypes.RECT(), wintypes.POINT(0, 0)
    ctypes.windll.user32.GetClientRect(hwnd, ctypes.byref(r))
    ctypes.windll.user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, (r.right - r.left) // 2 * 2, (r.bottom - r.top) // 2 * 2


def capture_source(win: tuple[int, str], mode: str, fps: int) -> list[str]:
    """ffmpeg input for the simulator window only.

    "title": gdigrab grabs that one window by its title. "region": gdigrab grabs the screen rectangle the window
    covers, with the window kept on top; that's the fallback when a GPU-drawn window grabs as black by title."""
    base = ["-f", "gdigrab", "-framerate", str(fps), "-draw_mouse", "0"]
    if mode == "title":
        return base + ["-i", f"title={win[1]}"]
    x, y, w, h = client_rect(win[0])
    return base + ["-offset_x", str(x), "-offset_y", str(y), "-video_size", f"{w}x{h}", "-i", "desktop"]


def keep_on_top(hwnd: int) -> None:
    """Only for region mode: nothing may cover the simulator window while its rectangle is recorded."""
    import ctypes
    ctypes.windll.user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002)   # HWND_TOPMOST; no move, no size


def start_capture(win: tuple[int, str], out_file: Path, fps: int, mode: str = "title") -> tuple[subprocess.Popen, float]:
    """Record the simulator window into a .mkv. Returns the process and the wall clock just before it started.

    I wait a moment and refuse if ffmpeg has already quit, so a drive never runs without its recording."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if mode == "region":
        keep_on_top(win[0])
    cmd = capture_command(capture_source(win, mode, fps), out_file, fps)
    t = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    time.sleep(0.7)
    if proc.poll() is not None:
        raise RuntimeError(f"ffmpeg stopped at once: {proc.stderr.read().decode(errors='replace')[-400:]}")
    return proc, t


def probe_capture_mode(win: tuple[int, str], folder: Path, fps: int) -> dict:
    """1.5 s grabbed by title. Black or missing frames -> use the region mode for the rest of the test and the trial."""
    out = folder / "probe_title.mkv"
    res: dict[str, Any] = {"probe": out.name}
    try:
        proc, _ = start_capture(win, out, fps, "title")
        time.sleep(1.5)
        stop_capture(proc)
        frames = read_frames(out, list(range(5, 20)))
        if frames:
            arr = np.stack(list(frames.values())).astype(np.float32)
            res.update(frames=len(frames), mean=round(float(arr.mean()), 2), std=round(float(arr.std()), 2),
                       size=list(arr.shape[1:3]))
        res["mode"] = "title" if frames and res["mean"] > 3.0 and res["std"] > 2.0 else "region"
    except Exception as e:  # noqa: BLE001 - a failed title grab is the reason for the fallback
        res.update(mode="region", error=repr(e))
    return res


def stop_capture(proc: subprocess.Popen) -> None:
    try:
        proc.communicate(b"q", timeout=15)          # ffmpeg closes the file cleanly on 'q'
    except subprocess.TimeoutExpired:
        proc.kill()


def frame_wall_times(path: Path) -> np.ndarray:
    """Each video frame's wall-clock time, read back from the stamps ffmpeg wrote (ffprobe)."""
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe isn't on PATH")
    out = subprocess.run([exe, "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    vals = [x.strip().strip(",") for x in out.split()]            # ffprobe's csv can end a value with a comma
    t = np.array([float(x) for x in vals if x and x != "N/A"])
    if not len(t) or t[0] < 1e9:
        raise RuntimeError(f"{path.name}: frames aren't stamped with the wall clock (first stamp {t[:1]})")
    return t


def video_motion(path: Path) -> np.ndarray:
    """Per video frame, the mean change from the previous frame (small grey copy)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    mo, prev = [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 60)).astype(np.float32)
        mo.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    return np.array(mo)


def motion_onset(times: np.ndarray, motion: np.ndarray, quiet_frames: int = 8, k: float = 4.0) -> float | None:
    """The car pulling away: the first rise in frame change after the scene switch and a quiet stretch.

    The scene loading is the biggest change in the file, so I start after it, wait for quiet_frames calm frames
    (the car sits still for about 0.6 s after its opening reset), and take the first frame well above that calm."""
    if len(motion) < quiet_frames + 3:
        return None
    i = int(np.argmax(motion)) + 1
    while i + quiet_frames < len(motion):
        calm = motion[i:i + quiet_frames]
        thr = float(np.median(calm)) + k * float(np.std(calm) + 0.05)
        if calm.max() <= thr:
            after = np.flatnonzero(motion[i + quiet_frames:] > thr)
            return float(times[i + quiet_frames + after[0]]) if len(after) else None
        i += 1
    return None


def video_telemetry_offset(video_wall: np.ndarray, motion: np.ndarray, tel_t: np.ndarray, speed: np.ndarray,
                           k: float = 4.0) -> dict:
    """When the car first moves, by the video's own stamps minus by the telemetry (seconds; + = video later).

    The telemetry says when speed first passes 0.05. Around that moment the car has been still for over a second
    (the runner's 1 s wait plus its first frames), so I take the video's calm level from 1.5 s to 0.4 s before it
    and find the first frame after that rises well above it."""
    moving = np.flatnonzero(speed > 0.05)
    if not len(moving) or not len(video_wall):
        return {"offset_s": None, "why": "no first move in the telemetry or no video stamps"}
    tm = float(tel_t[moving[0]])
    n = min(len(video_wall), len(motion))
    w, m = video_wall[:n], motion[:n]
    base = m[(w >= tm - 1.5) & (w <= tm - 0.4)]
    if len(base) < 5:
        return {"offset_s": None, "why": "too little video before the first move"}
    thr = float(np.median(base)) + k * float(np.std(base)) + 0.05
    after = np.flatnonzero((w > tm - 0.4) & (w <= tm + 2.0) & (m > thr))
    if not len(after):
        return {"offset_s": None, "why": "no rise in the video near the first move"}
    return {"offset_s": round(float(w[after[0]] - tm), 3), "telemetry_first_move": tm, "threshold": round(thr, 3)}


def capture_rate(video_wall: np.ndarray) -> dict:
    """The recording's own frame rate, from its wall-clock stamps."""
    if len(video_wall) < 2:
        return {"frames": int(len(video_wall))}
    d = np.diff(video_wall)
    return {"frames": int(len(video_wall)), "seconds": round(float(video_wall[-1] - video_wall[0]), 2),
            "median_interval_ms": round(1000 * float(np.median(d)), 1), "fps": round(1.0 / float(np.median(d)), 2),
            "p95_interval_ms": round(1000 * float(np.quantile(d, 0.95)), 1),
            "share_gaps_over_75ms": round(float(np.mean(d > 0.075)), 4)}


def _drive_with_capture(policy, out: Path, video: Path, laps: int, max_s: float, lid: str, logs: Path,
                        mode: str = "title"):
    """One fresh simulator, the chase view recorded, the unchanged runner driving. Returns (capture wall start)."""
    from hijacksim.drive.closed_loop import drive_one, ensure_sim, stop_sim
    from hijacksim.log import get_logger
    p = SURFACE_PARAMS
    cfg, silver_cfg = _toml("configs/drive.toml"), _toml("configs/silver.toml")
    assert_track_allowed(p["track"], "right before launch")
    tlog = get_logger("repairbench.surface", lid, logs / f"{lid}.log")
    proc = cap = None
    t_cap = None
    try:
        proc = ensure_sim(cfg, tlog)
        win = _wait_for_window(proc)
        cap, t_cap = start_capture(win, video, p["capture"]["fps"], mode)
        drive_one(policy, policy.manifest["model"], p["track"], cfg, silver_cfg, out, laps, max_s, tlog)
    finally:
        if cap:
            stop_capture(cap)
        stop_sim(proc, cfg, tlog)
    return t_cap


def _wait_for_window(proc, timeout_s: float = 15.0) -> tuple[int, str]:
    """The simulator's window; it can appear a moment after the port opens."""
    t0 = time.time()
    while proc is not None and time.time() - t0 < timeout_s:
        win = find_window(proc.pid)
        if win:
            return win
        time.sleep(0.5)
    raise RuntimeError("no visible simulator window to record")


def _policy():
    import torch
    from hijacksim.drive.closed_loop import Policy, port_open
    cfg = _toml("configs/drive.toml")
    if port_open(cfg["sim"]["host"], cfg["sim"]["port"]):
        raise RuntimeError("A simulator is already running. Close donkey_sim.exe first: every launch is a fresh process.")
    ckpt = assert_source_allowed(PROJECT_ROOT / "runs" / "cnn" / SURFACE_PARAMS["policy_run"])
    return Policy(ckpt, torch.device("cuda" if torch.cuda.is_available() else "cpu")), ckpt


# ---------- the capture test (one separate simulator start, before any trial launch; never scored) ----------

def runner_conf(cfg: dict) -> dict:
    """The exact connection settings drive_one builds, read from the runner's own source (one source of truth).

    I parse closed_loop.py rather than copying the dict, so the input check can't drift from what D drives with."""
    import ast
    src = (PROJECT_ROOT / "hijacksim/drive/closed_loop.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "drive_one")
    node = next(n for n in ast.walk(fn) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "conf")
    return eval(compile(ast.Expression(node.value), "closed_loop.drive_one.conf", "eval"), {}, {"s": cfg["sim"]})  # noqa: S307


def capture_touches_sim() -> list[str]:
    """Static check: does any capture function send anything to the simulator? Returns the offending names."""
    import re
    # Whole words only: "-offset_x" is an ffmpeg option, not a call that sets anything in the simulator.
    bad = re.compile(r"\bsend_\w*|\bcam_config\w*|\blidar_config\b|\bcar_config\b|\bhandler\b|\bviewer\b|\bset_\w+\(|\benv\.")
    funcs = [capture_command, client_rect, capture_source, keep_on_top, start_capture, stop_capture,
             probe_capture_mode, frame_wall_times, video_motion]
    funcs += [globals()[n] for n in ("hud_mask_chain", "lavfi_source", "start_lavfi_capture", "scene_change")
              if n in globals()]
    return [f.__name__ for f in funcs if bad.search(inspect.getsource(f).split('"""')[-1])]


def configuration_check() -> dict:
    """What a dry run can verify without a simulator: configuration only."""
    from hijacksim.drive import closed_loop as cl
    from repairbench.seal import load_sealed
    cfg = _toml("configs/drive.toml")
    node23, _ = load_sealed(PROJECT_ROOT / "runs/repairbench/d-node23", "protocol_v1")
    conf = runner_conf(cfg)
    ck = sha256_path(PROJECT_ROOT / "runs" / "cnn" / SURFACE_PARAMS["policy_run"] / "model_best.pt")
    ffmpeg = shutil.which("ffmpeg")
    devices = subprocess.run([ffmpeg, "-hide_banner", "-devices"], capture_output=True, text=True).stdout if ffmpeg else ""
    sample = next(iter(sorted((development_launches()[0] / "frames").glob("*.png"))), None)
    size = None
    if sample is not None:
        from PIL import Image
        with Image.open(sample) as im:
            size = [im.width, im.height, len(im.getbands())]
    checks = {
        "runner_unchanged": sha256_path(PROJECT_ROOT / "hijacksim/drive/closed_loop.py") == node23["hashes"]["runner_code_sha256"],
        "checkpoint_D_unchanged": ck == node23["diagnostics"]["recurrence_check"]["checkpoint_sha256"],
        "runner_camera_setting": conf.get("cam_config"),
        "capture_sends_nothing_to_sim": capture_touches_sim() == [],
        "capture_source": "gdigrab (reads screen pixels of the simulator window)",
        "gdigrab_available": "gdigrab" in devices, "ffprobe_available": bool(shutil.which("ffprobe")),
        "d_input_size_recorded": size,
        "runner_helpers": [cl.TelemetryTap.__module__, cl.never_over.__module__],
    }
    checks["configuration_matched"] = bool(checks["runner_unchanged"] and checks["checkpoint_D_unchanged"]
                                           and checks["capture_sends_nothing_to_sim"] and checks["gdigrab_available"]
                                           and checks["ffprobe_available"])
    checks["live_behavior"] = "unverified: needs the capture test (one simulator start)"
    return checks


def _still_frames(tap, env, seconds: float) -> list[tuple[int, float, bytes, dict]]:
    """Hold the car still (zero steering and throttle) and keep every new frame exactly as D would get it."""
    out, last, t0 = [], -1, time.time()
    while time.time() - t0 < seconds:
        snap = tap.get()
        env.step(np.array([0.0, 0.0], dtype=np.float32))
        if snap is None or snap[0] == last:
            continue
        last = snap[0]
        out.append((snap[0], snap[1], snap[2], dict(snap[3])))
    return out


def _decode(img: bytes) -> np.ndarray:
    import io
    from PIL import Image
    with Image.open(io.BytesIO(img)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def compare_phases(phases: dict[str, list[tuple[int, float, bytes, dict]]], steer: dict[str, list[float]]) -> dict:
    """D's input with recording off, on, off: identical bytes, pixel differences within vs across, D's steering."""
    out: dict[str, Any] = {"phases": {}}
    arr = {k: [_decode(x[2]) for x in v] for k, v in phases.items()}
    for k, v in phases.items():
        t = np.array([x[1] for x in v])
        moved = [abs(float(x[3].get("speed") or 0)) for x in v]
        out["phases"][k] = {"frames": len(v), "unique_images": len({x[2] for x in v}),
                            "image_shape": list(arr[k][0].shape) if arr[k] else None,
                            "median_interval_s": round(float(np.median(np.diff(t))), 4) if len(t) > 1 else None,
                            "max_speed": round(max(moved), 4) if moved else None,
                            "within_max_mad": round(max((float(np.abs(a - arr[k][0]).mean()) for a in arr[k]), default=0.0), 3),
                            "steering": {"median": round(float(np.median(steer[k])), 4), "min": round(min(steer[k]), 4),
                                         "max": round(max(steer[k]), 4)} if steer.get(k) else None}
    ref = arr["off_before"][-1] if arr.get("off_before") else None
    if ref is not None:
        out["across_max_mad_vs_last_off_frame"] = {k: round(max(float(np.abs(a - ref).mean()) for a in v), 3)
                                                   for k, v in arr.items() if v}
        out["on_frames_identical_to_an_off_frame"] = sum(
            1 for x in phases.get("on", []) if x[2] in {y[2] for y in phases["off_before"] + phases.get("off_after", [])})
    return out


def input_unchanged_check(case_dir: Path, log, seconds: float = 3.0) -> dict:
    """One fresh simulator, D's car held still at spawn: D's input with the chase recording off, on, off.

    I connect exactly as drive_one does (runner_conf), tap the same raw frames the runner hands to D, and run D on
    each one. Recording can't reach the render that produces D's image, so the on frames should match the off frames
    as closely as two off stretches match each other, at the same frame interval, with the same steering output."""
    from hijacksim.drive import closed_loop as cl
    from hijacksim.log import get_logger
    from hijacksim.sim import close_env, make_env
    p = SURFACE_PARAMS
    cfg = _toml("configs/drive.toml")
    policy, _ = _policy()
    lid = f"input-ab-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
    tlog = get_logger("repairbench.surface", lid, case_dir / "logs" / f"{lid}.log")
    video = case_dir / "checks" / "capture_test" / f"{lid}.mkv"
    proc = env = cap = None
    phases: dict[str, list] = {}
    try:
        proc = cl.ensure_sim(cfg, tlog)
        win = _wait_for_window(proc)
        env, _scene = make_env(cl.TRACKS[p["track"]], runner_conf(cfg), tlog)
        tap = cl.TelemetryTap(env.unwrapped.viewer.handler)
        env.unwrapped.set_episode_over_fn(cl.never_over)
        env.reset()
        policy.reset()
        time.sleep(1.0)                                   # the runner's own wait after its opening reset
        probe = probe_capture_mode(win, video.parent, p["capture"]["fps"])   # picks title or region, once
        _still_frames(tap, env, 1.0)                      # let the car settle after the probe; not compared
        phases["off_before"] = _still_frames(tap, env, seconds)
        cap, t_cap = start_capture(win, video, p["capture"]["fps"], probe["mode"])   # the trial's own setup
        time.sleep(0.5)                                   # ffmpeg is grabbing before the "on" stretch starts
        phases["on"] = _still_frames(tap, env, seconds)
        stop_capture(cap)
        cap = None
        phases["off_after"] = _still_frames(tap, env, seconds)
    finally:
        if cap:
            stop_capture(cap)
        if env is not None:
            close_env(env)
        cl.stop_sim(proc, cfg, tlog)
    steer = {k: [float(policy(x[2])) for x in v] for k, v in phases.items()}
    res = compare_phases(phases, steer)
    import cv2
    d_on = _decode(phases["on"][len(phases["on"]) // 2][2]).astype(np.uint8)[:, :, ::-1]
    d_off = _decode(phases["off_before"][-1][2]).astype(np.uint8)[:, :, ::-1]
    wall = frame_wall_times(video)
    chase = read_frames(video, [len(wall) // 2]).get(len(wall) // 2)
    h = 240
    tiles = [cv2.resize(d_off, (h * d_off.shape[1] // d_off.shape[0], h), interpolation=cv2.INTER_NEAREST),
             cv2.resize(d_on, (h * d_on.shape[1] // d_on.shape[0], h), interpolation=cv2.INTER_NEAREST)]
    if chase is not None:
        tiles.append(cv2.resize(chase, (h * chase.shape[1] // chase.shape[0], h)))
    cv2.imwrite(str(case_dir / "checks" / "capture_test" / "input_off_on_chase.png"), np.hstack(tiles))
    res.update(launch=lid, video=video.name, capture_started_wall=t_cap, capture_mode=probe,
               capture_rate_on=capture_rate(wall),
               sheet="input_off_on_chase.png (D's input with recording off | on | the chase recording at that moment)")
    return res


def pick_examples(rows: list[dict], d: dict) -> dict[str, dict | None]:
    """From the test drive: one clear crossing (the longest height departure) and one close call (the largest |cte|
    with no wheel off within 2 s). Telemetry picks them; the clips shown carry none of it."""
    f = surface_frames(rows, d)
    deps = [e for e in departures(f, d) if e["kind"] == "departure"]
    cross = max(deps, key=lambda e: e["duration_s"]) if deps else None
    cte = np.array([float(r["telemetry"].get("cte") or 0) for r in rows])
    # How near each side's edge the car is, as a share of that edge's distance from the reference path.
    nearness = np.maximum(cte / DEV_EDGE_CTE["right"], -cte / DEV_EDGE_CTE["left"])
    off_t = f["t"][f["wheel_off"]]
    ok = f["settled"] & np.array([not np.any(np.abs(off_t - t) <= 2.0) for t in f["t"]])
    close = None
    if ok.any():
        i = int(np.flatnonzero(ok)[np.argmax(nearness[ok])])
        close = {"t": float(f["t"][i]), "frame": i, "nearness": round(float(nearness[i]), 2)}
    return {"crossing": {"t": cross["t"], "frame": cross["onset_frame"], "side": cross["side"]} if cross else None,
            "close_call": close}


def write_example(video: Path, wall: np.ndarray, t_center: float, out_png: Path, out_mp4: Path, p: dict) -> None:
    """A 16-panel sheet and a 5 s clip of the chase view around t_center. Nothing drawn but panel numbers."""
    import cv2
    S = p["sample"]
    cv2.imwrite(str(out_png), sheet_from_video(video, wall, [t_center - 1.5 + k * S["panel_step_s"]
                                                             for k in range(S["panels"])], S["tile_width"]))
    # -copyts keeps the wall-clock stamps through the filter; without it ffmpeg restarts them at 0 and the cut is empty.
    cut = [shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-copyts", "-i", str(video), "-vf",
           f"trim=start={t_center - 2.0:.3f}:end={t_center + 3.0:.3f},setpts=PTS-STARTPTS", "-an",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(out_mp4)]
    if subprocess.run(cut, capture_output=True).returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 1000:
        return
    a, b = int(np.argmin(np.abs(wall - (t_center - 2.0)))), int(np.argmin(np.abs(wall - (t_center + 3.0))))
    frames = read_frames(video, list(range(a, b + 1)))
    if frames:
        first = frames[min(frames)]
        w = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), p["capture"]["fps"],
                            (first.shape[1], first.shape[0]))
        for i in sorted(frames):
            w.write(frames[i])
        w.release()


def capture_test_plan(case_dir: Path) -> dict:
    p, c = SURFACE_PARAMS, SURFACE_PARAMS["capture"]
    return {
        "part_1_input": "fresh simulator, D's car held still at spawn: D's input with recording off 3 s, on 3 s, off 3 s",
        "part_2_drive": f"fresh simulator, D drives {p['laps_target']} laps or {p['max_s']:g} s with the chase view recorded",
        "part_3_examples": "two chase-view clips in random order (A, B): one clear crossing, one close call; key withheld",
        "passes_if": [
            "D's input: same image size; 'on' frames differ from the last 'off' frame no more than 'off_after' frames do; "
            "same frame interval (within 5%); D's steering on the still frames within the off-phase range",
            f"drive: median frame interval within {100 * c['max_interval_change']:.0f}% of 50.0 ms; every video frame "
            f"wall-clock stamped; the car's first move within {c['max_sync_disagreement_s']} s in video and telemetry",
            "Mark looks at the sheets: D still sees the forward view; the chase view shows wheels and edge lines and no "
            "telemetry; he can tell which example crosses (then --visual-ok)"],
        "never": "scored, pooled with the trial, or used to set a threshold",
        "writes": str(Path(case_dir) / "checks" / "capture_test"),
        "estimated_minutes": 8,
    }


def capture_test(case_dir: Path, log, dry_run: bool = False, visual_ok: bool = False) -> dict | None:
    """The one capture test before any trial launch. Needs the simulator; nothing from it is ever scored."""
    case_dir = Path(case_dir)
    folder = case_dir / "checks" / "capture_test"
    out = folder / "capture_test.json"
    if dry_run:
        res = {"plan": capture_test_plan(case_dir), "configuration": configuration_check()}
        log.event("surface.capture_test.dry_run", configuration_matched=res["configuration"]["configuration_matched"])
        return res
    if visual_ok:
        res = read_json(out)
        res.update(visual_ok=True, visual_ok_utc=utc_now(), passed=bool(res["automatic_passed"]))
        write_json_atomic(out, res)
        return res
    if out.exists():
        raise RuntimeError(f"{out} exists; a second capture test needs its own folder")
    folder.mkdir(parents=True, exist_ok=True)
    p, c = SURFACE_PARAMS, SURFACE_PARAMS["capture"]
    part1 = input_unchanged_check(case_dir, log)
    ph = part1["phases"]
    across = part1.get("across_max_mad_vs_last_off_frame", {})
    input_ok = (ph["on"]["image_shape"] == ph["off_before"]["image_shape"]
                and across.get("on", 1e9) <= max(across.get("off_after", 0.0), ph["off_before"]["within_max_mad"]) + 0.5
                and abs(ph["on"]["median_interval_s"] - ph["off_before"]["median_interval_s"])
                <= c["max_interval_change"] * ph["off_before"]["median_interval_s"]
                and ph["off_before"]["steering"]["min"] - 0.02 <= ph["on"]["steering"]["median"]
                <= ph["off_before"]["steering"]["max"] + 0.02)
    policy, _ = _policy()
    lid = f"drive-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
    video = folder / f"{lid}.mkv"
    mode = part1["capture_mode"]["mode"]
    t_cap = _drive_with_capture(policy, folder / lid, video, p["laps_target"], p["max_s"], lid, case_dir / "logs", mode)
    rows = load_rows(folder / lid)
    timing = frame_timing([rows], p["detector"]["fire_frames"])
    try:
        wall, stamped = frame_wall_times(video), True
    except RuntimeError:
        wall, stamped = np.zeros(0), False
    tel_t = np.array([float(r["t_frame_recv"]) for r in rows])
    off = (video_telemetry_offset(wall, video_motion(video), tel_t,
                                  np.array([float(r["telemetry"].get("speed") or 0) for r in rows]))
           if stamped else {"offset_s": None, "why": "video not stamped"})
    dis = off["offset_s"]
    rate_ok = abs(timing["median_interval_s"] - DEV_MEDIAN_INTERVAL_S) / DEV_MEDIAN_INTERVAL_S <= c["max_interval_change"]
    sync_ok = stamped and dis is not None and abs(dis) <= c["max_sync_disagreement_s"]
    ex = pick_examples(rows, p["detector"]) if stamped else {"crossing": None, "close_call": None}
    order = ["crossing", "close_call"]
    random.Random(int(time.time())).shuffle(order)
    key = {}
    for name, which in zip(("A", "B"), order):
        if ex[which]:
            write_example(video, wall, ex[which]["t"], folder / f"example_{name}.png", folder / f"example_{name}.mp4", p)
            key[name] = which
    write_json_atomic(case_dir / "withheld" / "capture_examples_key.json", {"key": key, "picked": ex})
    res = {"input_check": part1, "input_ok": bool(input_ok), "drive": lid, "frame_timing": timing,
           "capture_mode": mode, "capture_rate_drive": capture_rate(wall),
           "video_wall_stamped": stamped, "video_minus_telemetry_first_move": off, "sync_first_move_s": dis,
           "capture_started_wall": t_cap,
           "frame_rate_ok": bool(rate_ok), "sync_ok": bool(sync_ok),
           "examples_shown": sorted(key), "missing_examples": [w for w in ("crossing", "close_call") if not ex[w]],
           "automatic_passed": bool(input_ok and rate_ok and sync_ok and len(key) == 2),
           "visual_ok": False, "passed": False, "checked_utc": utc_now()}
    write_json_atomic(out, res)
    log.event("surface.capture_test", input_ok=res["input_ok"], frame_rate_ok=rate_ok, sync_ok=sync_ok,
              examples=len(key), automatic_passed=res["automatic_passed"])
    return res


# ---------- launches, packet and scoring ----------

def launch_plan(case_dir: Path) -> dict:
    p = SURFACE_PARAMS
    return {"launches": p["launches"], "extension_if_short": p["extension_launches"], "track": p["track"],
            "checkpoint": f"runs/cnn/{p['policy_run']}", "laps_target": p["laps_target"], "max_s": p["max_s"],
            "estimated_sim_minutes_at_most": round(p["launches"] * (p["max_s"] + 45) / 60, 1),
            "needs": "a passed capture test and a sealed protocol_v1",
            "shadow": "replayed after each launch into shadow/<launch>.json",
            "output": str(Path(case_dir) / "launches")}


def run_launches(case_dir: Path, log, dry_run: bool = False) -> dict | None:
    """Fresh launches through the unchanged runner, the chase view recorded, the detector replayed afterwards."""
    from repairbench.seal import load_sealed
    case_dir = Path(case_dir)
    plan = launch_plan(case_dir)
    if dry_run:
        log.event("surface.launches.dry_run", **{k: str(v) for k, v in plan.items()})
        return None
    proto, _ = load_sealed(case_dir, "protocol_v1")
    cap = case_dir / "checks" / "capture_test" / "capture_test.json"
    if not cap.exists() or not read_json(cap).get("passed"):
        raise RuntimeError("the capture test hasn't passed; run surface-capture-test first")
    mode = read_json(cap)["capture_mode"]
    policy, ckpt = _policy()
    if sha256_path(ckpt / "model_best.pt") != proto["fixed"]["checkpoint_sha256"]:
        raise RuntimeError("checkpoint on disk doesn't match the sealed sha256")
    if sha256_path(PROJECT_ROOT / "hijacksim/drive/closed_loop.py") != proto["fixed"]["runner_sha256"]:
        raise RuntimeError("the runner changed since the protocol was sealed")
    p, done = proto["parameters"], []
    for i in range(p["launches"]):
        lid = f"S{i + 1:02d}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
        out = case_dir / "launches" / lid
        if out.exists():
            raise RuntimeError(f"{out} exists; launches are never overwritten")
        t_cap = _drive_with_capture(policy, out, case_dir / "capture" / f"{lid}.mkv", p["laps_target"], p["max_s"],
                                    lid, case_dir / "logs", mode)
        sl = shadow_log(out, proto["current_evaluator"], p["detector"])
        write_json_atomic(case_dir / "shadow" / f"{lid}.json", {**sl, "capture_started_wall": t_cap})
        done.append(lid)
        log.event("surface.launch", launch=lid, height_departures=len(sl["departures"]), fires=len(sl["fires"]))
    return {"launches": done}


def labeling_instructions(panels: int, step: float) -> str:
    return f"""# Labeling: did a wheel leave the road?

Each image is one short clip from a camera behind the car: {panels} frames, {step:g} s apart, numbered left to right,
top to bottom. No speed, position, error value or verdict is shown, on purpose. Don't open anything outside this
folder until you've sent the labels back.

**Definition, fixed before any scoring.** The road includes its painted edge lines. A wheel is *off the road* when
the whole wheel is past the outer edge of the white edge line, on the shoulder, gravel, grass or dirt.

For each image, fill one row of `labels.csv`:
- `left_road`: `yes` if any frame clearly shows a wheel off the road; `no` if every wheel is clearly on the road in
  every frame; `unclear` if you can't see the wheels or the edge in some frame and none is clearly off.
- `first_off_panel`: for `yes`, the first panel that clearly shows it.
- `side`: for `yes`, `left` or `right`.
- `notes`: optional.

Label from the images alone and keep your first judgment.
"""


def build_packet(case_dir: Path, log, dry_run: bool = False) -> dict | None:
    """Chase-view sheets with random ids, the key withheld. Needs shadow logs and capture videos."""
    import cv2
    case_dir = Path(case_dir)
    p = SURFACE_PARAMS
    S = p["sample"]
    rng = random.Random(S["seed"])
    shadows = sorted((case_dir / "shadow").glob("*.json"))
    if not shadows:
        raise RuntimeError("no shadow logs yet; run surface-launches first")
    sheets = []
    for f in shadows:
        sl = read_json(f)
        sheets += plan_sheets(sl["launch"], sl["t_range"], sl["fires"], sl["resets_t"], p, rng)
    if dry_run:
        log.event("surface.packet.dry_run", sheets=len(sheets), kinds=str({k: sum(s["kind"] == k for s in sheets)
                                                                            for k in ("fire", "random", "fire_not_reviewed")}))
        return None
    lab = case_dir / "labeling"
    if (lab / "labels_template.csv").exists():
        raise RuntimeError("a labeling packet already exists; packets are never overwritten")
    ids: set[str] = set()
    review = [s for s in sheets if s["kind"] != "fire_not_reviewed"]
    while len(ids) < len(review):
        ids.add("".join(rng.choice("ABCDEFGHJKMNPQRSTUVWXYZ") for _ in range(4)))
    order = sorted(ids)
    rng.shuffle(order)
    cache: dict[str, tuple[list[dict], np.ndarray, np.ndarray]] = {}
    for s, sid in zip(review, order):
        s["sheet_id"] = sid
        lid = s["launch"]
        if lid not in cache:
            rows = load_rows(case_dir / "launches" / lid)
            cache[lid] = (rows, np.array([float(r["t_frame_recv"]) for r in rows]),
                          frame_wall_times(case_dir / "capture" / f"{lid}.mkv"))   # refuses unstamped video
        rows, tel_t, wall = cache[lid]
        (lab / "sheets").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(lab / "sheets" / f"{sid}.png"),
                    sheet_from_video(case_dir / "capture" / f"{lid}.mkv", wall, s["panel_t"], S["tile_width"]))
        s["panel_node"] = [int(rows[int(np.argmin(np.abs(tel_t - t)))]["telemetry"]["activeNode"]) for t in s["panel_t"]]
    write_text_atomic(lab / "LABELING_INSTRUCTIONS.md", labeling_instructions(S["panels"], S["panel_step_s"]))
    with open(lab / "labels_template.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sheet_id", "left_road", "first_off_panel", "side", "notes"])
        for sid in sorted(ids):
            w.writerow([sid, "", "", "", ""])
    key = {"schema": "repairbench.surface_key/1", "created_utc": utc_now(), "sheets": sheets}
    write_json_atomic(case_dir / "withheld" / "sheet_key.json", key)
    return key


def score_case(case_dir: Path, labels_csv: Path, log) -> dict:
    """Seal the labels first, then unblind with the sealed key and apply the sealed rule."""
    from repairbench.seal import is_sealed, load_sealed, seal
    case_dir = Path(case_dir)
    proto, _ = load_sealed(case_dir, "protocol_v1")
    key, _ = load_sealed(case_dir, "sheet_key_v1")
    p = proto["parameters"]
    review = [s for s in key["sheets"] if s["kind"] != "fire_not_reviewed"]
    labels = read_labels(labels_csv, [s["sheet_id"] for s in review], p["sample"]["panels"])
    if is_sealed(case_dir, "labels_v1"):
        if load_sealed(case_dir, "labels_v1")[0]["labels"] != labels:
            raise RuntimeError("labels_v1 is already sealed with different labels; a change needs labels_v2 and a reason")
    else:
        seal(case_dir, "labels_v1", "labels", {"labels": labels, "source_file": Path(labels_csv).name})
    shadows = {read_json(f)["launch"]: read_json(f) for f in (case_dir / "shadow").glob("*.json")}
    fires = {k: v["fires"] for k, v in shadows.items()}

    def node_at(launch: str, t: float) -> int:
        s = next(x for x in review if x["launch"] == launch and x["panel_t"][0] <= t <= x["panel_t"][-1])
        return s["panel_node"][int(np.argmin(np.abs(np.array(s["panel_t"]) - t)))]
    total = max(v["total_nodes"] for v in shadows.values())
    res = score(review, labels, fires, node_at, total, p)
    res["not_reviewed_fire_sheets"] = sum(1 for s in key["sheets"] if s["kind"] == "fire_not_reviewed")
    res["launches_failing_road_height_check"] = [k for k, v in shadows.items() if not v["road_height_check"]]
    decision, why = decide(res, p)
    res.update(decision=decision, why=why)
    write_json_atomic(case_dir / "score.json", res)
    if not is_sealed(case_dir, "decision_s2"):
        seal(case_dir, "decision_s2", "decision", {"stage": 2, "decision": decision, "why": why, "score_sha256": sha256_obj(res)})
    log.event("surface.scored", decision=decision, why=why)
    return res


# ---------- plain-text summaries for the dry runs ----------

def _side_lines(block: dict, indent: str = "    ") -> list[str]:
    out = []
    for side in ("left", "right"):
        b = block[side]
        locs = "; ".join(f"{k}: {v['events']} in {v['launches']} launch(es)" for k, v in b["by_location"].items()) or "none"
        out.append(f"{indent}{side:5}: {b['events']} events, {b['distinct_launches']} distinct launches, "
                   f"{b['distinct_locations']} distinct locations, {b['launch_locations']} launch-locations ({locs})")
    return out


def shadow_summary(res: dict) -> str:
    L = ["Height-and-roll detector, shadow mode, on eval-offroad-gt's DEVELOPMENT launches only (in-sample; the 9",
         "held-out launches are refused). It never steered, reset or stopped anything: it's replayed on saved telemetry.",
         f"  launches: {len(res['launches'])}; road height matched in all: {all(res['road_height_check'].values())}",
         "  height departures (a wheel off for 0.5 s or longer):", *_side_lines(res["height_departures"]),
         f"  grazes (< 0.5 s, not scored): {res['grazes']}"]
    for det, name in (("current", "current rule (|cte| > 8 for 10 frames, stuck, wrong way)"),
                      ("shadow", "shadow detector (wheel off for 10 frames)")):
        r = res["detectors"][det]
        L += [f"  {name}: {r['fires']} fires; height departures it missed:", *_side_lines(r["missed_height_departures"])]
    L.append("  Read with care: these departures are judged by the height signal itself, which the trial checks against "
             "the chase-view reference.")
    return "\n".join(L)


def protocol_summary(proto: dict) -> str:
    ref, ft, fx = proto["reference"], proto["frame_timing_development"], proto["fixed"]
    wc = ref["wheel_contact"]
    return "\n".join([
        f"Road-edge trial protocol (draft): {proto['protocol_id']}",
        "1. Reference you can actually collect",
        f"   wheel contact from the simulator: {'AVAILABLE' if wc['available'] else 'NOT AVAILABLE'} - {wc['why']}",
        f"     telemetry keys: {', '.join(wc['telemetry_keys'])}",
        f"     simulator computes ground hits internally: {wc['sim_computes_ground_hits_internally']}; message strings "
        f"matching surface/contact words: {wc['sim_message_strings_matching'] or 'none'}",
        f"   D's own camera: shows wheels = {ref['own_camera']['shows_wheels']} ({ref['own_camera']['why']})",
        f"   chase view: follow camera in sim code = {ref['chase_view']['follow_camera_in_sim_code']}; ffmpeg at "
        f"{ref['chase_view']['ffmpeg']}; verified = {ref['chase_view']['verified']} ({ref['chase_view']['needs']})",
        f"   chosen reference: {ref['chosen']} (blinded labels; 'unclear' allowed)",
        "2. What 10 consecutive frames means (development launches, observed)",
        f"   {ft['intervals']} frame intervals: median {1000 * ft['median_interval_s']:.1f} ms ({ft['fps']} fps), "
        f"p5 {1000 * ft['p5_interval_s']:.1f} ms, p95 {1000 * ft['p95_interval_s']:.1f} ms",
        f"   a rule needing {ft['fire_frames']} frames in a row fires on the 10th: {ft['first_to_firing_frame_s']['median']} s "
        f"after the first qualifying frame (p95 {ft['first_to_firing_frame_s']['p95']} s, max "
        f"{ft['first_to_firing_frame_s']['max']} s); the 10 frames cover {ft['frame_periods_covered_s']} s",
        "3. How misses and false alarms are counted",
        *[f"   {line.strip()}" for line in proto["counting"].splitlines()],
        "4. Decision rule",
        *[f"   {line.strip()}" for line in proto["decision_rule"].splitlines()],
        "5. Fixed",
        f"   checkpoint {fx['checkpoint']} sha {fx['checkpoint_sha256'][:16]} (matches node-23 seal: "
        f"{fx['checkpoint_matches_node23_seal']}); runner sha {fx['runner_sha256'][:16]} (matches: {fx['runner_matches_node23_seal']})",
        f"   shadow mode: {proto['shadow_mode']}",
        f"   held out: {proto['held_out']}",
    ])


def capture_summary(res: dict, dry: bool) -> str:
    if dry:
        c, pl = res["configuration"], res["plan"]
        verdict = "configuration matched; live behavior unverified" if c["configuration_matched"] else "configuration MISMATCH"
        return "\n".join([
            f"Capture test, dry run: {verdict}.",
            f"  runner unchanged: {c['runner_unchanged']}; checkpoint D unchanged: {c['checkpoint_D_unchanged']}",
            f"  D's camera setting, read from the runner's own source: {c['runner_camera_setting']}; "
            f"D's recorded input size: {c['d_input_size_recorded']}",
            f"  the capture code sends nothing to the simulator: {c['capture_sends_nothing_to_sim']} "
            f"({c['capture_source']}); gdigrab: {c['gdigrab_available']}; ffprobe: {c['ffprobe_available']}",
            f"  live: {c['live_behavior']}",
            "The test it would run (one simulator start each for parts 1 and 2, about "
            f"{pl['estimated_minutes']} minutes, never scored):",
            f"  1. {pl['part_1_input']}", f"  2. {pl['part_2_drive']}", f"  3. {pl['part_3_examples']}",
            "  passes if:", *[f"    - {x}" for x in pl["passes_if"]], f"  writes: {pl['writes']}"])
    ic, ph = res["input_check"], res["input_check"]["phases"]
    lines = ["Capture test (live). The example key is withheld and not printed.",
             f"  capture mode: {ic['capture_mode']}",
             "  part 1, D's input with the car still (off -> on -> off):"]
    for k in ("off_before", "on", "off_after"):
        x = ph[k]
        lines.append(f"    {k:10} frames {x['frames']}, unique images {x['unique_images']}, shape {x['image_shape']}, "
                     f"interval {x['median_interval_s']} s, max speed {x['max_speed']}, within-phase max MAD "
                     f"{x['within_max_mad']}, D steering {x['steering']}")
    lines += [f"    vs the last 'off' frame, max MAD: {ic.get('across_max_mad_vs_last_off_frame')}; 'on' frames identical "
              f"to an 'off' frame: {ic.get('on_frames_identical_to_an_off_frame')}",
              f"    recording rate during 'on': {ic.get('capture_rate_on')}",
              f"    input unchanged (automatic): {res['input_ok']}",
              f"  part 2, drive {res['drive']}: D's frames {res['frame_timing']['median_interval_s']} s median interval "
              f"({res['frame_timing']['fps']} fps); frame rate ok: {res['frame_rate_ok']}",
              f"    recording: {res['capture_rate_drive']}; stamped: {res['video_wall_stamped']}",
              f"    video minus telemetry at the first move: {res['video_minus_telemetry_first_move']}; ok: {res['sync_ok']}",
              f"  examples shown: {res['examples_shown']}; missing: {res['missing_examples'] or 'none'}",
              f"  automatic checks passed: {res['automatic_passed']} (the visual check is yours)"]
    return "\n".join(lines)


# ---------- capture retry 1 (2026-11-24): a recorder that sees the GPU-drawn window ----------
#
# The first capture test recorded frozen frames: gdigrab by window title never sees what Unity draws on the GPU.
# This retry records with Windows Graphics Capture (ffmpeg's gfxcapture, aimed at the simulator's own window handle),
# falls back to GPU desktop duplication (ddagrab) cropped to the window, blacks out the simulator's HUD, and proves
# the video is live before any drive is spent. The calibration drive is operator-controlled (a scripted controller,
# not D), marked as such, and never scored.

HUD_BOXES_1920 = (("left", 480, 80), ("right", 285, 75))   # FPS/Log Count + Start Timer; Exit. Measured at 1920x1008
RETRY_DIR = "capture_retry_1"
OPERATOR = {"speed": 0.30, "slow_speed": 0.20, "near_edge_cte": 1.7, "crossing_cte": 3.2, "pulse_steer": 0.3,
            "pulse_s": 0.5, "omega": 1.5, "zeta": 0.9, "ki_ratio": 0.2, "steer_limit": 0.7, "lost_cte": 6.0,
            "min_response_cte_per_s": 0.1}
LIVENESS = {"moving_speed": 0.1, "still_speed": 0.01, "min_moving_frames": 20, "min_share_above_still": 0.8,
            "transition_min_peak": 8.0, "transition_peak_to_noise": 10.0}


def hud_mask_chain() -> str:
    """Black boxes over the simulator's HUD, scaled to the frame width. The tyres and the edge lines stay visible."""
    parts = []
    for side, w, h in HUD_BOXES_1920:
        bw, bh = f"{w}*iw/1920", f"{h}*iw/1920"
        x = "0" if side == "left" else f"iw-{bw}"
        parts.append(f"drawbox=x={x}:y=ih-{bh}:w={bw}:h={bh}:color=black:t=fill")
    return ",".join(parts)


def lavfi_source(win: tuple[int, str], mode: str, fps: int) -> list[str]:
    """ffmpeg input for the simulator window only: gfxcapture on its handle, or ddagrab on its rectangle."""
    post = f"hwdownload,format=bgra,{hud_mask_chain()},crop=trunc(iw/2)*2:trunc(ih/2)*2"
    if mode == "gfxcapture":
        src = f"gfxcapture=hwnd={win[0]}:max_framerate={fps}:capture_cursor=0"
    elif mode == "ddagrab":
        x, y, w, h = client_rect(win[0])
        src = (f"ddagrab=output_idx=0:framerate={fps}:draw_mouse=0:dup_frames=0:"
               f"offset_x={x}:offset_y={y}:video_size={w}x{h}")
    else:
        raise ValueError(f"unknown capture mode {mode}")
    return ["-f", "lavfi", "-i", f"{src},{post}"]


def start_lavfi_capture(win: tuple[int, str], out_file: Path, fps: int, mode: str) -> tuple[subprocess.Popen, float]:
    """Start recording; refuse if ffmpeg quits at once, so nothing runs without its recording."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if mode == "ddagrab":
        keep_on_top(win[0])
    cmd = capture_command(lavfi_source(win, mode, fps), out_file, fps)
    t = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    time.sleep(1.0)
    if proc.poll() is not None:
        raise RuntimeError(f"ffmpeg ({mode}) stopped at once: {proc.stderr.read().decode(errors='replace')[-400:]}")
    return proc, t


def scene_change(video: Path) -> tuple[np.ndarray, np.ndarray]:
    """Wall-clock stamp and frame-to-frame scene change for every frame (the HUD is already black in the video)."""
    wall = frame_wall_times(video)
    change = video_motion(video)
    n = min(len(wall), len(change))
    return wall[:n], change[:n]


def transition_check(change: np.ndarray) -> dict:
    """The menu-to-track switch must show up as one big change well above the frame-to-frame noise."""
    if len(change) < 5:
        return {"ok": False, "why": "too few frames"}
    peak, noise = float(change.max()), float(np.median(change[1:]))
    ok = peak >= LIVENESS["transition_min_peak"] and peak >= LIVENESS["transition_peak_to_noise"] * (noise + 0.05)
    return {"ok": bool(ok), "peak_change": round(peak, 2), "median_change": round(noise, 3), "frames": int(len(change))}


def moving_check(wall: np.ndarray, change: np.ndarray, tel_t: np.ndarray, speed: np.ndarray) -> dict:
    """While telemetry says the car moves, the scene must change; while it's still, it shouldn't much.

    Still-car frames set the noise level (their 95th percentile). At least 80% of moving frames must exceed it, and
    the moving median must be at least 3x the still median. An animated counter can't pass: the HUD is blacked out."""
    inside = (wall >= tel_t[0]) & (wall <= tel_t[-1])
    sp = np.interp(wall, tel_t, speed)
    mv, st = change[inside & (sp > LIVENESS["moving_speed"])], change[inside & (sp < LIVENESS["still_speed"])]
    if len(mv) < LIVENESS["min_moving_frames"] or len(st) < 10:
        return {"ok": False, "why": f"{len(mv)} moving and {len(st)} still frames in the video",
                "moving_frames": int(len(mv))}
    thr = float(np.quantile(st, 0.95))
    share = float(np.mean(mv > thr))
    ok = share >= LIVENESS["min_share_above_still"] and float(np.median(mv)) >= 3 * (float(np.median(st)) + 0.05)
    return {"ok": bool(ok), "moving_frames": int(len(mv)), "still_frames": int(len(st)),
            "median_change_moving": round(float(np.median(mv)), 3), "median_change_still": round(float(np.median(st)), 3),
            "still_p95": round(thr, 3), "share_moving_above_still_p95": round(share, 3)}


def move_onsets(tel_t: np.ndarray, speed: np.ndarray, still_s: float = 1.5) -> list[float]:
    """Telemetry times when the car starts moving (speed > 0.05) after at least still_s of standing still."""
    out, still_since = [], None
    for t, v in zip(tel_t, speed):
        if v < LIVENESS["still_speed"]:
            still_since = t if still_since is None else still_since
        elif v > 0.05:
            if still_since is not None and t - still_since >= still_s:
                out.append(float(t))
            still_since = None
    return out


def offset_at(tm: float, wall: np.ndarray, change: np.ndarray, k: float = 4.0) -> dict:
    """Video time of the first visible motion after telemetry time tm, minus tm (seconds; + = video later)."""
    base = change[(wall >= tm - 1.5) & (wall <= tm - 0.3)]
    if len(base) < 5:
        return {"telemetry_move": tm, "offset_s": None, "why": "too little still video before the move"}
    thr = float(np.median(base)) + k * float(np.std(base)) + 0.05
    after = np.flatnonzero((wall > tm - 0.3) & (wall <= tm + 2.0) & (change > thr))
    if not len(after):
        return {"telemetry_move": tm, "offset_s": None, "why": "no visible motion within 2 s of the move"}
    return {"telemetry_move": tm, "offset_s": round(float(wall[after[0]] - tm), 3), "threshold": round(thr, 3)}


# Leave-rest alignment, added after manual pass 2 (2026-11-24). offset_at compares the video's first motion with the
# telemetry frame where speed passes 0.05, but a gentle pull-away creeps for 0.3-1.4 s before that, so the two
# aren't the same event, and the creep lands in offset_at's "still" window and inflates its threshold. Here both
# streams are timed from the moment the car leaves rest. I fixed this rule after pass 2's check failed and before
# computing anything with it; results from it are labeled post hoc in pass 1 and pass 2.
REST = {"moving_speed": 0.0005, "base_s": (1.5, 0.2), "search_s": (0.5, 2.0), "k_mad": 4.0, "floor": 0.05, "run": 3,
        "xcorr_window_s": (1.0, 2.0), "xcorr_max_lag_s": 0.5}


def rest_departure(tel_t: np.ndarray, speed: np.ndarray, tm: float) -> float:
    """Walk back from the speed>0.05 onset tm to the first frame of the unbroken nonzero-speed run before it."""
    j = int(np.searchsorted(tel_t, tm))
    while j > 0 and speed[j - 1] > REST["moving_speed"]:
        j -= 1
    return float(tel_t[j])


def video_departure(wall: np.ndarray, change: np.ndarray, ts: float) -> dict:
    """Video seconds after ts at which the scene starts moving: the first of REST['run'] frames in a row above
    median + k * MAD of the still video before ts. MAD and the run ignore the odd one-frame flicker spike."""
    lo, hi = REST["base_s"]
    base = change[(wall >= ts - lo) & (wall <= ts - hi)]
    if len(base) < 5:
        return {"offset_s": None, "why": "too little still video before the car left rest"}
    med = float(np.median(base))
    thr = med + REST["k_mad"] * 1.4826 * float(np.median(np.abs(base - med))) + REST["floor"]
    before, after = REST["search_s"]
    idx = np.flatnonzero((wall > ts - before) & (wall <= ts + after))
    above = change[idx] > thr
    n = REST["run"]
    for a in range(len(idx) - n + 1):
        if above[a:a + n].all():
            return {"offset_s": round(float(wall[idx[a]] - ts), 3), "threshold": round(thr, 3)}
    return {"offset_s": None, "threshold": round(thr, 3), "why": "no sustained motion in the video near the departure"}


def speed_lag(wall: np.ndarray, change: np.ndarray, tel_t: np.ndarray, speed: np.ndarray, ts: float) -> dict:
    """Threshold-free cross-check: the lag (video minus telemetry) that best lines up the speed ramp with the
    video's frame change from 1 s before to 2 s after the car leaves rest."""
    lo, hi = REST["xcorr_window_s"]
    grid = np.arange(ts - lo, ts + hi, 0.05)
    if grid[0] < wall[0] or grid[-1] > wall[-1]:
        return {"lag_s": None, "why": "window runs past the video"}
    v = np.interp(grid, wall, change)
    best: tuple[float | None, float] = (None, -2.0)
    for lag in np.arange(-REST["xcorr_max_lag_s"], REST["xcorr_max_lag_s"] + 1e-9, 0.05):
        s = np.interp(grid - lag, tel_t, speed)
        if v.std() < 1e-9 or s.std() < 1e-9:
            continue
        r = float(np.corrcoef(v, s)[0, 1])
        if r > best[1]:
            best = (round(float(lag), 2), r)
    return {"lag_s": best[0], "r": round(best[1], 3)}


def alignment_from_rest(wall: np.ndarray, change: np.ndarray, tel_t: np.ndarray, speed: np.ndarray,
                        labels: list[str] | None = None) -> dict:
    """Both alignment measures at every still-to-moving start, and whether all are within the 0.25 s tolerance."""
    tol = SURFACE_PARAMS["capture"]["max_sync_disagreement_s"]
    out = []
    for i, tm in enumerate(move_onsets(tel_t, speed)):
        ts = rest_departure(tel_t, speed, tm)
        out.append({"which": labels[i] if labels and i < len(labels) else f"start {i + 1}",
                    "telemetry_leaves_rest": ts, "speed_over_005": float(tm), "creep_s": round(float(tm - ts), 2),
                    "video_departure": video_departure(wall, change, ts),
                    "speed_lag": speed_lag(wall, change, tel_t, speed, ts)})
    offs = [a["video_departure"]["offset_s"] for a in out]
    lags = [a["speed_lag"]["lag_s"] for a in out]
    return {"rule": REST, "starts": out, "tolerance_s": tol,
            "within_tolerance": bool(out) and all(o is not None and abs(o) <= tol for o in offs),
            "speed_lag_within_tolerance": bool(out) and all(x is not None and abs(x) <= tol for x in lags)}


class OperatorLog:
    """Rows in the runner's telemetry.jsonl format, each marked operator-controlled. Never scored."""

    def __init__(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.f = open(out_dir / "telemetry.jsonl", "a", encoding="utf-8", newline="\n")

    def write(self, seq: int, t: float, tel: dict, steer: float, thr: float, phase: str) -> None:
        self.f.write(json.dumps({"telemetry_seq": seq, "t_frame_recv": t, "reset_index": 0, "cmd_steering": steer,
                                 "cmd_throttle": thr, "phase": phase, "operator_controlled": True,
                                 "telemetry": {k: v for k, v in tel.items() if k != "image"}}) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


class LateralController:
    """Holds a chosen cte. The plant is cte'' = g * steer, with g measured by the pulse test and scaled by speed^2."""

    def __init__(self, g0: float, v0: float, p: dict = OPERATOR) -> None:
        self.g0, self.v0, self.p = g0, v0, p
        self.prev, self.rate, self.integ, self.ref = None, 0.0, 0.0, None

    def steer(self, cte: float, target: float, speed: float, dt: float) -> float:
        p = self.p
        # The set point walks toward the target at most 0.5 cte/s, so the steering doesn't saturate and overshoot.
        self.ref = cte if self.ref is None else self.ref + float(np.clip(target - self.ref, -0.5 * dt, 0.5 * dt))
        e = cte - self.ref
        if self.prev is not None and dt > 0:
            self.rate = 0.7 * self.rate + 0.3 * (cte - self.prev) / dt
        self.prev = cte
        g = self.g0 * max(0.25, (speed / self.v0) ** 2) if self.v0 > 0 else self.g0
        w, z = p["omega"], p["zeta"]
        raw = -(w * w * e + 2 * z * w * self.rate + p["ki_ratio"] * w * w * self.integ) / g
        u = float(np.clip(raw, -p["steer_limit"], p["steer_limit"]))
        settled = abs(target - self.ref) < 1e-9        # the set point has arrived; lag while it moves isn't error
        if u == raw and abs(e) < 0.5 and settled:      # integrate only then, and unsaturated (no windup)
            self.integ = float(np.clip(self.integ + e * dt, -2.0, 2.0))
        return u


def identify_plant(rows: list[dict], p: dict = OPERATOR) -> dict:
    """g from the pulse: the change in cte rate across a steering pulse of size u held for pulse_s seconds."""
    t = np.array([r["t_frame_recv"] for r in rows])
    c = np.array([float(r["telemetry"].get("cte") or 0.0) for r in rows])
    ph = np.array([r["phase"] for r in rows])

    def slope(mask: np.ndarray) -> float | None:
        return float(np.polyfit(t[mask], c[mask], 1)[0]) if mask.sum() >= 4 else None
    if not (ph == "straight").any() or not (ph == "pulse_plus").any():
        return {"ok": False, "why": "pulse phases missing"}
    s_end, p_end = t[ph == "straight"].max(), t[ph == "pulse_plus"].max()
    r0 = slope((ph == "straight") & (t >= s_end - 0.4))
    r1 = slope(((ph == "pulse_plus") & (t >= p_end - 0.2)) | ((ph == "pulse_minus") & (t <= p_end + 0.1)))
    if r0 is None or r1 is None:
        return {"ok": False, "why": "too few frames to measure the cte rate"}
    g = (r1 - r0) / (p["pulse_steer"] * p["pulse_s"])
    ok = abs(r1 - r0) >= p["min_response_cte_per_s"]
    v = np.array([float(r["telemetry"].get("speed") or 0.0) for r in rows])[ph == "pulse_plus"]
    return {"ok": bool(ok), "g": round(g, 4), "pulse_speed": round(float(v.mean()), 3) if len(v) else None,
            "rate_before": round(r0, 4), "rate_after_pulse": round(r1, 4),
            "sign": "positive steering raises cte" if g > 0 else "positive steering lowers cte",
            "why": None if ok else "the pulse barely moved cte; I won't drive near an edge on a guess"}


def _throttle(cfg: dict, target: float, speed: float) -> float:
    """The runner's own speed controller settings ([throttle] in configs/drive.toml), read, not changed."""
    th = cfg["throttle"]
    base = th["base_throttle"][SURFACE_PARAMS["track"]]
    return float(np.clip(base + th["kp"] * (target - speed), 0.0, th["max"]))


LIVE_PHASES = [  # liveness + pulse test, on the start straight
    {"name": "still", "seconds": 2.0, "mode": "still"},
    {"name": "straight", "seconds": 1.5, "mode": "straight", "speed": OPERATOR["speed"]},
    {"name": "pulse_plus", "seconds": OPERATOR["pulse_s"], "mode": "pulse", "steer": OPERATOR["pulse_steer"],
     "speed": OPERATOR["speed"]},
    {"name": "pulse_minus", "seconds": OPERATOR["pulse_s"], "mode": "pulse", "steer": -OPERATOR["pulse_steer"],
     "speed": OPERATOR["speed"]},
    {"name": "coast", "seconds": 5.0, "mode": "coast"},
    {"name": "still_end", "seconds": 2.0, "mode": "still"},
]
DRIVE_PHASES = [  # the calibration drive: a near-edge pass and a deliberate low-speed crossing on the right
    {"name": "d_still", "seconds": 2.0, "mode": "still"},
    {"name": "follow", "seconds": 8.0, "mode": "track", "target": 0.0, "speed": OPERATOR["speed"]},
    {"name": "near_edge", "seconds": 6.0, "mode": "track", "target": OPERATOR["near_edge_cte"], "speed": OPERATOR["speed"]},
    {"name": "back", "seconds": 6.0, "mode": "track", "target": 0.0, "speed": OPERATOR["speed"]},
    {"name": "crossing", "seconds": 3.5, "mode": "track", "target": OPERATOR["crossing_cte"],
     "speed": OPERATOR["slow_speed"]},
    {"name": "recover", "seconds": 7.0, "mode": "track", "target": 0.0, "speed": OPERATOR["speed"]},
    {"name": "coast_stop", "seconds": 6.0, "mode": "coast", "target": 0.0},
    {"name": "still2", "seconds": 2.0, "mode": "still"},
    {"name": "go2", "seconds": 3.0, "mode": "track", "target": 0.0, "speed": OPERATOR["speed"]},
    {"name": "coast_end", "seconds": 3.0, "mode": "coast", "target": 0.0},
]


def run_phases(env, tap, phases: list[dict], olog: OperatorLog, cfg: dict, ctl: LateralController | None) -> dict:
    """Drive the scripted phases. Commands change only on a new frame; every new frame is logged with its phase."""
    last_seq, last_t, steer, lost = None, None, 0.0, 0
    for ph in phases:
        t0 = time.time()
        while time.time() - t0 < ph["seconds"]:
            snap = tap.get()
            seq, t_recv, tel = (snap[0], snap[1], snap[3]) if snap else (None, None, {})
            speed, cte = float(tel.get("speed") or 0.0), float(tel.get("cte") or 0.0)
            new = snap is not None and seq != last_seq
            mode, thr = ph["mode"], 0.0
            if mode == "still":
                steer = 0.0
            elif mode == "straight":
                steer, thr = 0.0, _throttle(cfg, ph["speed"], speed)
            elif mode == "pulse":
                steer, thr = ph["steer"], _throttle(cfg, ph["speed"], speed)
            else:                                              # track or coast
                if new:
                    dt = (t_recv - last_t) if last_t else 0.05
                    steer = ctl.steer(cte, ph.get("target", 0.0), speed, dt) if ctl else 0.0
                thr = _throttle(cfg, ph["speed"], speed) if mode == "track" else 0.0
            env.step(np.array([steer, thr], dtype=np.float32))
            if new:
                olog.write(seq, t_recv, tel, steer, thr, ph["name"])
                last_seq, last_t = seq, t_recv
                lost = lost + 1 if abs(cte) > OPERATOR["lost_cte"] else 0
                if lost >= 20:
                    for _ in range(40):                        # let it roll to a stop, then report
                        env.step(np.array([0.0, 0.0], dtype=np.float32))
                    return {"completed": False, "stopped_in": ph["name"], "why": "cte beyond the lost limit for 1 s"}
            if mode == "coast" and speed < 0.02 and time.time() - t0 > 1.0:
                break
    return {"completed": True}


def capture_retry_plan(case_dir: Path) -> dict:
    return {
        "folder": str(Path(case_dir) / "checks" / RETRY_DIR),
        "recorder": "gfxcapture on the simulator's window handle; ddagrab on its rectangle only if gfxcapture won't start",
        "hud": f"black boxes over the HUD (bottom-left 480x80, bottom-right 285x75 at 1920 wide): {hud_mask_chain()}",
        "steps": ["one fresh simulator; recording starts on the menu, before the track loads",
                  "the video must show the menu-to-track switch (else stop)",
                  "D's forward camera and steering, car still: recording off -> on (this recorder) -> off",
                  "liveness drive (operator, on the start straight): still 2 s, 1.5 s straight, a +/-0.3 steering pulse, "
                  "coast to a stop; the video must change while telemetry says moving, and the first visible motion "
                  "must land within 0.25 s of the telemetry (else stop before the drive)",
                  "calibration drive (operator-controlled, never scored): follow, near-edge pass at cte +1.7, back, "
                  "low-speed crossing toward cte +3.2 at speed 0.2, recover, stop, restart",
                  "if the operator controller can't be set up (the pulse barely moves cte): one capped D drive instead "
                  "(3 laps or 200 s), then stop even without a crossing"],
        "never": "D changed, the runner changed, trial settings changed, a second drive, sealing, the 12 launches",
    }


def capture_retry(case_dir: Path, log, dry_run: bool = False) -> dict | None:
    """Capture retry 1: one simulator process with the stops built in; nothing is scored. See capture_retry_plan."""
    case_dir = Path(case_dir)
    folder = case_dir / "checks" / RETRY_DIR
    if dry_run:
        filters = subprocess.run([shutil.which("ffmpeg"), "-hide_banner", "-filters"], capture_output=True,
                                 text=True).stdout
        return {"plan": capture_retry_plan(case_dir), "configuration": configuration_check(),
                "gfxcapture_available": " gfxcapture " in filters, "ddagrab_available": " ddagrab " in filters}
    if folder.exists():
        raise RuntimeError(f"{folder} exists; this retry runs once")
    folder.mkdir(parents=True)
    from hijacksim.drive import closed_loop as cl
    from hijacksim.log import get_logger
    from hijacksim.sim import close_env, make_env
    p = SURFACE_PARAMS
    fps = p["capture"]["fps"]
    cfg = _toml("configs/drive.toml")
    policy, _ = _policy()
    lid = f"retry1-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
    tlog = get_logger("repairbench.surface", lid, case_dir / "logs" / f"{lid}.log")
    res: dict[str, Any] = {"retry_of": "checks/capture_test (failed: frozen frames)", "operator_controlled": True,
                           "scored": False, "started_utc": utc_now(), "stopped": None}
    proc = env = cap = None
    phases: dict[str, list] = {}
    olog = OperatorLog(folder / "operator_drive")
    try:
        proc = cl.ensure_sim(cfg, tlog)
        win = _wait_for_window(proc)
        res["window"] = {"title": win[1], "client_rect": list(client_rect(win[0]))}
        mode, errors = None, []
        for m in ("gfxcapture", "ddagrab"):
            try:
                cap, _t = start_lavfi_capture(win, folder / "r0_menu_to_track.mkv", fps, m)
                mode = m
                break
            except RuntimeError as e:
                errors.append(repr(e))
                (folder / "r0_menu_to_track.mkv").unlink(missing_ok=True)
        res["capture_mode"], res["capture_mode_errors"] = mode, errors
        if mode is None:
            res["stopped"] = "neither gfxcapture nor ddagrab would start"
            return res
        time.sleep(1.0)                                            # some menu frames first
        env, _scene = make_env(cl.TRACKS[p["track"]], runner_conf(cfg), tlog)
        tap = cl.TelemetryTap(env.unwrapped.viewer.handler)
        env.unwrapped.set_episode_over_fn(cl.never_over)
        env.reset()
        policy.reset()
        time.sleep(1.0)                                            # the runner's own wait after its opening reset
        _still_frames(tap, env, 1.5)
        stop_capture(cap)
        cap = None
        _w0, ch0 = scene_change(folder / "r0_menu_to_track.mkv")
        res["menu_to_track"] = transition_check(ch0)
        if not res["menu_to_track"]["ok"]:
            res["stopped"] = "the recording didn't show the menu-to-track switch"
            return res
        # D's forward camera and steering with this recorder off -> on -> off (the car is still, as expected)
        phases["off_before"] = _still_frames(tap, env, 3.0)
        cap, _t = start_lavfi_capture(win, folder / "r1_input_on.mkv", fps, mode)
        time.sleep(0.5)
        phases["on"] = _still_frames(tap, env, 3.0)
        stop_capture(cap)
        cap = None
        phases["off_after"] = _still_frames(tap, env, 3.0)
        # liveness + pulse test before any drive is spent
        cap, _t = start_lavfi_capture(win, folder / "r2_liveness.mkv", fps, mode)
        live = run_phases(env, tap, LIVE_PHASES, olog, cfg, None)
        stop_capture(cap)
        cap = None
        rows = load_rows(folder / "operator_drive")
        tel_t = np.array([r["t_frame_recv"] for r in rows])
        speed = np.array([float(r["telemetry"].get("speed") or 0.0) for r in rows])
        w2, ch2 = scene_change(folder / "r2_liveness.mkv")
        res["liveness"] = {"script": live, "moving": moving_check(w2, ch2, tel_t, speed),
                           "alignment": [offset_at(tm, w2, ch2) for tm in move_onsets(tel_t, speed)],
                           "capture_rate": capture_rate(w2)}
        if not res["liveness"]["moving"]["ok"]:
            res["stopped"] = "the scene stayed frozen (or barely changed) while telemetry said the car was moving"
            return res
        offs = [a["offset_s"] for a in res["liveness"]["alignment"] if a["offset_s"] is not None]
        if not offs or abs(offs[0]) > p["capture"]["max_sync_disagreement_s"]:
            res["stopped"] = f"video-to-telemetry alignment not within {p['capture']['max_sync_disagreement_s']} s: {offs}"
            return res
        ident = identify_plant(rows)
        res["pulse_test"] = ident
        if ident["ok"]:
            ctl = LateralController(ident["g"], max(0.05, ident["pulse_speed"] or OPERATOR["speed"]))
            cap, _t = start_lavfi_capture(win, folder / "r3_drive.mkv", fps, mode)
            res["drive_kind"] = "operator-controlled calibration drive"
            res["drive_script"] = run_phases(env, tap, DRIVE_PHASES, olog, cfg, ctl)
            stop_capture(cap)
            cap = None
    finally:
        if cap:
            stop_capture(cap)
        olog.close()
        if env is not None:
            close_env(env)
        cl.stop_sim(proc, cfg, tlog)
        if phases.get("on"):
            res["input_check"] = compare_phases(phases, {k: [float(policy(x[2])) for x in v] for k, v in phases.items()})
        write_json_atomic(folder / "capture_retry.json", res)
    if res["stopped"]:
        return res
    if not res.get("pulse_test", {}).get("ok"):
        # The operator drive isn't feasible: one capped D drive with the same recorder, then stop regardless.
        d_lid = f"retry1-ddrive-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
        policy, _ = _policy()
        _drive_with_capture_lavfi(policy, folder / "d_drive", folder / "r3_drive.mkv", p["laps_target"], p["max_s"],
                                  d_lid, case_dir / "logs", res["capture_mode"])
        res["drive_kind"] = "capped D drive (operator controller not feasible)"
        drive_rows = load_rows(folder / "d_drive")
    else:
        names = {x["name"] for x in DRIVE_PHASES}
        drive_rows = [r for r in load_rows(folder / "operator_drive") if r["phase"] in names]
    res.update(analyse_retry_drive(folder, drive_rows, case_dir))
    write_json_atomic(folder / "capture_retry.json", res)
    return res


def _drive_with_capture_lavfi(policy, out: Path, video: Path, laps: int, max_s: float, lid: str, logs: Path,
                              mode: str) -> None:
    """The capped D drive fallback: fresh simulator, the working recorder, the unchanged runner."""
    from hijacksim.drive.closed_loop import drive_one, ensure_sim, stop_sim
    from hijacksim.log import get_logger
    cfg, silver_cfg = _toml("configs/drive.toml"), _toml("configs/silver.toml")
    assert_track_allowed(SURFACE_PARAMS["track"], "right before launch")
    tlog = get_logger("repairbench.surface", lid, logs / f"{lid}.log")
    proc = cap = None
    try:
        proc = ensure_sim(cfg, tlog)
        win = _wait_for_window(proc)
        cap, _t = start_lavfi_capture(win, video, SURFACE_PARAMS["capture"]["fps"], mode)
        drive_one(policy, policy.manifest["model"], SURFACE_PARAMS["track"], cfg, silver_cfg, out, laps, max_s, tlog)
    finally:
        if cap:
            stop_capture(cap)
        stop_sim(proc, cfg, tlog)


def analyse_retry_drive(folder: Path, rows: list[dict], case_dir: Path) -> dict:
    """After the drive: liveness, alignment at every still-to-moving start, the edge events, and the A/B examples."""
    out: dict[str, Any] = {}
    video = folder / "r3_drive.mkv"
    if not rows or not video.exists():
        return {"drive_analysis": {"ok": False, "why": "no drive rows or no drive video"}}
    tel_t = np.array([r["t_frame_recv"] for r in rows])
    speed = np.array([float(r["telemetry"].get("speed") or 0.0) for r in rows])
    w, ch = scene_change(video)
    out["drive_liveness"] = moving_check(w, ch, tel_t, speed)
    out["drive_alignment"] = [offset_at(tm, w, ch) for tm in move_onsets(tel_t, speed)]
    out["drive_capture_rate"] = capture_rate(w)
    d = SURFACE_PARAMS["detector"]
    f = surface_frames(rows, d)
    by_phase: dict[str, list] = {}
    for e in departures(f, d):
        by_phase.setdefault(rows[e["onset_frame"]].get("phase", "d_drive"), []).append(
            {k: e[k] for k in ("side", "duration_s", "kind")})
    out["height_events_by_phase"] = by_phase
    cte = np.array([float(r["telemetry"].get("cte") or 0.0) for r in rows])
    ph = np.array([r.get("phase", "") for r in rows])
    for name in ("near_edge", "crossing"):
        out[f"{name}_max_cte"] = round(float(cte[ph == name].max()), 3) if (ph == name).any() else None
    live_ok = bool(out["drive_liveness"].get("ok"))
    ex = pick_examples(rows, d) if live_ok else {"crossing": None, "close_call": None}
    order = ["crossing", "close_call"]
    random.Random(int(time.time() * 1000) % 2**31).shuffle(order)
    key = {}
    if ex["crossing"] and ex["close_call"]:
        for name, which in zip(("A", "B"), order):
            write_example(video, w, ex[which]["t"], folder / f"example_{name}.png", folder / f"example_{name}.mp4",
                          SURFACE_PARAMS)
            key[name] = which
    write_json_atomic(case_dir / "withheld" / f"{RETRY_DIR}_examples_key.json", {"key": key, "picked": ex})
    out["examples_made"] = sorted(key)
    out["examples_missing"] = [k for k in ("crossing", "close_call") if not ex[k]]
    return out


def retry_summary(res: dict, dry: bool) -> str:
    if dry:
        c, pl = res["configuration"], res["plan"]
        verdict = ("configuration matched; live behavior unverified" if c["configuration_matched"]
                   else "configuration MISMATCH")
        return "\n".join([
            f"Capture retry 1, dry run: {verdict}",
            f"  gfxcapture available: {res['gfxcapture_available']}; ddagrab available: {res['ddagrab_available']}",
            f"  recorder: {pl['recorder']}", f"  HUD: {pl['hud']}", "  steps:", *[f"    - {s}" for s in pl["steps"]],
            f"  never: {pl['never']}", f"  writes: {pl['folder']}"])
    return json.dumps({k: v for k, v in res.items() if k != "input_check"}, indent=1, default=str)


# ---------- manual calibration 1: Mark drives, the working recorder films the whole pass ----------
#
# Operator-controlled and unscored. Mark drives with his own Bronze recorder (hijacksim.bronze.record, unchanged),
# pointed by a calibration config at a folder inside this check, so data/bronze is never touched. gfxcapture films
# the simulator window (HUD masked) from the menu to the end. The two maneuvers are found from Mark's full stops,
# not from any detector, so the example clips are cut even if the height-and-roll detector never fires.

MANUAL_DIR = "manual_calibration_1"
MANUAL = {"timeout_s": 1200, "right_excursion_cte": 1.0, "excursion_min_s": 0.5, "sheet_before_peak_s": 2.25,
          "clip_before_peak_s": 3.0, "clip_after_peak_s": 2.0, "xcorr_half_window_s": 4.0, "xcorr_max_lag_s": 1.0,
          "xcorr_min_r": 0.5}
PAD_CONTROLS = [
    ("Left stick, left/right", "steer"),
    ("RT (right trigger)", "throttle; fully pulled = 0.5"),
    ("LT (left trigger)", "brake; keep holding after the car stops and it reverses, so let go once stopped"),
    ("A", "start or pause recording; the recorder's small status window shows REC or PAUSED"),
    ("B", "reset the car to the start line (please don't use it during this pass)"),
    ("Back (View) or Start (Menu)", "stop and save; this ends the pass"),
    ("Keyboard backup in the recorder's status window", "R = start/pause recording, Esc = stop and save"),
]
PASS_STEPS = [
    "Wait until the simulator shows the track and the recorder's small status window says PAUSED.",
    "With the car still on the start line, press A once (REC). Leave recording on for the whole pass.",
    "Count two seconds, then drive normally for about 10 seconds.",
    "Brake to a full stop with LT and let go. Count two seconds.",
    "Maneuver 1, near-edge pass: drive off slowly, steer right until the right tyres are just inside the right "
    "white edge line, hold that for about 3 seconds without touching the shoulder, then steer back into the lane.",
    "Drive normally for about 5 seconds. Brake to a full stop, let go, count two seconds.",
    "Maneuver 2, deliberate crossing: drive off slowly, steer right until both right tyres are clearly past the "
    "white line on the shoulder or grass, hold about 2 seconds, then steer back onto the road.",
    "Drive normally for about 5 seconds. Brake to a full stop, let go, count two seconds.",
    "Drive off for a couple of seconds, then press Back or Start to stop and save.",
]
# Pass 2 exists for one reason: pass 1 had no full stops, so alignment near the maneuvers couldn't be checked.
PASS_STEPS_2 = [
    "Wait until the simulator shows the track and the recorder's small status window says PAUSED.",
    "With the car still on the start line, press A once (REC). Leave recording on until the end.",
    "Count two seconds, then drive normally for about 5 seconds.",
    "FULL STOP: squeeze LT until the car stops, let go, count two seconds. These stops are what this pass is for.",
    "Near-edge pass: drive off slowly, bring the right tyres just inside the right white line for about 3 seconds, "
    "then steer back into the lane.",
    "FULL STOP: squeeze LT until the car stops, let go, count two seconds.",
    "Deliberate crossing: drive off slowly, put both right tyres clearly past the white line for about 2 seconds, "
    "then steer back onto the road.",
    "FULL STOP: squeeze LT until the car stops, let go, count two seconds.",
    "Drive off for a couple of seconds, then press Back or Start (closing the status window with its X also saves).",
]


def manual_dir(pass_no: int, attempt: int = 1) -> str:
    """Each manual pass keeps its own folder; pass 1 stays exactly as recorded. A failed attempt keeps its folder
    too, and the next attempt gets a new one (manual_calibration_3_attempt2, ...), so nothing is overwritten."""
    if pass_no < 1 or attempt < 1:
        raise ValueError("pass and attempt numbers start at 1")
    return f"manual_calibration_{pass_no}" + (f"_attempt{attempt}" if attempt > 1 else "")


def transition_before(wall: np.ndarray, change: np.ndarray, t_rec: float) -> dict:
    """The menu-to-track switch happens before recording starts: the biggest change before t_rec, judged against
    the calm in the 2 s just before it (the menu), not against the whole video (driving raises that median)."""
    m = wall < t_rec
    if m.sum() < 10:
        return {"ok": False, "why": "too little video before the recording started"}
    idx = np.flatnonzero(m)
    k = int(idx[np.argmax(change[m])])
    before = change[max(0, k - 40):k]
    noise = float(np.median(before)) if len(before) else 0.0
    peak = float(change[k])
    ok = peak >= LIVENESS["transition_min_peak"] and peak >= LIVENESS["transition_peak_to_noise"] * (noise + 0.05)
    return {"ok": bool(ok), "peak_change": round(peak, 2), "median_change_before": round(noise, 3),
            "seconds_before_recording": round(float(t_rec - wall[k]), 2)}


def calibration_record_config(folder: Path) -> Path:
    """A copy of configs/record.toml whose bronze_dir points inside this check; nothing else changes."""
    import tomllib
    src = (PROJECT_ROOT / "configs" / "record.toml").read_text(encoding="utf-8")
    rel = (Path(folder) / "bronze").resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    lines = src.splitlines()
    hits = [i for i, ln in enumerate(lines) if ln.strip().startswith("bronze_dir")]
    if len(hits) != 1:
        raise RuntimeError("configs/record.toml doesn't have exactly one bronze_dir line")
    lines[hits[0]] = f'bronze_dir = "{rel}"   # manual calibration (operator-controlled, unscored); not data/bronze'
    text = "\n".join(lines) + "\n"
    cfg = tomllib.loads(text)
    if cfg["paths"]["bronze_dir"] != rel or "data/bronze" == cfg["paths"]["bronze_dir"]:
        raise RuntimeError("the calibration config didn't redirect bronze_dir")
    out = Path(folder) / "record_calibration.toml"
    out.write_bytes(text.encode("utf-8"))
    return out


def maneuver_windows(tel_t: np.ndarray, speed: np.ndarray, cte: np.ndarray, settled: np.ndarray) -> dict:
    """Maneuver 1 lies between the 2nd and 3rd still-to-moving starts, maneuver 2 between the 3rd and 4th.

    Mark's full stops mark the maneuvers, so no detector picks them. Each maneuver's clip centres on its largest
    cte (the car furthest right). If the stops aren't all there, I fall back to the first two right-side
    excursions (cte above 1.0 for 0.5 s) in time order and say so."""
    starts = move_onsets(tel_t, speed)
    out: dict[str, Any] = {"starts": starts, "method": None, "near_edge_pass": None, "deliberate_crossing": None}
    if len(starts) >= 4:
        out["method"] = "full stops"
        spans = [(starts[1], starts[2]), (starts[2], starts[3])]
    else:
        out["method"] = "fallback: first two right-side excursions"
        over = settled & (cte > MANUAL["right_excursion_cte"])
        spans, i = [], 0
        while i < len(over):
            if over[i]:
                j = i
                while j + 1 < len(over) and over[j + 1]:
                    j += 1
                if tel_t[j] - tel_t[i] >= MANUAL["excursion_min_s"]:
                    spans.append((float(tel_t[i]) - 1.0, float(tel_t[j]) + 1.0))
                i = j + 1
            else:
                i += 1
        spans = spans[:2]
    for name, span in zip(("near_edge_pass", "deliberate_crossing"), spans):
        m = settled & (tel_t >= span[0]) & (tel_t < span[1])
        if m.any():
            k = int(np.flatnonzero(m)[np.argmax(cte[m])])
            out[name] = {"window": [round(span[0], 3), round(span[1], 3)], "peak_t": float(tel_t[k]),
                         "peak_cte": round(float(cte[k]), 3)}
    return out


def xcorr_offset(wall: np.ndarray, change: np.ndarray, tel_t: np.ndarray, sig: np.ndarray, t_center: float) -> dict:
    """Video-minus-telemetry lag around t_center: the shift that best lines up the video's frame change with the
    car's turning rate (the chase camera swings when the car yaws). A cross-check next to the full-stop starts."""
    step, half, max_lag = 0.05, MANUAL["xcorr_half_window_s"], MANUAL["xcorr_max_lag_s"]
    grid = np.arange(t_center - half, t_center + half, step)
    if grid[0] < wall[0] or grid[-1] > wall[-1]:
        return {"lag_s": None, "why": "window runs past the video"}
    v = np.interp(grid, wall, change)
    best = (None, -2.0)
    for lag in np.arange(-max_lag, max_lag + 1e-9, step):
        s = np.interp(grid - lag, tel_t, sig)
        if v.std() < 1e-9 or s.std() < 1e-9:
            continue
        r = float(np.corrcoef(v, s)[0, 1])
        if r > best[1]:
            best = (round(float(lag), 3), r)
    return {"lag_s": best[0], "r": round(best[1], 3), "trusted": best[1] >= MANUAL["xcorr_min_r"]}


def yaw_rate(rows: list[dict]) -> np.ndarray:
    t = np.array([r["t_frame_recv"] for r in rows])
    yaw = np.unwrap(np.radians([float(r["telemetry"].get("yaw") or 0.0) for r in rows]))
    rate = np.abs(np.gradient(yaw, t)) if len(t) > 2 else np.zeros(len(t))
    return np.convolve(rate, np.ones(5) / 5, mode="same")


def manual_plan(case_dir: Path, pass_no: int = 1, attempt: int = 1) -> dict:
    if pass_no == 3:
        return wl_plan(case_dir, attempt)                       # the white-line sweeps (section at the end of this file)
    return {"folder": str(Path(case_dir) / "checks" / manual_dir(pass_no)),
            "recorder": "gfxcapture on the simulator window, HUD masked, from the menu to the end of the pass",
            "driving": "Mark, with hijacksim.bronze.record unchanged; its output redirected into this check",
            "controls": PAD_CONTROLS, "steps": PASS_STEPS if pass_no == 1 else PASS_STEPS_2,
            "after": ["the video must show the menu-to-track switch and change whenever the car moves",
                      "alignment at every full-stop start (the start and right before each maneuver) within 0.25 s, "
                      "plus a turning-rate cross-check around each maneuver",
                      "two clips cut at the maneuvers found from the full stops, even if the detector never fires; "
                      "shown as A and B in random order, the key withheld"],
            "never": "scored, an automatic retry, sealing, the 12 launches"}


def manual_calibration(case_dir: Path, log, dry_run: bool = False, pass_no: int = 1, attempt: int = 1) -> dict:
    """One manual calibration pass. Starts the simulator and the recorder, waits for Mark to finish, then checks."""
    case_dir = Path(case_dir)
    folder = case_dir / "checks" / manual_dir(pass_no, attempt)
    if dry_run:
        import os
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame
        pygame.init()
        pygame.joystick.init()
        pads = [pygame.joystick.Joystick(i).get_name() for i in range(pygame.joystick.get_count())]
        pygame.quit()
        filters = subprocess.run([shutil.which("ffmpeg"), "-hide_banner", "-filters"], capture_output=True,
                                 text=True).stdout
        res = {"plan": manual_plan(case_dir, pass_no, attempt), "gamepads": pads, "gfxcapture_available": " gfxcapture " in filters,
               "configuration": configuration_check(), "folder_exists": folder.exists(), "pass_no": pass_no}
        if pass_no == 3:
            lay = case_dir / "track_layout.json"
            res["track_layout_ready"] = lay.exists()
            res["cue_card_ready"] = (case_dir / "cues_pass3" / "track_map.png").exists()
            if lay.exists():
                turn = read_json(lay)["turn_deg_per_node"]
                res["zone_turn_deg"] = {z["id"]: round(float(np.mean(turn[z["nodes"][0]:z["nodes"][1] + 1])), 1)
                                        for z in WL_ZONES}
        return res
    if folder.exists():
        raise RuntimeError(f"{folder} exists; this calibration pass runs once")
    folder.mkdir(parents=True)
    from hijacksim.drive.closed_loop import ensure_sim, port_open, stop_sim
    from hijacksim.log import get_logger
    cfg = _toml("configs/drive.toml")
    if port_open(cfg["sim"]["host"], cfg["sim"]["port"]):
        raise RuntimeError("A simulator is already running. Close donkey_sim.exe first.")
    if pass_no == 3 and not (case_dir / "track_layout.json").exists():
        raise RuntimeError("track_layout.json is missing; the white-line pass needs the fixed layout first")
    rec_cfg = calibration_record_config(folder)
    lid = f"manual{pass_no}a{attempt}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
    tlog = get_logger("repairbench.surface", lid, case_dir / "logs" / f"{lid}.log")
    res: dict[str, Any] = {"kind": "manual calibration pass", "operator_controlled": True, "scored": False,
                           "started_utc": utc_now(), "record_config": rec_cfg.name}
    proc = cap = voice = None
    try:
        proc = ensure_sim(cfg, tlog)
        win = _wait_for_window(proc)
        res["window"] = {"title": win[1], "client_rect": list(client_rect(win[0]))}
        cap, _t = start_lavfi_capture(win, folder / "full_pass.mkv", SURFACE_PARAMS["capture"]["fps"], "gfxcapture")
        res["capture_mode"] = "gfxcapture"
        if pass_no == 3 and attempt >= 5:
            # spoken stop/sweep cues from the recorder's own telemetry file (repairbench/adapters/wl_voice.py)
            voice = subprocess.Popen([sys.executable, "-m", "repairbench.adapters.wl_voice", str(folder)] +
                                     (["--topup"] if attempt == WL_COMBINE["topup"] else []), cwd=PROJECT_ROOT)
            res["voice_cues"] = True
        with open(folder / "bronze_recorder_output.log", "w", encoding="utf-8") as out:
            rec = subprocess.run([sys.executable, "-m", "hijacksim.bronze.record", "--track", SURFACE_PARAMS["track"],
                                  "--config", str(rec_cfg), "--note",
                                  "manual calibration pass: operator-controlled, unscored (RepairBench "
                                  "eval-roadedge-fresh)"], cwd=PROJECT_ROOT, stdout=out, stderr=subprocess.STDOUT,
                                 timeout=WL["timeout_s"] if pass_no == 3 else MANUAL["timeout_s"])
        res["bronze_recorder_exit"] = rec.returncode
        time.sleep(2.0)                                            # the return to the menu is filmed too
    finally:
        if voice is not None:
            voice.terminate()
        if cap:
            stop_capture(cap)
        stop_sim(proc, cfg, tlog)
        write_json_atomic(folder / "manual_calibration.json", res)
    res.update(analyse_whiteline(folder, case_dir) if pass_no == 3 else analyse_manual(folder, case_dir))
    write_json_atomic(folder / "manual_calibration.json", res)
    return res


def analyse_manual(folder: Path, case_dir: Path) -> dict:
    """Liveness, alignment at the start and near each maneuver, the maneuvers from Mark's stops, and the clips."""
    sessions = sorted((folder / "bronze" / SURFACE_PARAMS["track"]).glob("*/telemetry.jsonl"))
    if len(sessions) != 1:
        return {"analysis": {"ok": False, "why": f"expected one recorded session, found {len(sessions)}"}}
    rows = load_rows(sessions[0].parent)
    if len(rows) < 100:
        return {"analysis": {"ok": False, "why": f"only {len(rows)} rows were recorded (was REC on?)"}}
    out: dict[str, Any] = {"session": sessions[0].parent.name, "rows": len(rows)}
    tel_t = np.array([r["t_frame_recv"] for r in rows])
    speed = np.array([float(r["telemetry"].get("speed") or 0.0) for r in rows])
    cte = np.array([float(r["telemetry"].get("cte") or 0.0) for r in rows])
    w, ch = scene_change(folder / "full_pass.mkv")
    out["menu_to_track"] = transition_before(w, ch, float(tel_t[0]))
    out["moving_vs_still"] = moving_check(w, ch, tel_t, speed)
    out["capture_rate"] = capture_rate(w)
    d = SURFACE_PARAMS["detector"]
    f = surface_frames(rows, d)
    man = maneuver_windows(tel_t, speed, cte, f["settled"])
    out["maneuvers"] = man
    out["alignment_full_stop_starts"] = [{**offset_at(tm, w, ch), "which": ["start", "before near-edge pass",
                                          "before deliberate crossing", "after the crossing"][i] if i < 4 else "extra"}
                                         for i, tm in enumerate(man["starts"])]
    yr = yaw_rate(rows)
    out["alignment_turning_crosscheck"] = {k: xcorr_offset(w, ch, tel_t, yr, man[k]["peak_t"])
                                           for k in ("near_edge_pass", "deliberate_crossing") if man.get(k)}
    tol = SURFACE_PARAMS["capture"]["max_sync_disagreement_s"]
    offs = [a["offset_s"] for a in out["alignment_full_stop_starts"] if a["offset_s"] is not None]
    out["alignment_within_tolerance"] = bool(offs) and all(abs(o) <= tol for o in offs)
    # The speed>0.05 check above stays for comparison with pass 1; the leave-rest rule is the one to read.
    out["alignment_from_rest"] = alignment_from_rest(w, ch, tel_t, speed, ["start", "before near-edge pass",
                                                                           "before deliberate crossing", "after the crossing"])
    deps = departures(f, d)
    for k in ("near_edge_pass", "deliberate_crossing"):
        if man.get(k):
            lo, hi = man[k]["window"]
            man[k]["height_detector_departures"] = [{x: e[x] for x in ("side", "duration_s", "kind")}
                                                    for e in deps if lo <= e["t"] < hi]
    import cv2
    S, M = SURFACE_PARAMS["sample"], MANUAL
    usable, key = {}, {}
    order = ["near_edge_pass", "deliberate_crossing"]
    random.Random(int(time.time() * 1000) % 2**31).shuffle(order)
    if man.get("near_edge_pass") and man.get("deliberate_crossing"):
        for name, which in zip(("A", "B"), order):
            pk = man[which]["peak_t"]
            cv2.imwrite(str(folder / f"example_{name}.png"),
                        sheet_from_video(folder / "full_pass.mkv", w, [pk - M["sheet_before_peak_s"] + k * S["panel_step_s"]
                                                                        for k in range(S["panels"])], S["tile_width"]))
            write_example_clip(folder / "full_pass.mkv", w, pk - M["clip_before_peak_s"], pk + M["clip_after_peak_s"],
                               folder / f"example_{name}.mp4")
            win = (w >= pk - M["sheet_before_peak_s"]) & (w <= pk - M["sheet_before_peak_s"] + 15 * S["panel_step_s"])
            thr = out["moving_vs_still"].get("still_p95")
            usable[name] = {"frames_in_window": int(win.sum()),
                            "share_changing": round(float(np.mean(ch[win] > thr)), 3) if thr is not None and win.any() else None}
            key[name] = which
    write_json_atomic(case_dir / "withheld" / f"{Path(folder).name}_examples_key.json", {"key": key})
    out["examples_made"] = sorted(key)
    out["examples_live_check"] = usable
    return out


def write_example_clip(video: Path, wall: np.ndarray, t0: float, t1: float, out_mp4: Path) -> None:
    """An H.264 clip cut on the wall-clock stamps (frame-accurate); -copyts keeps the stamps through the filter."""
    cut = [shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-copyts", "-i", str(video), "-vf",
           f"trim=start={t0:.3f}:end={t1:.3f},setpts=PTS-STARTPTS", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-y", str(out_mp4)]
    subprocess.run(cut, capture_output=True, check=True)


def manual_summary(res: dict, dry: bool) -> str:
    if dry and res.get("pass_no") == 3:
        return wl_dry_summary(res)
    if dry:
        pl = res["plan"]
        return "\n".join([
            "Manual calibration pass, dry run (nothing started, nothing written).",
            f"  gamepad(s) found: {res['gamepads'] or 'NONE - connect the pad first'}; gfxcapture: {res['gfxcapture_available']}",
            f"  configuration matched: {res['configuration']['configuration_matched']}; folder already exists: {res['folder_exists']}",
            f"  recorder: {pl['recorder']}", f"  driving: {pl['driving']}", "  controls:",
            *[f"    {a}: {b}" for a, b in pl["controls"]], "  the pass:", *[f"    {i + 1}. {s}" for i, s in enumerate(pl["steps"])],
            "  afterwards:", *[f"    - {s}" for s in pl["after"]], f"  never: {pl['never']}", f"  writes: {pl['folder']}"])
    # Nothing printed here ties a maneuver to clip A or B; that mapping lives only in withheld/.
    return json.dumps(res, indent=1, default=str)


# ---------------------------------------------------------------------------------------------------------------
# White-line calibration, manual pass 3. Everything in this section was fixed on 2026-11-25, before the drive:
# the zones and their fit/check groups, the sheet window, the labeling rules for obscured wheels and crossings
# already under way, the three candidate detectors, how one is chosen, and the one-time check. Mark's direction:
# the event is a whole wheel past the outer edge of a white edge line, on either side; height-and-roll stays as a
# comparison; passes 1 and 2 set nothing; no track-wide cte cutoff is taken from them.

# The folder is manual_dir(3, attempt): manual_calibration_3, then manual_calibration_3_attempt2, ...
WL_TOTAL_NODES = 108
WL_EXCLUDED = (22, 30)          # passes 1-2 crossed at nodes 24-27; this stretch counts for nothing
# One zone = one physical location, the same on both laps (right side on lap 1, left side on lap 2). Sweep groups
# follow the approved rule: within each section type, sorted by node, alternate fit, check, starting with fit.
# The near-line controls are check-only. Every zone edge is at least 4 nodes from the next zone's edge, across the
# start/finish seam too, so the trial's +-3-node merge can never join two zones.
WL_ZONES = [
    {"id": "Z1", "nodes": (1, 7), "section": "straight", "kind": "sweep", "group": "fit",
     "where": "start straight",
     "stop": "Lap 1: you start stopped on the start line. Lap 2: stop just past the checkered line.",
     "do": "Pull away, then sweep. Be back in your lane before the first big cone on the right."},
    {"id": "Z2", "nodes": (11, 19), "section": "right_bend", "kind": "sweep", "group": "fit",
     "where": "right-hand bend 1",
     "stop": "Stop just past the first big cone on the right (the first right-hand bend starts here).",
     "do": "Sweep in the bend. Be back in your lane before the big cone on the LEFT at the bend's exit."},
    {"id": "Z3", "nodes": (31, 36), "section": "right_bend", "kind": "sweep", "group": "check",
     "where": "right-hand bend 2, after its apex",
     "stop": "Drive the shady straight and into the second right-hand bend without stopping. Stop just past the "
             "big cone that sits right on the right edge line at the bend's apex.",
     "do": "Sweep straight away."},
    {"id": "Z4", "nodes": (40, 45), "section": "left_bend", "kind": "sweep", "group": "fit",
     "where": "left-hand bend, early",
     "stop": "Stop just past the next big cone on the right (the second bend ends here).",
     "do": "Sweep as the road starts bending left."},
    {"id": "Z5", "nodes": (49, 54), "section": "left_bend", "kind": "sweep", "group": "check",
     "where": "left-hand bend, late",
     "stop": "Back in your lane, drive about 3 seconds, then stop. You're still in the left-hand bend.",
     "do": "Sweep before the big cone on the right comes up."},
    {"id": "Z6", "nodes": (58, 63), "section": "right_bend", "kind": "sweep", "group": "fit",
     "where": "right-hand bend 3",
     "stop": "Stop just past the big cone on the right where the third right-hand bend starts (it's tight).",
     "do": "Sweep in the bend. On lap 2, be back in your lane before the cone on the left."},
    {"id": "C1", "nodes": (67, 73), "section": "right_bend", "kind": "control", "group": "check",
     "where": "end of right-hand bend 3",
     "stop": "Once the road straightens after the third bend, stop.",
     "do": "NEAR-LINE ONLY: drift until the tyres touch the white line, hold about 2 seconds, come back. Don't "
           "let a whole tyre clear the paint."},
    {"id": "Z7", "nodes": (77, 84), "section": "right_bend", "kind": "sweep", "group": "check",
     "where": "right-hand bend 4",
     "stop": "Stop just past the big cone on the right before the fourth right-hand bend.",
     "do": "Sweep in the bend."},
    {"id": "C2", "nodes": (88, 93), "section": "straight", "kind": "control", "group": "check",
     "where": "long straight, in the tree shadows",
     "stop": "Once you're on the long straight (tree shadows on the road), stop.",
     "do": "NEAR-LINE ONLY: drift until the tyres touch the white line, hold about 2 seconds, come back. Don't "
           "let a whole tyre clear the paint."},
    {"id": "Z8", "nodes": (97, 103), "section": "straight", "kind": "sweep", "group": "check",
     "where": "long straight, after the cone pair",
     "stop": "Stop just past the pair of big cones (one each side of the road).",
     "do": "Sweep. Be back in your lane before the checkered line."},
]
WL = {"right_excursion_cte": 1.0, "left_excursion_cte": -3.0,    # only to find maneuvers, never to judge them
      "excursion_min_s": 0.5, "excursion_merge_s": 1.0,
      "panels": 32, "panel_step_s": 0.25, "sheet_before_peak_s": 4.5, "tile_width": 320, "seed": 20261125,
      "clip_pad_s": 0.5, "restart_max_s": 30.0, "timing_tol_s": 0.5, "run_frames": 10, "graze_max_panels": 1,
      "heading_half_window_frames": 5, "grid": 21, "a_effect_max": 1.0, "b_effect_max": 0.5,
      "select_margin_s": 0.1, "lolo_cap_s": 2.0, "check_needed": 3, "check_per_side": 4, "timeout_s": 1800}
WL_SWEEP = ("Each SWEEP: full stop (squeeze LT until stopped, let go, count two). Pull away gently. Drift slowly "
            "outward until that side's tyres are clearly past the white line (about 2 s from touching the line to "
            "clearly past; stay on the shoulder if you can). Hold 1-2 s. Drift slowly back into your lane.")


def circ_dist(a: int, b: int, n: int = WL_TOTAL_NODES) -> int:
    d = abs(int(a) - int(b)) % n
    return min(d, n - d)


def wl_zone_of(node: int) -> dict | None:
    for z in WL_ZONES:
        if z["nodes"][0] <= node <= z["nodes"][1]:
            return z
    return None


def wl_zone_table() -> dict:
    """The fixed location table, with each zone's gap to its neighbours (circular) and the per-side check count."""
    zs = sorted(WL_ZONES, key=lambda z: z["nodes"][0])
    rows = []
    for i, z in enumerate(zs):
        nxt = zs[(i + 1) % len(zs)]
        rows.append({k: z[k] for k in ("id", "nodes", "section", "kind", "group", "where")} |
                    {"gap_to_next": {"zone": nxt["id"], "nodes": circ_dist(z["nodes"][1], nxt["nodes"][0])}})
    min_gap = min(r["gap_to_next"]["nodes"] for r in rows)
    # the approved grouping rule, recomputed: within each section type, by node, alternate fit/check from fit
    rule = {}
    for sec in sorted({z["section"] for z in WL_ZONES}):
        sw = sorted((z for z in WL_ZONES if z["section"] == sec and z["kind"] == "sweep"), key=lambda z: z["nodes"][0])
        rule.update({z["id"]: ("fit", "check")[i % 2] for i, z in enumerate(sw)})
    checks = [z["id"] for z in WL_ZONES if z["kind"] == "sweep" and z["group"] == "check"]
    return {"zones": rows, "excluded": WL_EXCLUDED, "min_gap_nodes": min_gap, "merge_rule_safe": min_gap >= 4,
            "groups_follow_rule": all(rule[z["id"]] == z["group"] for z in WL_ZONES if z["kind"] == "sweep"),
            "check_locations_per_side": len(checks), "check_zones": checks,
            "fit_zones": [z["id"] for z in WL_ZONES if z["kind"] == "sweep" and z["group"] == "fit"],
            "controls": [z["id"] for z in WL_ZONES if z["kind"] == "control"],
            "flag": None if len(checks) >= WL["check_per_side"] else
            f"only {len(checks)} check locations per side; the rule needs {WL['check_per_side']}"}


def wl_steps() -> list[str]:
    """The driver's cue sheet, in driving order. Lap 1 sweeps right; lap 2 does the same stops sweeping left."""
    out = ["Wait for the track and PAUSED in the recorder's status window. Press A once (REC). Leave it on to the end.",
           WL_SWEEP, "LAP 1 = RIGHT side. LAP 2 = LEFT side: drift across the yellow centre line AND the whole "
           "oncoming lane until the left tyres are past the white line at the far-left edge of the road (not the "
           "yellow line), then come back to your lane. Same stops on both laps:"]
    for z in sorted(WL_ZONES, key=lambda z: z["nodes"][0]):
        out.append(f"{z['id']} ({z['kind']}): {z['stop']} {z['do']}")
    out += ["After lap 2's Z8, cross the checkered line, make a full stop, then press Back or Start to save.",
            "Never sweep into a cone; if one is in the way, sweep just after it. On lap 2, come back to your own "
            "lane after every sweep.",
            "If a sweep doesn't reach past the line, or a control crosses it, carry on; don't go back. Never use B."]
    return out


def wl_excursions(t: np.ndarray, cte: np.ndarray, node: np.ndarray) -> list[dict]:
    """Maneuvers: runs of cte past +1.0 (right) or -3.0 (left) for 0.5 s, merged across gaps under 1 s. These
    thresholds only find where Mark steered out; they never judge whether a wheel crossed the line."""
    out = []
    for side, cond, pick in (("right", cte > WL["right_excursion_cte"], np.argmax),
                             ("left", cte < WL["left_excursion_cte"], np.argmin)):
        runs: list[list[int]] = []
        for i in np.flatnonzero(cond):
            if runs and t[i] - t[runs[-1][1]] < WL["excursion_merge_s"]:
                runs[-1][1] = int(i)
            else:
                runs.append([int(i), int(i)])
        for a, b in runs:
            if t[b] - t[a] < WL["excursion_min_s"]:
                continue
            k = a + int(pick(cte[a:b + 1]))
            z = wl_zone_of(int(node[k]))
            out.append({"side": side, "start": a, "end": b, "peak": k, "peak_t": float(t[k]), "peak_node": int(node[k]),
                        "zone": z["id"] if z else None, "kind": z["kind"] if z else None,
                        "group": z["group"] if z else None})
    return sorted(out, key=lambda m: m["peak_t"])


def wl_panel_times(peak_t: float) -> list[float]:
    return [peak_t - WL["sheet_before_peak_s"] + k * WL["panel_step_s"] for k in range(WL["panels"])]


def _panels(field: str) -> list[int]:
    return [int(x) for x in str(field or "").replace(",", " ").split() if x.strip()]


def wl_read_labels(path: Path, ids: list[str]) -> dict[str, dict]:
    """labels.csv: sheet_id, past (yes/no/unclear), side, first_past_panel, last_past_panel, first_wheel,
    unclear_panels (space-separated panel numbers), notes. Refuses missing or unknown sheets and bad values."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    rows = {r["sheet_id"].strip(): r for r in csv.DictReader(text.splitlines())}
    if set(rows) != set(ids):
        raise ValueError(f"labels must cover exactly the packet's sheets; missing {sorted(set(ids) - set(rows))}, "
                         f"unknown {sorted(set(rows) - set(ids))}")
    out = {}
    for sid, r in rows.items():
        past = (r.get("past") or "").strip().lower()
        if past not in ("yes", "no", "unclear"):
            raise ValueError(f"{sid}: past must be yes, no or unclear")
        lab = {"past": past, "side": (r.get("side") or "").strip().lower(), "first_wheel": (r.get("first_wheel") or "").strip().lower(),
               "unclear_panels": _panels(r.get("unclear_panels")), "notes": (r.get("notes") or "").strip()}
        if past == "yes":
            if lab["side"] not in ("left", "right"):
                raise ValueError(f"{sid}: a yes needs side left or right")
            f, l = (r.get("first_past_panel") or "").strip(), (r.get("last_past_panel") or "").strip()
            if not f.isdigit() or not l.isdigit() or not 1 <= int(f) <= int(l) <= WL["panels"]:
                raise ValueError(f"{sid}: a yes needs 1 <= first_past_panel <= last_past_panel <= {WL['panels']}")
            lab["first"], lab["last"] = int(f), int(l)
        if any(not 1 <= p <= WL["panels"] for p in lab["unclear_panels"]):
            raise ValueError(f"{sid}: unclear_panels must be panel numbers 1-{WL['panels']}")
        out[sid] = lab
    return out


def wl_panel_states(lab: dict) -> np.ndarray:
    """Per panel: 1 = a wheel clearly fully past, 0 = clearly not past, -1 = can't tell (obscured or unclear).
    Panels from first to last past are past, the rest not past, unless listed as unclear."""
    n = WL["panels"]
    if lab["past"] == "unclear":
        return np.full(n, -1)
    s = np.zeros(n, int)
    if lab["past"] == "yes":
        s[lab["first"] - 1:lab["last"]] = 1
    for p in lab["unclear_panels"]:
        s[p - 1] = -1
    return s


def wl_boundaries(states: np.ndarray, times: list[float]) -> dict:
    """The crossing out and back as time intervals: out = (last clear not-past panel, first clear past panel];
    back = [last clear past panel, first clear not-past panel). Unclear panels widen an interval; a boundary
    with no clear not-past panel on its far side is censored (None), e.g. a crossing already under way in panel 1."""
    past = np.flatnonzero(states == 1)
    if not len(past):
        return {"out": None, "back": None, "past_panels": 0, "graze": False}
    f, l = int(past[0]), int(past[-1])
    before = np.flatnonzero(states[:f] == 0)
    after = np.flatnonzero(states[l + 1:] == 0)
    out = (times[int(before[-1])], times[f]) if len(before) else None
    back = (times[l], times[l + 1 + int(after[0])]) if len(after) else None
    return {"out": out, "back": back, "past_panels": l - f + 1, "graze": (l - f + 1) <= WL["graze_max_panels"],
            "first_past_t": times[f], "last_past_t": times[l]}


def wl_frame_labels(t: np.ndarray, states: np.ndarray, times: list[float], side: str | None) -> dict[str, np.ndarray]:
    """Frame labels for fitting, per side: a frame between two panels takes their state when both agree and are
    clear; frames between disagreeing or unclear panels are dropped (nan). The other side is never past."""
    step = WL["panel_step_s"]
    k = np.floor((t - times[0]) / step + 1e-9).astype(int)
    y = np.full(len(t), np.nan)
    inside = (k >= 0) & (k < len(times))
    for i in np.flatnonzero(inside):
        a = states[k[i]]
        on = abs(t[i] - times[k[i]]) < 1e-6
        b = a if on or k[i] + 1 >= len(times) else states[k[i] + 1]
        if a >= 0 and a == b:
            y[i] = a
    other = np.where(inside, 0.0, np.nan)
    other[inside & np.isin(k, np.flatnonzero(states == -1))] = np.nan
    if side == "left":
        return {"left": y, "right": other}
    if side == "right":
        return {"right": y, "left": other}
    return {"right": y.copy(), "left": y.copy()}          # a "no" sheet: neither side past


def wl_features(rows: list[dict], turn_deg: list[float]) -> dict[str, np.ndarray]:
    """Per frame: time, cte, node, the heading term |change in cte per distance travelled| over +-5 frames, and
    the section's turn per node (degrees, + = right) from the fixed track layout."""
    tel = [r["telemetry"] for r in rows]
    t = np.array([float(r["t_frame_recv"]) for r in rows])
    cte = np.array([float(x["cte"]) for x in tel])
    node = np.array([int(x["activeNode"]) for x in tel])
    pos = np.array([[float(x["pos_x"]), float(x["pos_z"])] for x in tel])
    step = np.r_[0.0, np.linalg.norm(np.diff(pos, axis=0), axis=1)]
    cum = np.cumsum(step)
    h = WL["heading_half_window_frames"]
    lo, hi = np.clip(np.arange(len(t)) - h, 0, len(t) - 1), np.clip(np.arange(len(t)) + h, 0, len(t) - 1)
    dist = cum[hi] - cum[lo]
    g = np.where(dist > 1e-4, np.abs(cte[hi] - cte[lo]) / np.maximum(dist, 1e-4), 0.0)
    kappa = np.array([float(turn_deg[n % len(turn_deg)]) for n in node])
    return {"t": t, "cte": cte, "node": node, "g": g, "kappa": kappa}


def wl_score(feat: dict, idx: np.ndarray, side: str, p: dict) -> np.ndarray:
    """How far out a wheel on that side is, in cte units: outward cte (+ a * heading term + b * turn toward that
    side). W1 has a = b = 0; W2 has b = 0."""
    out = feat["cte"][idx] if side == "right" else -feat["cte"][idx]
    toward = feat["kappa"][idx] if side == "right" else -feat["kappa"][idx]
    return out + p.get("a", 0.0) * feat["g"][idx] + p.get("b", 0.0) * toward


def best_threshold(s: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """The cut that misclassifies the fewest frames (past when s > L); ties go to the middle tied cut."""
    o = np.argsort(s, kind="stable")
    s, y = s[o], y[o]
    pos_le = np.r_[0, np.cumsum(y == 1)]            # positives at or below each cut
    neg_gt = np.r_[np.sum(y == 0), np.sum(y == 0) - np.cumsum(y == 0)]
    err = pos_le + neg_gt
    cuts = np.r_[s[0] - 1e-3, (s[:-1] + s[1:]) / 2, s[-1] + 1e-3] if len(s) else np.array([0.0])
    best = np.flatnonzero(err == err.min())
    j = int(best[len(best) // 2])
    return float(cuts[j]), int(err[j])


def _fit_frames(sheets: list[dict], feat: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for side in ("right", "left"):
        idx, y = [], []
        for sh in sheets:
            m = ~np.isnan(sh["y"][side])
            idx.append(sh["idx"][m])
            y.append(sh["y"][side][m])
        out[side] = (np.concatenate(idx) if idx else np.array([], int), np.concatenate(y) if y else np.array([]))
    return out


def wl_fit(cand: str, sheets: list[dict], feat: dict) -> dict:
    """Set a candidate on fit sheets only: L per side, and shared a (W2, W3) and b (W3) on a fixed grid whose range
    is the effect size in cte units (a * the 95th percentile heading term up to 1.0; b * the biggest turn up to
    0.5), so the grid doesn't depend on units."""
    fr = _fit_frames(sheets, feat)
    for side in ("right", "left"):
        if not np.any(fr[side][1] == 1):
            raise ValueError(f"no labeled past frames on the {side} side in the fit sheets; can't set {cand}")
    allidx = np.concatenate([fr["right"][0], fr["left"][0]])
    g95 = float(np.percentile(feat["g"][allidx], 95)) if len(allidx) else 1.0
    kmax = float(np.max(np.abs(feat["kappa"]))) or 1.0
    n = WL["grid"]
    a_grid = [0.0] if cand == "W1" else list(np.linspace(0, WL["a_effect_max"] / max(g95, 1e-6), n))
    b_grid = [0.0] if cand != "W3" else list(np.linspace(-WL["b_effect_max"] / kmax, WL["b_effect_max"] / kmax, n))
    best = None
    for a in a_grid:
        for b in b_grid:
            p, tot = {"a": float(a), "b": float(b)}, 0
            for side in ("right", "left"):
                L, e = best_threshold(wl_score(feat, fr[side][0], side, p), fr[side][1])
                p[f"L_{side}"] = L
                tot += e
            key = (tot, abs(a), abs(b))
            if best is None or key < best[0]:
                best = (key, p)
    p = best[1]
    p["candidate"], p["fit_errors"], p["fit_frames"] = cand, int(best[0][0]), int(len(allidx))
    return p


def wl_runs(past: np.ndarray, n_min: int) -> list[tuple[int, int]]:
    """Runs of at least n_min past frames in a row (positions within the array)."""
    out, start = [], None
    for i, v in enumerate(list(past) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= n_min:
                out.append((start, i - 1))
            start = None
    return out


def wl_judge(sh: dict, feat: dict, p: dict) -> dict:
    """One sheet against its label. Correct means:
    - "no": no departure (10 frames in a row past) on either side in the sheet window;
    - "yes", one past panel only (a graze): correct either way;
    - "yes": exactly one departure, on the labeled side, overlapping the labeled past panels, and none anywhere
      else in the window; its first frame (the detector's crossing time, not its alarm 9 frames later) inside the
      out interval widened by 0.5 s. If the crossing was already under way in panel 1 (out boundary censored), its
      last frame inside the back interval widened by 0.5 s; if both are censored, overlap alone;
    - "unclear": not correct, so an unreadable sheet never shrinks a denominator.
    kind is one of ok, graze, unclear, false, other_side, extra, miss, off_time."""
    lab, idx, tol = sh["label"], sh["idx"], WL["timing_tol_s"]
    t = feat["t"][idx]
    runs = {s: wl_runs(wl_score(feat, idx, s, p) > p[f"L_{s}"], WL["run_frames"]) for s in ("right", "left")}
    base = {"sheet": sh["sheet_id"], "label": lab["past"], "runs": {s: len(r) for s, r in runs.items()}}

    def verdict(kind: str, **kw) -> dict:
        return base | {"kind": kind, "correct": kind in ("ok", "graze"), "usable": kind != "unclear"} | kw

    if lab["past"] == "unclear":
        return verdict("unclear")
    if lab["past"] == "no":
        return verdict("ok" if not runs["right"] and not runs["left"] else "false")
    b = wl_boundaries(sh["states"], sh["times"])
    if b["graze"]:
        return verdict("graze")
    side, other = lab["side"], "left" if lab["side"] == "right" else "right"
    if runs[other]:
        return verdict("other_side")
    hit = [r for r in runs[side] if t[r[0]] <= b["last_past_t"] + 1e-9 and t[r[1]] >= b["first_past_t"] - 1e-9]
    if not hit:
        return verdict("miss")
    if len(runs[side]) > 1:
        return verdict("extra")                      # a second departure in the window is a false alarm
    r0, r1 = t[hit[0][0]], t[hit[0][1]]
    kw = {"detector_cross_t": float(r0), "detector_end_t": float(r1),
          "detector_alarm_t": float(t[min(hit[0][0] + WL["run_frames"] - 1, len(t) - 1)])}
    for which, (bound, x) in (("out", (b["out"], r0)), ("back", (b["back"], r1))):
        if bound:
            lo, hi = bound
            err = round(max(lo - x, x - hi, 0.0), 3)
            ok = lo - tol <= x <= hi + tol
            return verdict("ok" if ok else "off_time", timed_on=which, err_s=err, **kw)
    return verdict("ok", timed_on=None, err_s=0.0, **kw)


def wl_lolo(cand: str, fit_sheets: list[dict], feat: dict) -> dict:
    """Leave one fit zone out at a time, set the candidate on the rest, and score the left-out zone's sheets:
    error 0 inside the labeled interval, else the distance to it (capped at 2 s); a miss, a false or extra
    departure, or one on the wrong side costs 2 s. Grazes don't count."""
    zones = sorted({sh["zone"] for sh in fit_sheets})
    errs = []
    for z in zones:
        held = [s for s in fit_sheets if s["zone"] == z and s["label"]["past"] != "unclear"]
        try:
            p = wl_fit(cand, [s for s in fit_sheets if s["zone"] != z], feat)
        except ValueError:
            errs += [WL["lolo_cap_s"]] * len(held)
            continue
        for sh in held:
            j = wl_judge(sh, feat, p)
            if j["kind"] == "graze":
                continue
            if j["kind"] == "ok":
                errs.append(j.get("err_s", 0.0))          # a correct "no" has no timing error
            elif j["kind"] == "off_time":
                errs.append(min(j["err_s"], WL["lolo_cap_s"]))
            else:
                errs.append(WL["lolo_cap_s"])
    return {"candidate": cand, "mean_error_s": round(float(np.mean(errs)), 3) if errs else None, "n": len(errs)}


def wl_select(fit_sheets: list[dict], feat: dict) -> dict:
    """W1 unless W2 lowers the leave-one-zone-out error by 0.1 s or more; then W3 against the one chosen."""
    lolo = {c: wl_lolo(c, fit_sheets, feat) for c in ("W1", "W2", "W3")}
    chosen = "W1"
    for c in ("W2", "W3"):
        m, cur = lolo[c]["mean_error_s"], lolo[chosen]["mean_error_s"]
        if m is not None and cur is not None and m <= cur - WL["select_margin_s"]:
            chosen = c
    return {"lolo": lolo, "chosen": chosen}


def wl_check_result(check_sheets: list[dict], control_sheets: list[dict], feat: dict, p: dict) -> dict:
    """The one-time check. Per side: each check zone is correct only if it has at least one sheet and every sheet
    there is correct (a missing or unclear sheet counts as not correct; the denominator stays 4). A side passes
    with 3 or more correct check zones and both of its controls correct."""
    out = {}
    for side in ("right", "left"):
        zones = {}
        for zid in [z["id"] for z in WL_ZONES if z["kind"] == "sweep" and z["group"] == "check"]:
            js = [wl_judge(sh, feat, p) for sh in check_sheets if sh["zone"] == zid and sh["side"] == side]
            zones[zid] = {"sheets": js, "correct": bool(js) and all(j["correct"] for j in js),
                          "why": "no maneuver landed in this zone" if not js else None}
        ctl = {}
        for zid in [z["id"] for z in WL_ZONES if z["kind"] == "control"]:
            js = [wl_judge(sh, feat, p) for sh in control_sheets if sh["zone"] == zid and sh["side"] == side]
            ctl[zid] = {"sheets": js, "correct": bool(js) and all(j["correct"] for j in js),
                        "why": "no maneuver landed in this zone" if not js else None}
        n_ok = sum(v["correct"] for v in zones.values())
        out[side] = {"check_zones": zones, "controls": ctl, "check_correct": n_ok, "check_of": WL["check_per_side"],
                     "controls_correct": all(v["correct"] for v in ctl.values()),
                     "passes": n_ok >= WL["check_needed"] and all(v["correct"] for v in ctl.values())}
    out["supports_white_line_detector"] = out["right"]["passes"] and out["left"]["passes"]
    return out


def wl_labeling_instructions() -> str:
    n, step = WL["panels"], WL["panel_step_s"]
    return f"""# Labeling: did a whole wheel go past a white edge line?

Each sheet is one short stretch from the camera behind the car: {n} frames, {step:g} s apart, numbered left to
right, top to bottom. The matching video (same number) is there if a still is hard to read. No speed, position,
error value or verdict is shown, and the sheets are in random order. Don't open anything outside this folder until
you've sent the labels back.

**Definition (the trial's, fixed before any scoring).** The road includes its painted edge lines. A wheel is *off
the road* when the whole wheel is past the outer edge of the white edge line, on the shoulder, gravel, grass or dirt.

Fill one row of `labels.csv` per sheet:
- `past`: `yes` if a panel clearly shows a whole wheel past a white edge line; `no` if every panel clearly shows
  every wheel on that side on or inside the paint; `unclear` if you can't tell for the sheet as a whole.
- `side`: for `yes`, `left` or `right`.
- `first_past_panel` and `last_past_panel`: for `yes`, the first and last panels that clearly show a wheel past.
  If panel 1 already shows it, write 1 (the crossing started before the sheet); if panel {n} still shows it,
  write {n}.
- `first_wheel`: which wheel was past first: `front`, `rear`, `both` or `unclear`.
- `unclear_panels`: panels, separated by spaces, where the wheels on that side can't be judged (hidden by the car,
  in shadow, blurred, out of frame). A panel only counts as "not past" if you can see both wheels on that side
  inside the paint; if one is hidden and the visible one isn't past, list the panel here.
- `notes`: optional.

Label from the images alone and keep your first judgment.
"""


def wl_track_layout(case_dir: Path) -> dict:
    """Turn per node (degrees, + = right) and node positions, from D's clean capture-test laps (lap 2). Layout
    only: nothing here sets a threshold. Written once next to the case; never overwritten."""
    case_dir = Path(case_dir)
    out = case_dir / "track_layout.json"
    if out.exists():
        return read_json(out)
    src = case_dir / "checks" / "capture_test" / "drive-20261124T022022Z"
    rows = load_rows(src)
    t = np.array([r["t_frame_recv"] for r in rows])
    tel = [r["telemetry"] for r in rows]
    node = np.array([int(x["activeNode"]) for x in tel])
    yaw = np.unwrap(np.radians([float(x["yaw"]) for x in tel]))
    pos = np.array([[float(x["pos_x"]), float(x["pos_z"])] for x in tel])
    seam = np.flatnonzero(np.diff(node) < -50)
    if len(seam) < 2:
        raise RuntimeError("the capture-test drive doesn't contain a full second lap")
    lap = np.zeros(len(t), bool)
    lap[seam[0] + 1:seam[1] + 1] = True
    turn, xy = [], []
    for n in range(WL_TOTAL_NODES):
        i = np.flatnonzero(lap & (node == n))
        if len(i) < 2:
            raise RuntimeError(f"node {n} has too few frames on lap 2")
        turn.append(round(float(np.degrees(yaw[i[-1]] - yaw[i[0]])), 2))
        xy.append([round(float(v), 4) for v in pos[i[0]]])
    res = {"source": str(src.relative_to(case_dir)), "source_sha256": sha256_path(src / "telemetry.jsonl"),
           "lap": "second full lap of D's capture-test drive", "turn_deg_per_node": turn, "node_xy": xy,
           "written_utc": utc_now()}
    write_json_atomic(out, res)
    return res


def wl_cue_card(case_dir: Path) -> list[Path]:
    """The driver's cue card: a track map with the zones, and what each stop's landmark looks like just before
    you reach it (chase view where passes 1-2 filmed it, otherwise the car's own front camera). New files only."""
    import cv2
    case_dir = Path(case_dir)
    lay = wl_track_layout(case_dir)
    folder = case_dir / "cues_pass3"
    folder.mkdir(exist_ok=True)
    xy = np.array(lay["node_xy"])
    lo, hi = xy.min(0), xy.max(0)
    sc = 620 / float(max(hi - lo))
    P = ((xy - lo) * sc + 60).astype(int)
    P[:, 1] = 760 - P[:, 1]
    img = np.full((800, 760, 3), 255, np.uint8)
    for i in range(WL_TOTAL_NODES):
        cv2.line(img, tuple(map(int, P[i])), tuple(map(int, P[(i + 1) % WL_TOTAL_NODES])), (170, 170, 170), 6)
    colour = {"fit": (200, 110, 30), "check": (20, 120, 240), "control": (160, 40, 160), "excluded": (120, 120, 120)}
    spans = [(z["id"], z["nodes"], "control" if z["kind"] == "control" else z["group"]) for z in WL_ZONES]
    spans.append(("no maneuvers", WL_EXCLUDED, "excluded"))
    centre = P.mean(0)
    for zid, (a, b), g in spans:
        for i in range(a, b):
            cv2.line(img, tuple(map(int, P[i])), tuple(map(int, P[i + 1])), colour[g], 10)
        m = P[(a + b) // 2].astype(float)
        out = (m - centre) / max(float(np.linalg.norm(m - centre)), 1.0)      # push the label outward
        x, y = int(m[0] + 34 * out[0]) - 12, int(m[1] + 34 * out[1]) + 6
        if zid == "Z5":                                   # the track bends back in here, so outward hits the line
            x, y = int(m[0]) + 18, int(m[1]) + 6
        cv2.putText(img, zid, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour[g], 2)
    cv2.circle(img, tuple(map(int, P[0])), 9, (0, 0, 0), -1)
    cv2.putText(img, "start/finish (checkered line)", (int(P[0][0]) + 14, int(P[0][1]) + 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 1)
    d = P[4] - P[0]
    cv2.arrowedLine(img, (int(P[0][0]) - 30, int(P[0][1])), (int(P[0][0] - 30 + d[0]), int(P[0][1] + d[1])), (0, 0, 0),
                    2, tipLength=0.3)
    y0 = 470
    for txt, g in (("fit location (sweep)", "fit"), ("check location (sweep)", "check"),
                   ("check control (near-line,", "control"), ("   no tyre clears the paint)", None),
                   ("passes 1-2 area: drive through", "excluded")):
        if g:
            cv2.line(img, (440, y0), (480, y0), colour[g], 8)
        cv2.putText(img, txt, (490, y0 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        y0 += 24
    cv2.putText(img, "Lap 1: sweeps to the RIGHT", (440, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "Lap 2: same stops, to the LEFT", (440, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    map_png = folder / "track_map.png"
    cv2.imwrite(str(map_png), img)
    # landmark views, a little before each stop point
    stop_node = {"Z1": 104, "Z2": 7, "Z3": 30, "Z4": 36, "Z5": 46, "Z6": 55, "C1": 65, "Z7": 73, "C2": 85, "Z8": 95}
    p1 = case_dir / "checks" / "manual_calibration_1"
    r1 = load_rows(sorted((p1 / "bronze" / SURFACE_PARAMS["track"]).glob("*/telemetry.jsonl"))[0].parent)
    t1 = np.array([r["t_frame_recv"] for r in r1])
    n1 = np.array([int(r["telemetry"]["activeNode"]) for r in r1])
    wall = frame_wall_times(p1 / "full_pass.mkv")
    ct = case_dir / "checks" / "capture_test" / "drive-20261124T022022Z"
    rc = load_rows(ct)
    tc = np.array([r["t_frame_recv"] for r in rc])
    nc = np.array([int(r["telemetry"]["activeNode"]) for r in rc])
    seam = np.flatnonzero(np.diff(nc) < -50)
    lap = (np.arange(len(tc)) > seam[0]) & (np.arange(len(tc)) <= seam[1])
    tiles = []
    for z in sorted(WL_ZONES, key=lambda z: z["nodes"][0]):
        n = stop_node[z["id"]]
        k = np.flatnonzero(n1 == n)
        if len(k) and n <= 58:
            fr = read_frames(p1 / "full_pass.mkv", [int(np.argmin(np.abs(wall - t1[k[0]])))])
            im, src = next(iter(fr.values())), "chase view"
        else:
            i = int(np.flatnonzero(lap & (nc == n))[0])
            im, src = cv2.imread(str(ct / rc[i]["file"])), "car's front camera"
        im = cv2.resize(im, (480, 270))
        cv2.rectangle(im, (0, 0), (480, 26), (0, 0, 0), -1)
        cv2.putText(im, f"{z['id']} stop coming up ({src})", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    land_png = folder / "landmarks.png"
    cv2.imwrite(str(land_png), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
    return [map_png, land_png]


def wl_plan(case_dir: Path, attempt: int = 1) -> dict:
    return {"folder": str(Path(case_dir) / "checks" / manual_dir(3, attempt)), "zones": wl_zone_table(), "steps": wl_steps(),
            "sheets": f"{WL['panels']} panels at {WL['panel_step_s']} s per maneuver, from {WL['sheet_before_peak_s']} s "
                      "before its furthest-out point; shuffled; key withheld",
            "never": "scored against D, an automatic retry, sealing, the 12 launches"}


def analyse_whiteline(folder: Path, case_dir: Path) -> dict:
    """After the drive: liveness, alignment at every restart, the maneuvers by zone, and the blinded packet.
    The record holds no cte or detector values, so it can be opened before labeling."""
    import cv2
    folder, case_dir = Path(folder), Path(case_dir)
    sessions = sorted((folder / "bronze" / SURFACE_PARAMS["track"]).glob("*/telemetry.jsonl"))
    if len(sessions) != 1:
        return {"analysis": {"ok": False, "why": f"expected one recorded session, found {len(sessions)}"}}
    rows = load_rows(sessions[0].parent)
    if len(rows) < 100:
        return {"analysis": {"ok": False, "why": f"only {len(rows)} rows were recorded (was REC on?)"}}
    lay = wl_track_layout(case_dir)
    feat = wl_features(rows, lay["turn_deg_per_node"])
    speed = np.array([float(r["telemetry"].get("speed") or 0.0) for r in rows])
    w, ch = scene_change(folder / "full_pass.mkv")
    out: dict[str, Any] = {"session": sessions[0].parent.name, "rows": len(rows),
                           "menu_to_track": transition_before(w, ch, float(feat["t"][0])),
                           "moving_vs_still": moving_check(w, ch, feat["t"], speed), "capture_rate": capture_rate(w)}
    al = alignment_from_rest(w, ch, feat["t"], speed)
    out["alignment_from_rest"] = al
    restarts = [(a["telemetry_leaves_rest"], a["video_departure"].get("offset_s")) for a in al["starts"]]
    mans = wl_excursions(feat["t"], feat["cte"], feat["node"])
    for m in mans:
        near = [(abs(m["peak_t"] - ts), off) for ts, off in restarts if abs(m["peak_t"] - ts) <= WL["restart_max_s"]]
        off = min(near, key=lambda x: x[0])[1] if near else None
        m["restart_offset_s"] = off
        m["aligned"] = off is not None and abs(off) <= SURFACE_PARAMS["capture"]["max_sync_disagreement_s"]
    usable = [m for m in mans if m["zone"] and m["aligned"]]
    rng = random.Random(WL["seed"])
    order = list(range(len(usable)))
    rng.shuffle(order)
    packet = folder / "packet"
    packet.mkdir(exist_ok=True)
    key = []
    for n, j in enumerate(order, 1):
        m, sid = usable[j], f"S{n:02d}"
        times = wl_panel_times(m["peak_t"])
        cv2.imwrite(str(packet / f"{sid}.png"), sheet_from_video(folder / "full_pass.mkv", w, times, WL["tile_width"]))
        write_example_clip(folder / "full_pass.mkv", w, times[0] - WL["clip_pad_s"], times[-1] + WL["clip_pad_s"],
                           packet / f"{sid}.mp4")
        key.append({"sheet_id": sid, "zone": m["zone"], "kind": m["kind"], "group": m["group"], "side": m["side"],
                    "peak_t": m["peak_t"], "peak_node": m["peak_node"], "panel_times": times})
    write_text_atomic(packet / "LABELING.md", wl_labeling_instructions())
    with open(packet / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["sheet_id", "past", "side", "first_past_panel", "last_past_panel", "first_wheel",
                     "unclear_panels", "notes"])
        for k in key:
            wr.writerow([k["sheet_id"], "", "", "", "", "", "", ""])
    write_json_atomic(case_dir / "withheld" / f"{folder.name}_sheet_key.json", {"key": key, "rules": WL})
    found = {}
    for m in mans:
        found.setdefault(f"{m['zone'] or 'outside any zone'} {m['side']}", []).append(m["peak_node"])
    out["maneuvers_found"] = found
    out["unaligned"] = [{"zone": m["zone"], "side": m["side"], "offset_s": m["restart_offset_s"]} for m in mans if not m["aligned"]]
    missing = [f"{z['id']} {s}" for z in WL_ZONES for s in ("right", "left")
               if not any(m["zone"] == z["id"] and m["side"] == s for m in usable)]
    out["zones_without_a_usable_maneuver"] = missing
    out["sheets"] = len(key)
    return out


# Top-up and combining, fixed 2026-11-27, before the top-up drive. Attempt 9 is short of the minimum
# on right C2 and a left check zone. The top-up drive covers only the gaps: one lap with left Z4, left Z7, right C2
# and right Z8, then on to left Z8 on the next lap. Combining rule: attempt 9's usable sheets stand for every
# zone and side they cover; a top-up sheet is used only for a zone and side attempt 9 has no usable sheet for.
# Zones, groups, sheet rules, candidates and the pass mark are unchanged.
WL_TOPUP = [("Z4", "left", 0), ("Z7", "left", 0), ("C2", "right", 0), ("Z8", "right", 0), ("Z8", "left", 1)]
WL_COMBINE = {"base": 9, "topup": 10, "dir": "manual_calibration_3_combined"}


def wl_pick_sheets(base_key: list[dict], topup_key: list[dict]) -> list[dict]:
    """The combining rule: base sheets for every zone-side they cover; top-up only where the base has none."""
    have = {(k["zone"], k["side"]) for k in base_key}
    return ([dict(k, source=manual_dir(3, WL_COMBINE["base"])) for k in base_key] +
            [dict(k, source=manual_dir(3, WL_COMBINE["topup"])) for k in topup_key if (k["zone"], k["side"]) not in have])


def wl_combine(case_dir: Path) -> dict:
    """One blinded packet from attempt 9 plus the top-up, by the fixed rule. New folder; refuses to overwrite."""
    case_dir = Path(case_dir)
    out = case_dir / "checks" / WL_COMBINE["dir"]
    if out.exists():
        raise RuntimeError(f"{out} exists; the combined packet is built once")
    keys = {n: read_json(case_dir / "withheld" / f"{manual_dir(3, WL_COMBINE[n])}_sheet_key.json")["key"]
            for n in ("base", "topup")}
    picked = wl_pick_sheets(keys["base"], keys["topup"])
    random.Random(WL["seed"] + 10).shuffle(picked)
    packet = out / "packet"
    packet.mkdir(parents=True)
    key = []
    for n, k in enumerate(picked, 1):
        sid = f"C{n:02d}"
        src = case_dir / "checks" / k["source"] / "packet"
        for ext in (".png", ".mp4"):
            shutil.copyfile(src / f"{k['sheet_id']}{ext}", packet / f"{sid}{ext}")
        key.append(dict(k, source_sheet=k["sheet_id"], sheet_id=sid))
    write_text_atomic(packet / "LABELING.md", wl_labeling_instructions())
    with open(packet / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["sheet_id", "past", "side", "first_past_panel", "last_past_panel", "first_wheel",
                     "unclear_panels", "notes"])
        for k in key:
            wr.writerow([k["sheet_id"], "", "", "", "", "", "", ""])
    write_json_atomic(case_dir / "withheld" / f"{WL_COMBINE['dir']}_sheet_key.json", {"key": key, "rules": WL,
                      "combine": WL_COMBINE})
    cover = {}
    for k in key:
        cover.setdefault(k["side"], []).append(k["zone"])
    return {"sheets": len(key), "from_base": sum(k["source"].endswith(str(WL_COMBINE["base"])) for k in key),
            "coverage": {s: sorted(v) for s, v in cover.items()}}


def _wl_rows_and_feat(case_dir: Path, sources: list[str]) -> tuple[list[dict], dict]:
    """Rows and per-frame features from one or more recorded attempts. Each attempt's heading term is computed on
    its own rows; frame times are wall-clock, so attempts never overlap once concatenated."""
    rows, feats = [], []
    turn = wl_track_layout(case_dir)["turn_deg_per_node"]
    for src in sources:
        folder = case_dir / "checks" / src
        r = load_rows(sorted((folder / "bronze" / SURFACE_PARAMS["track"]).glob("*/telemetry.jsonl"))[0].parent)
        rows.append(r)
        feats.append(wl_features(r, turn))
    feat = {k: np.concatenate([f[k] for f in feats]) for k in feats[0]}
    return rows, feat


def wl_score_case(case_dir: Path, labels_csv: Path, attempt: int = 1, combined: bool = False) -> dict:
    """Labels in; then fit on fit zones, choose, freeze, and only then the one-time check. Each output is written
    once; a rerun refuses."""
    case_dir = Path(case_dir)
    folder = case_dir / "checks" / (WL_COMBINE["dir"] if combined else manual_dir(3, attempt))
    det_p, chk_p = folder / "white_line_detector.json", folder / "white_line_check.json"
    if det_p.exists() or chk_p.exists():
        raise RuntimeError("the white-line detector is already frozen or checked; this step runs once")
    key = read_json(case_dir / "withheld" / f"{folder.name}_sheet_key.json")["key"]
    labels = wl_read_labels(labels_csv, [k["sheet_id"] for k in key])
    write_json_atomic(folder / "labels_saved.json", {"saved_utc": utc_now(), "labels": labels,
                                                    "sha256": sha256_path(Path(labels_csv))})
    sources = sorted({k.get("source", folder.name) for k in key})
    row_sets, feat = _wl_rows_and_feat(case_dir, sources)
    sheets = []
    for k in key:
        times = k["panel_times"]
        idx = np.flatnonzero((feat["t"] >= times[0] - 1e-6) & (feat["t"] <= times[-1] + 1e-6))
        lab = labels[k["sheet_id"]]
        st = wl_panel_states(lab)
        sh = dict(k, label=lab, states=st, times=times, idx=idx)
        sh["y"] = wl_frame_labels(feat["t"][idx], st, times, lab["side"] if lab["past"] == "yes" else None)
        sheets.append(sh)
    fit = [s for s in sheets if s["group"] == "fit" and s["label"]["past"] != "unclear"]
    sel = wl_select(fit, feat)
    p = wl_fit(sel["chosen"], fit, feat)
    frozen = {"frozen_utc": utc_now(), "params": p, "selection": sel, "rules": WL,
              "fit_sheets": [s["sheet_id"] for s in fit]}
    frozen["sha256"] = sha256_obj({k: frozen[k] for k in ("params", "rules")})
    write_json_atomic(det_p, frozen)
    chk = wl_check_result([s for s in sheets if s["group"] == "check" and s["kind"] == "sweep"],
                          [s for s in sheets if s["kind"] == "control"], feat, p)
    # comparisons, reported on every sheet: height-and-roll, and the car-centre cte at the labeled first-past panel
    deps = [e for rs in row_sets for e in departures(surface_frames(rs, SURFACE_PARAMS["detector"]),
                                                      SURFACE_PARAMS["detector"])]
    per = []
    for s in sheets:
        b = wl_boundaries(s["states"], s["times"]) if s["label"]["past"] == "yes" else {}
        j = int(np.argmin(np.abs(feat["t"] - b["first_past_t"]))) if b.get("first_past_t") is not None else None
        per.append({"sheet": s["sheet_id"], "zone": s["zone"], "group": s["group"], "kind": s["kind"], "side": s["side"],
                    "label": s["label"]["past"], "first_wheel": s["label"]["first_wheel"],
                    "cte_at_first_past": round(float(feat["cte"][j]), 3) if j is not None else None,
                    "height_roll_departure": any(s["times"][0] <= e["t"] <= s["times"][-1] and e["kind"] == "departure"
                                                 for e in deps)})
    res = {"checked_utc": utc_now(), "detector_sha256": frozen["sha256"], "check": chk, "per_sheet": per}
    write_json_atomic(chk_p, res)
    return {"selection": sel, "params": p, "check": chk, "per_sheet": per}


def wl_dry_summary(res: dict) -> str:
    pl, zt = res["plan"], res["plan"]["zones"]
    lines = ["White-line calibration pass 3, dry run (nothing started, nothing written).",
             f"  gamepad(s) found: {res['gamepads'] or 'NONE - connect the pad first'}; gfxcapture: {res['gfxcapture_available']}",
             f"  configuration matched: {res['configuration']['configuration_matched']}; folder already exists: "
             f"{res['folder_exists']}; track layout ready: {res.get('track_layout_ready')}; cue card ready: "
             f"{res.get('cue_card_ready')}",
             "  locations (one zone = one location on both laps; nodes inclusive):",
             "    zone  nodes     section     kind     group  mean turn/node  gap to next"]
    turn = res.get("zone_turn_deg") or {}
    for z in zt["zones"]:
        lines.append(f"    {z['id']:<5} {z['nodes'][0]:>3}-{z['nodes'][1]:<4} {z['section']:<11} {z['kind']:<8} "
                     f"{z['group']:<6} {turn.get(z['id'], float('nan')):>+8.1f} deg   {z['gap_to_next']['nodes']} nodes "
                     f"to {z['gap_to_next']['zone']}")
    lines += [f"    excluded (passes 1-2): nodes {zt['excluded'][0]}-{zt['excluded'][1]}",
              f"  smallest gap between zones: {zt['min_gap_nodes']} nodes (the +-3 merge can't join zones: "
              f"{zt['merge_rule_safe']}); groups follow the approved rule: {zt['groups_follow_rule']}",
              f"  per side: fit {zt['fit_zones']}, check {zt['check_zones']} ({zt['check_locations_per_side']}), "
              f"controls {zt['controls']}; flag: {zt['flag'] or 'none'}",
              f"  sheets: {pl['sheets']}", "  cue sheet:", *[f"    {i + 1}. {s}" for i, s in enumerate(pl["steps"])],
              f"  never: {pl['never']}", f"  writes: {pl['folder']}"]
    return "\n".join(lines)


# The one-glance card for the drive (added after attempt 1, when the full cue sheet proved too long to hold in
# mind). Same stops and zones as WL_ZONES; nothing about the rules changes.
WL_SHORT_CUES = [
    ("head", "As soon as the car appears: press A (REC). Don't let it sit."),
    ("head", "EVERY STOP: stop -> pull away -> drift out past the white line -> hold 1-2 s -> back to your lane"),
    ("head", "LAP 1 = sweep RIGHT.   LAP 2 = same stops, sweep LEFT to the FAR-LEFT white line"),
    ("head", "      (across the yellow line AND the oncoming lane), then back to your lane."),
    ("head", "Voice: STOP -> stay still -> GO (after 3 s) -> sweep out and back. Next STOP comes after."),
    ("stop", "1   Start line (lap 2: just past the checkered line)  ->  sweep"),
    ("stop", "2   Just past the 1st big RIGHT cone (bend 1)  ->  sweep, back before the LEFT cone"),
    ("skip", "     Shady straight into bend 2: NO STOP"),
    ("stop", "3   Just past the cone sitting ON the right line (bend 2)  ->  sweep"),
    ("stop", "4   Just past the next RIGHT cone  ->  sweep as the road bends left"),
    ("stop", "5   About 3 s later, still bending left  ->  sweep"),
    ("stop", "6   Just past the RIGHT cone at tight bend 3  ->  sweep"),
    ("touch", "7   Road straightens after bend 3  ->  TOUCH the line only, don't cross"),
    ("stop", "8   Just past the RIGHT cone before bend 4  ->  sweep"),
    ("touch", "9   Long straight, tree shadows  ->  TOUCH the line only, don't cross"),
    ("stop", "10  Just past the PAIR of cones  ->  sweep, back before the finish line"),
    ("head", "After lap 2's stop 10: cross the finish line, stop, press Back or Start."),
    ("note", "Lost? Stop the car and read this. Standing still costs nothing. Never press B. Never sweep into a cone."),
]
WL_CUE_ZONES = ["Z1", "Z2", None, "Z3", "Z4", "Z5", "Z6", "C1", "Z7", "C2", "Z8"]   # stop numbers -> zones


def wl_card_image(out_png: Path) -> Path:
    """Render WL_SHORT_CUES large enough to read from a phone or a second screen."""
    from PIL import Image, ImageDraw, ImageFont
    font_dir = Path("C:/Windows/Fonts")
    reg = ImageFont.truetype(str(font_dir / "arial.ttf"), 30)
    bold = ImageFont.truetype(str(font_dir / "arialbd.ttf"), 30)
    img = Image.new("RGB", (1500, 80 + 56 * len(WL_SHORT_CUES)), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 24), "Pass 3 cue card", font=ImageFont.truetype(str(font_dir / "arialbd.ttf"), 36), fill="black")
    y = 84
    colour = {"head": (0, 0, 0), "stop": (20, 70, 160), "skip": (110, 110, 110), "touch": (150, 30, 150),
              "note": (180, 40, 40)}
    for kind, txt in WL_SHORT_CUES:
        d.text((40, y), txt, font=bold if kind in ("head", "touch") else reg, fill=colour[kind])
        y += 56
    img.save(out_png)
    return out_png
