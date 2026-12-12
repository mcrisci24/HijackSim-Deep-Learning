"""Evaluator case: does the runner's off-road rule detect what an operator needs it to?

Separate from the policy cases. It reads ordinary development footage on one track (runs/drive plus fresh
launches made by the unchanged runner), never runs/test or a test track, and never changes a steering
checkpoint, the runner or any earlier case.

The steps:
1. Replay the runner's own intervention rules offline on the saved telemetry, and check that the replay
   reproduces every logged intervention.
2. Split whole launches into development and evaluation, then cut a small, bounded sample of 6 s clips:
   logged departures, the largest-|cte| moment with no intervention (where misses would hide), and
   ordinary turns or random stretches.
3. Render each clip as 12 numbered frames with no telemetry, no trigger values and no runner verdict,
   under a random id. A reviewer labels them: left the drivable surface yes / no / unclear.
4. After the labels are sealed: score the current evaluator on the development clips; if that warrants a
   change, set the one alternative's limit on development clips only; compare both on the untouched
   evaluation clips (missed departures, false alarms in ordinary driving, time to flag); decide.
"""
from __future__ import annotations

import csv
import random
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from hijacksim import PROJECT_ROOT
from repairbench.adapters.hijacksim_sim import (_rel, _toml, assert_source_allowed, assert_track_allowed, load_rows,
                                                split_attempts)
from repairbench.io import read_json, sha256_obj, utc_now, write_json_atomic, write_text_atomic

EVAL_PARAMS: dict[str, Any] = {
    "track": "generated_track",
    "pool": ["runs/drive/*_generated_track*", "runs/repairbench/d-node23/diagnostics/recurrence_v1/launches/*"],
    # The two clips that raised the question go to development: they shape the design, so they can't
    # also be the test. Everything else is split by whole launch with a fixed seed.
    "forced_development": ["20261120T140028Z_D_generated_track", "L03-20261123T214050Z"],
    "split_seed": 20261124,
    "development_clean_launches": 5,
    "panels": 12, "panel_step_frames": 10, "upscale": 2,
    "exclude_before_flag_frames": 120, "settle_frames_after_reset": 20,
    "max_departure_clips_per_launch": 2,
    "flag_window_after_onset_s": 5.0,
    "decision": {"min_eval_departures": 3, "keep_if_median_ttf_le_s": 1.0, "advance_if_ttf_gain_ge_s": 0.5,
                 "max_extra_false_alarms": 0, "max_unclear_share": 0.2},
}
LABEL_VALUES = ("yes", "no", "unclear")


def current_evaluator() -> dict:
    """The runner's rules exactly as configured (configs/drive.toml [safety] + the Silver off-road limit)."""
    saf = _toml("configs/drive.toml")["safety"]
    lim = _toml("configs/silver.toml")["off_road_abs_cte"]
    return {"off_road_abs_cte": float(lim.get(EVAL_PARAMS["track"], lim["default"])),
            "offroad_frames": saf["offroad_frames"], "stuck_frames": saf["stuck_frames"], "stuck_speed": saf["stuck_speed"],
            "wrong_way_frames": saf["wrong_way_frames"], "node_moves_to_trust": saf["node_moves_to_trust"]}


def _wrapped_step(a: int, b: int, total: int) -> int:
    return ((b - a + total // 2) % total) - total // 2


def replay_evaluator(rows: list[dict], ev: dict, first_only: bool = True) -> list[dict]:
    """The runner's intervention rules, replayed frame by frame on saved telemetry (state resets per attempt).

    Mirrors drive_one: cte counts only once activeNode has moved node_moves_to_trust times since the reset;
    off-road needs offroad_frames in a row beyond the limit; stuck needs stuck_frames below stuck_speed;
    wrong way needs a full window of net backwards progress.

    first_only=True stops each attempt at its first flag, as the real reset did: that's how the replay is
    checked against the logged interventions. first_only=False runs it as a detector that clears its counters
    after each flag and keeps going. That's the fair way to score an alternative rule on the same footage,
    because the real run didn't reset where the alternative would have fired, so the footage after that
    point still exists. For the current rule the two views are the same: every attempt ends at its flag.
    """
    flags, start = [], 0
    for i in range(1, len(rows) + 1):
        if i < len(rows) and rows[i]["reset_index"] == rows[start]["reset_index"]:
            continue
        prev, moves, off, stuck = None, 0, 0, 0
        recent: deque[int] = deque(maxlen=ev["wrong_way_frames"])
        for j in range(start, i):
            t = rows[j]["telemetry"]
            node, total = int(t["activeNode"]), int(t["totalNodes"])
            if prev is not None:
                st = _wrapped_step(prev, node, total)
                moves += int(st != 0)
                recent.append(st)
            prev = node
            trusted = moves >= ev["node_moves_to_trust"]
            off = off + 1 if (trusted and abs(float(t.get("cte") or 0.0)) > ev["off_road_abs_cte"]) else 0
            stuck = stuck + 1 if float(t.get("speed") or 0.0) < ev["stuck_speed"] else 0
            cause = ("off_road" if off >= ev["offroad_frames"] else "stuck" if stuck >= ev["stuck_frames"] else
                     "wrong_way" if trusted and len(recent) == recent.maxlen and sum(recent) < -3 else None)
            if cause:
                flags.append({"frame": j, "t": rows[j]["t_frame_recv"], "cause": cause, "node": node,
                              "reset_index": rows[j]["reset_index"]})
                if first_only:
                    break
                off = stuck = 0
                recent.clear()
        start = i
    return flags


def pool_launches() -> list[Path]:
    """Ordinary development launches on the track: complete, never test tracks, never runs/test."""
    out = []
    for pattern in EVAL_PARAMS["pool"]:
        for d in sorted(PROJECT_ROOT.glob(pattern)):
            if not (d / "telemetry.jsonl").exists() or not (d / "manifest.json").exists():
                continue
            man = read_json(d / "manifest.json")
            if man.get("track") != EVAL_PARAMS["track"] or man.get("status") != "complete":
                continue
            assert_source_allowed(d)
            out.append(d)
    assert_track_allowed(EVAL_PARAMS["track"], "evaluator pool")
    return out


def validate_replay(launches: list[Path], ev: dict) -> dict:
    """Does the offline replay reproduce every logged intervention (cause and frame) in every launch?"""
    per, ok = [], True
    for d in launches:
        rows = load_rows(d)
        events = read_json(d / "manifest.json")["events"]
        atts = split_attempts(rows, events)
        flags = replay_evaluator(rows, ev)
        # the logged intervention ends its attempt on that attempt's last frame
        logged_frames, i = [], 0
        for a in atts:
            n = len(a["rows"])
            if a["ended"]["by"] == "intervention":
                logged_frames.append((i + n - 1, a["ended"].get("cause")))
            i += n
        got = [(f["frame"], f["cause"]) for f in flags]
        match = got == logged_frames
        ok &= match
        per.append({"launch": d.name, "logged": len(logged_frames), "replayed": len(got), "identical": match})
    return {"all_identical": ok, "launches": per}


# ---------- the sample ----------

def split_launches(launches: list[Path], ev: dict) -> dict[str, list[str]]:
    names = [d.name for d in launches]
    forced = [n for n in EVAL_PARAMS["forced_development"] if n in names]
    flagged, clean = [], []
    for d in launches:
        if d.name in forced:
            continue
        rows = load_rows(d)
        (flagged if replay_evaluator(rows, ev) else clean).append(d.name)
    rng = random.Random(EVAL_PARAMS["split_seed"])
    clean = sorted(clean)
    rng.shuffle(clean)
    k = EVAL_PARAMS["development_clean_launches"]
    # Launches with logged interventions that weren't forced into development stay in evaluation, so the
    # untouched set holds the departures it can.
    return {"development": sorted(forced + clean[:k]), "evaluation": sorted(flagged + clean[k:])}


def _windows(rows: list[dict], flags: list[dict], launch_index: int, rng: random.Random) -> list[dict]:
    """Up to two departure clips, one largest-|cte| clip, and one turn or random clip (alternating by launch)."""
    P = EVAL_PARAMS
    span = (P["panels"] - 1) * P["panel_step_frames"]
    n = len(rows)
    blocked = np.zeros(n, bool)
    starts = [0] + [i for i in range(1, n) if rows[i]["reset_index"] != rows[i - 1]["reset_index"]]
    for s in starts:
        blocked[s:s + P["settle_frames_after_reset"]] = True
    for f in flags:
        blocked[max(0, f["frame"] - P["exclude_before_flag_frames"]):f["frame"] + 1] = True
    attempt = np.array([r["reset_index"] for r in rows])
    out = []

    def fits(a: int) -> bool:
        return 0 <= a and a + span < n and attempt[a] == attempt[a + span] and not blocked[a:a + span + 1].any()

    def take(a: int, kind: str, why: str) -> None:
        out.append({"kind": kind, "first_frame": a, "last_frame": a + span, "why": why})
        blocked[a:a + span + 1] = True

    for f in flags[:P["max_departure_clips_per_launch"]]:
        a = f["frame"] - span
        if a >= 0 and attempt[a] == attempt[f["frame"]]:
            out.append({"kind": "logged_departure", "first_frame": a, "last_frame": f["frame"],
                        "why": f"window ends on the logged {f['cause']} flag"})
    cte = np.array([abs(float(r["telemetry"].get("cte") or 0.0)) if r.get("cte_trusted") else 0.0 for r in rows])
    for c in np.argsort(-cte):
        a = int(c) - 60
        if fits(a):
            take(a, "largest_cte_no_flag", f"largest trusted |cte| outside flags and resets ({cte[c]:.2f})")
            break
    if launch_index % 2 == 0:
        steer = np.convolve([abs(r["cmd_steering"]) for r in rows], np.ones(10) / 10, mode="same")
        for c in np.argsort(-steer):
            a = int(c) - 60
            if fits(a):
                take(a, "ordinary_turn", f"sharpest steering outside flags ({steer[c]:.2f})")
                break
    else:
        cands = [a for a in range(0, n - span) if fits(a)]
        if cands:
            take(rng.choice(cands), "random_no_flag", "random window outside flags")
    return out


def _sheet(d: Path, rows: list[dict], first: int, out_png: Path) -> list[dict]:
    """12 frames, 0.5 s apart, numbered 1-12 and nothing else on the image."""
    from PIL import Image, ImageDraw
    P = EVAL_PARAMS
    up = P["upscale"]
    panels = []
    sheet = Image.new("RGB", (4 * 160 * up, 3 * 120 * up), "black")
    draw = ImageDraw.Draw(sheet)
    for k in range(P["panels"]):
        i = first + k * P["panel_step_frames"]
        with Image.open(d / rows[i]["file"]) as im:
            tile = im.convert("RGB").resize((160 * up, 120 * up), Image.NEAREST)
        x, y = (k % 4) * 160 * up, (k // 4) * 120 * up
        sheet.paste(tile, (x, y))
        draw.rectangle([x, y, x + 22, y + 16], fill="black")
        draw.text((x + 4, y + 3), str(k + 1), fill="white")
        panels.append({"panel": k + 1, "frame": i, "t": rows[i]["t_frame_recv"]})
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return panels


INSTRUCTIONS = """# Labeling: did the car leave the drivable surface?

One short task, about 12-15 minutes. Open each image in `clips/`. Each image is one 6-second clip from the car's
own camera: 12 frames, 0.5 s apart, numbered 1-12 left to right, top to bottom. No speed, position, error
value or verdict is shown, on purpose. Please don't open anything outside this `labeling` folder until you've sent
the labels back.

**Definition, fixed before any scoring.** In a frame the car is *off the drivable surface* when the ground directly
in front of the car (the bottom-centre of the image) is not road, meaning grass, dirt, or an object the car is
against, or when no road surface is visible at all. Road includes its painted lines and any shadow lying on it.

**For each clip**, fill one row of `labels.csv` (copy `labels_template.csv`):
- `left_drivable_surface`: `yes` if any frame is clearly off the surface; `no` if every frame is clearly on it;
  `unclear` if you can't tell for some frame and none is clearly off.
- `first_off_panel`: for `yes` only, the first panel (1-12) that is clearly off.
- `notes`: optional.

Label from the images alone and keep your first judgment.
"""


def build_case(case_dir: Path) -> dict:
    """Everything up to the labeling packet. Writes only inside case_dir."""
    case_dir = Path(case_dir)
    if (case_dir / "case.json").exists():
        raise RuntimeError(f"{case_dir} already exists; cases are never overwritten")
    ev = current_evaluator()
    launches = pool_launches()
    replay = validate_replay(launches, ev)
    split = split_launches(launches, ev)
    rng = random.Random(EVAL_PARAMS["split_seed"] + 1)
    clips = []
    for li, d in enumerate(launches):
        rows = load_rows(d)
        for w in _windows(rows, replay_evaluator(rows, ev), li, rng):
            clips.append({"launch": d.name, "launch_path": _rel(d), **w,
                          "split": "development" if d.name in split["development"] else "evaluation"})
    ids = set()
    while len(ids) < len(clips):
        ids.add("".join(rng.choice("ABCDEFGHJKMNPQRSTUVWXYZ") for _ in range(4)))
    ids = sorted(ids)
    rng.shuffle(ids)
    for c, cid in zip(clips, ids):
        c["clip_id"] = cid
        d = PROJECT_ROOT / c["launch_path"] if not Path(c["launch_path"]).is_absolute() else Path(c["launch_path"])
        c["panels"] = _sheet(d, load_rows(d), c["first_frame"], case_dir / "labeling" / "clips" / f"{cid}.png")
    lab = case_dir / "labeling"
    write_text_atomic(lab / "LABELING_INSTRUCTIONS.md", INSTRUCTIONS)
    with open(lab / "labels_template.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "left_drivable_surface", "first_off_panel", "notes"])
        for cid in sorted(ids):
            w.writerow([cid, "", "", ""])
    key = {"schema": "repairbench.evaluator_key/1", "created_utc": utc_now(), "clips": clips, "split": split}
    write_json_atomic(case_dir / "withheld" / "clip_key.json", key)
    write_json_atomic(case_dir / "checks" / "evaluator_replay.json", {"evaluator": ev, **replay})
    return {"evaluator": ev, "replay": replay, "split": split, "clips": len(clips), "key": key}


# ---------- after the labels ----------

def read_labels(path: Path, clip_ids: list[str]) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = {r["clip_id"].strip(): r for r in csv.DictReader(f)}
    missing = sorted(set(clip_ids) - set(rows))
    if missing:
        raise ValueError(f"labels missing for {len(missing)} clips: {missing[:5]}...")
    out = {}
    for cid in clip_ids:
        r = rows[cid]
        v = r["left_drivable_surface"].strip().lower()
        if v not in LABEL_VALUES:
            raise ValueError(f"{cid}: left_drivable_surface must be one of {LABEL_VALUES}")
        p = (r.get("first_off_panel") or "").strip()
        if v == "yes" and not (p.isdigit() and 1 <= int(p) <= EVAL_PARAMS["panels"]):
            raise ValueError(f"{cid}: a 'yes' needs first_off_panel 1-{EVAL_PARAMS['panels']}")
        out[cid] = {"label": v, "first_off_panel": int(p) if v == "yes" else None, "notes": r.get("notes", "")}
    return out


def evaluate_clips(clips: list[dict], labels: dict, ev: dict, window_s: float) -> dict:
    """Missed departures, false alarms in ordinary driving and time to flag, for one evaluator on these clips."""
    flags_by_launch: dict[str, list[dict]] = {}
    for c in clips:
        if c["launch"] not in flags_by_launch:
            d = PROJECT_ROOT / c["launch_path"] if not Path(c["launch_path"]).is_absolute() else Path(c["launch_path"])
            flags_by_launch[c["launch"]] = replay_evaluator(load_rows(d), ev, first_only=False)
    dep, missed, ttf, false_alarms, ordinary, unclear = 0, [], [], [], 0, 0
    for c in clips:
        lab = labels[c["clip_id"]]
        t0, t1 = c["panels"][0]["t"], c["panels"][-1]["t"]
        fl = flags_by_launch[c["launch"]]
        if lab["label"] == "unclear":
            unclear += 1
        elif lab["label"] == "yes":
            dep += 1
            onset = c["panels"][lab["first_off_panel"] - 1]["t"]
            hit = [f for f in fl if onset - 0.5 <= f["t"] <= onset + window_s]
            if hit:
                ttf.append(max(0.0, hit[0]["t"] - onset))
            else:
                missed.append(c["clip_id"])
        else:
            ordinary += 1
            if any(t0 <= f["t"] <= t1 for f in fl):
                false_alarms.append(c["clip_id"])
    return {"departures": dep, "missed": missed, "time_to_flag_s": ttf,
            "median_time_to_flag_s": float(np.median(ttf)) if ttf else None,
            "ordinary_clips": ordinary, "false_alarms": false_alarms, "unclear": unclear}


def set_alternative_limit(clips: list[dict], labels: dict) -> dict:
    """The one alternative: the same rules with a lower |cte| limit, set on development clips only.

    Midpoint between the largest |cte| in a development frame labeled on the surface and the smallest |cte|
    at a labeled first-off panel. If the two overlap, cte can't separate on from off here, and no limit is set.
    """
    on_max, off_min = 0.0, None
    for c in clips:
        lab = labels[c["clip_id"]]
        if lab["label"] == "unclear":
            continue
        d = PROJECT_ROOT / c["launch_path"] if not Path(c["launch_path"]).is_absolute() else Path(c["launch_path"])
        rows = load_rows(d)
        cut = lab["first_off_panel"] - 1 if lab["label"] == "yes" else len(c["panels"])
        for p in c["panels"][:cut]:
            on_max = max(on_max, abs(float(rows[p["frame"]]["telemetry"].get("cte") or 0.0)))
        if lab["label"] == "yes":
            v = abs(float(rows[c["panels"][cut]["frame"]]["telemetry"].get("cte") or 0.0))
            off_min = v if off_min is None else min(off_min, v)
    if off_min is None or off_min <= on_max:
        return {"limit": None, "on_surface_max_cte": on_max, "first_off_min_cte": off_min,
                "why": "no development departure, or on/off overlap in |cte|: a cte limit can't separate them"}
    return {"limit": round((on_max + off_min) / 2, 3), "on_surface_max_cte": on_max, "first_off_min_cte": off_min}


def decide(dev_cur: dict, ev_cur: dict, ev_alt: dict | None, n_eval: int, unclear_eval: int) -> tuple[str, str]:
    D = EVAL_PARAMS["decision"]
    if n_eval and unclear_eval / n_eval > D["max_unclear_share"]:
        return "collect specific missing evidence", f"{unclear_eval} of {n_eval} evaluation clips unclear"
    if ev_cur["departures"] < D["min_eval_departures"]:
        return ("collect specific missing evidence",
                f"only {ev_cur['departures']} labeled departures in the evaluation clips (< {D['min_eval_departures']})")
    cur_ok = not ev_cur["missed"] and (ev_cur["median_time_to_flag_s"] or 0) <= D["keep_if_median_ttf_le_s"]
    if cur_ok:
        return "keep the evaluator", "no missed departures and a short median time to flag"
    if ev_alt is None:
        # The evaluation clips show a problem, but there is no alternative defined on development clips to
        # test against it. A change can't be advanced on evaluation evidence alone.
        return ("collect specific missing evidence",
                "the evaluation clips show missed or slow flags, but no alternative was defined on development clips "
                "(not warranted there, or no |cte| limit separates on from off)")
    fewer_missed = len(ev_alt["missed"]) < len(ev_cur["missed"])
    faster = (ev_cur["median_time_to_flag_s"] is not None and ev_alt["median_time_to_flag_s"] is not None and
              ev_cur["median_time_to_flag_s"] - ev_alt["median_time_to_flag_s"] >= D["advance_if_ttf_gain_ge_s"])
    extra_fa = len(ev_alt["false_alarms"]) - len(ev_cur["false_alarms"])
    if (fewer_missed or faster) and extra_fa <= D["max_extra_false_alarms"]:
        return "advance the change to a fresh trial", "fewer misses or faster flags with no extra false alarms"
    return "keep the evaluator", "the alternative didn't help without extra false alarms"


def protocol(case_dir: Path, built: dict) -> dict:
    import inspect
    import sys
    return {
        "schema": "repairbench.protocol/1", "protocol_id": f"{Path(case_dir).name}.protocol", "version": "1",
        "incident_id": Path(case_dir).name, "created_utc": utc_now(), "kind": "evaluator case",
        "question": "Does the runner's off-road rule (|cte| > 8.0 for 0.5 s on generated_track) detect what an operator "
                    "needs: the car leaving the drivable surface?",
        "raised_by": "L03-20261123T214050Z in d-node23 (development only; never counted as independent confirmation)",
        "hashes": {"clip_key_sha256": sha256_obj(built["key"]), "evaluator_code_sha256":
                   sha256_obj(inspect.getsource(sys.modules[__name__])),
                   "drive_config_sha256": sha256_obj(_toml("configs/drive.toml")),
                   "silver_config_sha256": sha256_obj(_toml("configs/silver.toml"))},
        "decision_makers": {"labels": "one blinded reviewer (the assignment in labeling/)",
                            "rule": "the decision rule in analysis, applied mechanically"},
        "budgets": {"labeling": "one assignment, about 12-15 minutes", "compute": "offline replay only"},
        "diagnostics": {"rule_design": "gym-donkeycar max_cte 8.0: an RL episode-ending distance from the track's reference "
                                       "path; adopted as a provisional off-road limit, never calibrated by eye on this track",
                        "replay_check": built["replay"]},
        "evaluation": {"definition": INSTRUCTIONS.split("**Definition, fixed before any scoring.**")[1].split("**For each")[0].strip(),
                       "sample": {"clips": built["clips"], "split_by_whole_launch": built["split"],
                                  "parameters": EVAL_PARAMS},
                       "current_evaluator": built["evaluator"],
                       "alternative": "the same rules with one lower |cte| limit, set on development clips only "
                                      "(set_alternative_limit); checkpoints and runner unchanged"},
        "analysis": {"metrics": "missed departures (no flag from 0.5 s before to 5 s after the labeled first-off panel), "
                                "false alarms (a flag inside a clip labeled 'no'), time to flag (s); 'unclear' excluded and "
                                "counted",
                     "change_warranted_if": "on development clips the current evaluator misses a departure or its median time "
                                            "to flag exceeds 1.0 s",
                     "decision": EVAL_PARAMS["decision"],
                     "outcomes": ["keep the evaluator", "advance the change to a fresh trial (fixed D checkpoint)",
                                  "collect specific missing evidence"]},
        "disclosures": ["Before sealing I saw the telemetry and frames of the two forced development launches (the node-23 "
                        "incident and L03), and the recurrence-check summaries; not the clips' labels, which don't exist yet.",
                        "Clip windows are chosen from telemetry by fixed rules; the reviewer sees only the frames."],
    }


# ---------- sealing and scoring (the CLI calls these) ----------

def open_case(case_dir: Path, log) -> dict:
    """Build the sample and packet, then seal the protocol, the clip key and the first decision, all before any label."""
    from repairbench.seal import seal
    case_dir = Path(case_dir)
    built = build_case(case_dir)
    proto = protocol(case_dir, built)
    write_json_atomic(case_dir / "case.json", {"case": case_dir.name, "kind": "evaluator case", "question": proto["question"],
                                               "raised_by": proto["raised_by"], "created_utc": utc_now()})
    seal(case_dir, "protocol_v1", "protocol", proto)
    seal(case_dir, "clip_key_v1", "key", built["key"])
    seal(case_dir, "decision_s1", "decision", {
        "stage": 1, "decision": "collect specific missing evidence",
        "evidence_needed": f"blinded labels for the {built['clips']} clips in labeling/ (one reviewer, about 12-15 minutes)",
        "why": "whether the car left the drivable surface is a visual judgment no telemetry field gives; the replay can't "
               "score misses, false alarms or time to flag without it",
        "next": "python -m repairbench hijacksim evaluator-score --case <case> --labels <labels.csv>"})
    log.event("evaluator_case.opened", clips=built["clips"], development=len(built["split"]["development"]),
              evaluation=len(built["split"]["evaluation"]), replay_identical=built["replay"]["all_identical"])
    return built


def score_case(case_dir: Path, labels_csv: Path, log) -> dict:
    """Seal the labels first, then unblind with the sealed key and apply the sealed rule."""
    from repairbench.seal import is_sealed, load_sealed, seal
    case_dir = Path(case_dir)
    key, _ = load_sealed(case_dir, "clip_key_v1")
    proto, _ = load_sealed(case_dir, "protocol_v1")
    clips = key["clips"]
    labels = read_labels(labels_csv, [c["clip_id"] for c in clips])
    if is_sealed(case_dir, "labels_v1"):
        if load_sealed(case_dir, "labels_v1")[0]["labels"] != labels:
            raise RuntimeError("labels_v1 is already sealed with different labels; a change needs labels_v2 and a reason")
    else:
        seal(case_dir, "labels_v1", "labels", {"labels": labels, "source_file": Path(labels_csv).name})
    ev0 = proto["evaluation"]["current_evaluator"]
    window = EVAL_PARAMS["flag_window_after_onset_s"]
    dev = [c for c in clips if c["split"] == "development"]
    evl = [c for c in clips if c["split"] == "evaluation"]
    dev_cur = evaluate_clips(dev, labels, ev0, window)
    warranted = bool(dev_cur["missed"]) or (dev_cur["median_time_to_flag_s"] or 0) > 1.0
    alt = set_alternative_limit(dev, labels) if warranted else {"limit": None, "why": "not warranted on development clips"}
    ev1 = {**ev0, "off_road_abs_cte": alt["limit"]} if alt.get("limit") else None
    ev_cur = evaluate_clips(evl, labels, ev0, window)
    ev_alt = evaluate_clips(evl, labels, ev1, window) if ev1 else None
    decision, why = decide(dev_cur, ev_cur, ev_alt, len(evl), ev_cur["unclear"])
    result = {"development_current": dev_cur, "change_warranted": warranted, "alternative": alt,
              "evaluation_current": ev_cur, "evaluation_alternative": ev_alt, "decision": decision, "why": why}
    write_json_atomic(case_dir / "score.json", result)
    if not is_sealed(case_dir, "decision_s2"):
        seal(case_dir, "decision_s2", "decision", {"stage": 2, "decision": decision, "why": why,
                                                   "score_sha256": sha256_obj(result)})
    log.event("evaluator_case.scored", decision=decision, why=why)
    return result
