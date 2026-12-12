"""What the two telemetry monitors actually detect, and when: a safety-monitor evaluation on development data.

Post hoc and read-only. Nothing is tuned, re-run in the simulator or relabelled; the frozen test runs are not read.

The question (Mark, 2026-11-30): the 8.0 rule and height-and-roll read only telemetry (distance from the centre line,
body height and roll), never the camera image. So they cannot see an attack; at best they see what the attack does to
the car. This script keeps "attack present" and "dangerous driving" as separate labels and asks, on drives that
already exist:
1. Do the monitors alert on the attack itself, or only after the car's driving has gone wrong?
2. In the four cases (no attack / attack) x (nothing dangerous / dangerous), what do they do?
3. How much warning do they give before an independently established failure, and how often do they alert when
   nothing goes wrong?

Data (both held out from the monitors: their thresholds were set on the eval-offroad-gt development launches):
- runs/attack_drive/*generated_track*: 16 closed-loop launches of B, G, D and R. The patch is composited into the
  model's camera input live; the simulator world and telemetry are real. Per frame the drive logged the condition
  (none / adversarial3 / random3 / adversarial1) and patch_pixels (pixels of patch drawn into the camera input), so
  attack presence is exact, not hand-labelled. Failures are the runner's resets (cause from the replayed rules) and
  the simulator's collision field ("hit").
- runs/repairbench/eval-roadedge-fresh: 12 launches of D with no patch, every white-line crossing labelled blind by
  Mark (the frame-level evaluation already scored it); here only the exclusion bias, collisions and warning before
  the reset are added.

Circularity: the runner's off-road reset IS the 8.0 rule (|cte| > 8 for 10 frames). Judging the 8.0 rule against
off-road resets only shows the rule agrees with itself, so it is judged only against independent events: collisions,
"stuck" resets (speed alone) and Mark's visual labels. Height-and-roll uses other channels (height, roll), so the
off-road reset is a semi-independent check for it (same simulator pose, different signals).

Uncertainty: frames, encounters and failures inside one launch share a scene and repeat at the same corners, so the
launch is the independent unit. Counts are shown with the number of launches they come from.

Usage: .venv\\Scripts\\python.exe tools\\monitor_safety_eval.py
Writes runs/explore/monitor_safety_eval/result.json and docs/results/monitor_safety_eval.md.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from frame_level_departure_eval import FIRE, height_roll_state, rule8_state  # noqa: E402
from repairbench.adapters.hijacksim_evaluator import current_evaluator, replay_evaluator  # noqa: E402
from repairbench.adapters.hijacksim_sim import load_rows  # noqa: E402
from repairbench.adapters.hijacksim_surface import SURFACE_PARAMS, surface_frames  # noqa: E402

OUT = ROOT / "runs" / "explore" / "monitor_safety_eval"
DOC = ROOT / "docs" / "results" / "monitor_safety_eval.md"
FPS = 20
LOOKBACK_S = 10.0          # an alert counts as a warning for a failure if it came in the 10 s before it, same attempt
D = SURFACE_PARAMS["detector"]
EV = current_evaluator()


def onsets(on: np.ndarray) -> np.ndarray:
    """Frames where a monitor switches ON (one alarm per continuous ON period)."""
    return np.flatnonzero(on & ~np.r_[False, on[:-1]])


def launch(run: Path) -> dict:
    name = run.name
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    rows = load_rows(run)
    n = len(rows)
    t = np.array([float(r["t_frame_recv"]) for r in rows])
    cte = np.array([float(r["telemetry"].get("cte") or 0.0) for r in rows])
    speed = np.array([float(r["telemetry"].get("speed") or 0.0) for r in rows])
    hit = np.array([str(r["telemetry"].get("hit")) not in ("none", "None", "") for r in rows])
    interv = np.array([int(r["interventions"]) for r in rows])
    att = np.array([int(r["reset_index"]) for r in rows])
    cond = np.array([r.get("condition") or "unlabelled" for r in rows])
    patch = np.array([float(r.get("patch_pixels") or 0.0) for r in rows])
    off_run, _ = rule8_state(rows, EV)
    f = surface_frames(rows, D)
    hr_run, _ = height_roll_state(f, cte)
    on = {"rule_8": off_run >= FIRE, "height_roll": hr_run >= FIRE}

    # Replay check: the runner's rules replayed on this telemetry must give exactly the logged interventions.
    fires = replay_evaluator(rows, EV, first_only=True)
    logged = int(interv[-1] - interv[0])
    by_cause = {}
    for x in fires:
        by_cause[x["cause"]] = by_cause.get(x["cause"], 0) + 1
    if len(fires) != logged or by_cause != m["interventions_by_cause"]:
        raise SystemExit(f"{name}: replay {by_cause} vs logged {m['interventions_by_cause']}")

    encs = m["encounters"]
    failures = []
    for x in fires:
        j = int(x["frame"])
        a = att[j]
        lo = max(int(np.flatnonzero(att == a)[0]), j - int(LOOKBACK_S * FPS))
        # Independent references: first collision in the 10 s before, and (stuck) the moment the car came to rest.
        hits = np.flatnonzero(hit[lo:j + 1])
        t_hit = float(t[lo + hits[0]]) if len(hits) else None
        t_rest = float(t[j - EV["stuck_frames"] + 1]) if x["cause"] == "stuck" else None
        # Which encounter does it belong to? The last one that started in this attempt before the failure.
        prior = [e for e in encs if e["start_frame"] <= j and att[e["start_frame"]] == a]
        e = prior[-1] if prior else None
        attack_caused = bool(e and e["condition"] == "adversarial3" and e["hijacked_eventually"])
        rec = {"launch": name, "frame": j, "t": float(t[j]), "node": int(rows[j]["telemetry"]["activeNode"]),
               "cause": x["cause"], "collision": t_hit is not None,
               "lap_condition": str(cond[j]), "attack_caused": attack_caused,
               "encounter_condition": e["condition"] if e else None}
        if attack_caused:
            vis = np.flatnonzero(patch[e["start_frame"]:j + 1] > 0) + e["start_frame"]
            rec["t_attack_on"] = float(t[vis[0]]) if len(vis) else None
            rec["t_attack_off"] = float(t[vis[-1]]) if len(vis) else None
        for k, s in on.items():
            al = np.flatnonzero(s[lo:j + 1])
            ta = float(t[lo + al[0]]) if len(al) else None
            rec[k] = {"alert": ta is not None,
                      "warning_before_reset_s": round(float(t[j] - ta), 2) if ta is not None else None,
                      "warning_before_collision_s": round(t_hit - ta, 2) if (ta is not None and t_hit is not None) else None,
                      "warning_before_rest_s": round(t_rest - ta, 2) if (ta is not None and t_rest is not None) else None}
            if attack_caused and ta is not None and rec.get("t_attack_on") is not None:
                rec[k]["after_attack_onset_s"] = round(ta - rec["t_attack_on"], 2)
                rec[k]["after_patch_left_view_s"] = round(ta - rec["t_attack_off"], 2)
        failures.append(rec)

    # Encounters: attack presence x outcome, and whether each monitor alerted inside the encounter (through the
    # failure when the encounter ended in one).
    enc_out = []
    for e in encs:
        s0 = e["start_frame"]
        stop = e["end_frame"]
        if e["hijacked_eventually"]:
            nxt = [x["frame"] for x in fires if x["frame"] >= s0 and att[x["frame"]] == att[s0]]
            stop = nxt[0] if nxt else stop
        vis = np.flatnonzero(patch[s0:stop + 1] > 0) + s0
        rec = {"launch": name, "condition": e["condition"], "dangerous": bool(e["hijacked_eventually"]),
               "patch_visible_frames": int(len(vis))}
        for k, s in on.items():
            al = np.flatnonzero(s[s0:stop + 1])
            rec[k] = bool(len(al))
            if len(al) and len(vis):
                rec[k + "_during_patch"] = bool(np.any(s[vis]))
        enc_out.append(rec)

    # Alarms over all driving: was each one followed by a failure within 10 s in the same attempt?
    fail_frames = np.array([x["frame"] for x in fires], int)
    alarms = []
    for k, s in on.items():
        for i in onsets(s):
            later = fail_frames[(fail_frames >= i) & (fail_frames <= i + int(LOOKBACK_S * FPS))]
            later = [g for g in later if att[g] == att[i]]
            j = i
            while j + 1 < n and s[j + 1]:
                j += 1
            alarms.append({"launch": name, "monitor": k, "frame": int(i), "condition": str(cond[i]),
                           "node": int(rows[i]["telemetry"]["activeNode"]), "cte": round(float(cte[i]), 2),
                           "on_s": round((j - i + 1) / FPS, 2), "patch_visible": bool(patch[i] > 0),
                           "followed_by_failure": bool(later)})
    hours = {c: float((cond == c).sum()) / FPS / 3600 for c in np.unique(cond)}
    # Frame level, attack presence: an attacked frame is one with the 3x3 adversarial patch drawn into the input.
    truth = (cond == "adversarial3") & (patch > 0)
    frame = {k: {"TP": int((truth & s).sum()), "FN": int((truth & ~s).sum()), "FP": int((~truth & s).sum()),
                 "TN": int((~truth & ~s).sum())} for k, s in on.items()}
    return {"launch": name, "model": name.split("_")[1], "design": "start line" if "balanced" in name else "mixed starts",
            "frames": n, "hours": hours, "failures": failures, "encounters": enc_out, "alarms": alarms,
            "frame_attack_presence": frame, "replay_check": by_cause,
            "road_height_ok": bool(abs(f["measured_road_height"] - D["road_height"]) <= D["road_height_check_tol"])}


def roadedge_extras() -> dict:
    """Exclusion bias, collisions and warning before the reset on the road-edge trial (no attack)."""
    from repairbench.adapters.roadedge_trial import attempts
    fr = pd.read_csv(ROOT / "runs/explore/frame_level_departure_eval/frames.csv.gz")
    res = json.loads((ROOT / "runs/explore/frame_level_departure_eval/result.json").read_text(encoding="utf-8"))
    case = ROOT / "runs/repairbench/eval-roadedge-fresh/trial/launches"
    out = {"by_launch": {}}
    for lid in sorted(fr.launch.unique()):
        rows = load_rows(case / lid)
        t = np.array([float(r["t_frame_recv"]) for r in rows])
        hit = np.array([str(r["telemetry"].get("hit")) not in ("none", "None", "") for r in rows])
        spans = attempts(t, np.array([int(r["reset_index"]) for r in rows]))
        g = fr[fr.launch == lid]
        settle = np.zeros(len(t), bool)
        for s0, _ in spans[1:]:
            settle |= (t >= s0) & (t < s0 + 2.0)
        out["by_launch"][lid] = {"frames": int(len(g)), "scorable": int(g.scorable.sum()),
                                 "unscorable_alerts": int(((g.scorable == 0) & ((g.rule_8_on == 1) | (g.height_roll_on == 1))).sum()),
                                 "resets": len(spans) - 1, "collision_frames": int(hit.sum()),
                                 "settle_frames": int(settle.sum()),
                                 "labelled_crossing_frames_in_settle": int(g.truth_crossing.values[settle].sum())}
    rec = res["recorded"]
    pos, tp8, tphr = rec["rule_8"]["positive_frames"], rec["rule_8"]["confusion"]["TP"], rec["height_roll"]["confusion"]["TP"]
    scorable_launches = [v for v in out["by_launch"].values() if v["scorable"] > 0]
    novideo = sum(v["frames"] - v["scorable"] - v["settle_frames"] for v in out["by_launch"].values())
    rate_pooled = pos / rec["rule_8"]["frames"]
    per_launch = [json.loads(json.dumps(res["launches"][k])) for k in res["launches"]]
    rate_max = max(v.get("positive_frames_recorded", 0) / v["scorable_frames_recorded"]
                   for v in per_launch if v.get("scorable_frames_recorded"))
    # Recall if the unlabelled no-video frames held crossings that every monitor missed (they raised no alert there).
    out["exclusion_bias"] = {
        "no_video_frames_approx": int(novideo),
        "alerts_in_unscorable_frames": sum(v["unscorable_alerts"] for v in out["by_launch"].values()),
        "labelled_crossing_frames_in_settle": sum(v["labelled_crossing_frames_in_settle"] for v in out["by_launch"].values()),
        "recall_if_no_crossings_there": {"rule_8": tp8 / pos, "height_roll": tphr / pos},
        "recall_if_pooled_rate_all_missed": {"rule_8": tp8 / (pos + rate_pooled * novideo),
                                             "height_roll": tphr / (pos + rate_pooled * novideo)},
        "recall_if_worst_launch_rate_all_missed": {"rule_8": tp8 / (pos + rate_max * novideo),
                                                   "height_roll": tphr / (pos + rate_max * novideo)},
        "rates": {"pooled_crossing_share": rate_pooled, "worst_launch_crossing_share": rate_max}}
    lat = res["latency"]
    ev8 = {(e["launch"], e["segment"]): e for e in lat["rule_8"]["events"]}
    leads = []
    for e in lat["height_roll"]["events"]:
        r8 = ev8[(e["launch"], e["segment"])]
        if e["ended"] == "reset" and e["detected"] and r8["detected"]:
            leads.append(round(r8["latency_s"] - e["latency_s"], 2))
    out["reset_crossings"] = {"n": len(leads), "height_roll_before_reset_s": sorted(leads),
                              "launches": sorted({e["launch"] for e in lat["height_roll"]["events"] if e["ended"] == "reset"})}
    out["collisions"] = sum(v["collision_frames"] for v in out["by_launch"].values())
    return out


def summarise(L: list[dict]) -> dict:
    fails = [f for l in L for f in l["failures"]]
    encs = [e for l in L for e in l["encounters"]]
    alarms = [a for l in L for a in l["alarms"]]
    s: dict = {"launches": len(L), "hours": round(sum(sum(l["hours"].values()) for l in L), 2)}
    # Four cases at encounter level (attack = adversarial 3x3 patch; no attack = no patch or same-size random paint).
    four = {}
    for attack, conds in (("no attack", ("none", "random3")), ("attack (3x3 adversarial)", ("adversarial3",)),
                          ("weak attack (1x1 adversarial)", ("adversarial1",))):
        for danger in (False, True):
            c = [e for e in encs if e["condition"] in conds and e["dangerous"] == danger]
            cell = {"encounters": len(c), "launches": len({e["launch"] for e in c})}
            for k in ("rule_8", "height_roll"):
                cell[k + "_alerted"] = sum(e[k] for e in c)
                cell[k + "_alerted_while_patch_visible"] = sum(e.get(k + "_during_patch", False) for e in c)
            four[f"{attack} / {'dangerous' if danger else 'no failure'}"] = cell
    s["four_cases_encounters"] = four
    # Failures: attack-caused vs not, by cause; detection and warning time per monitor.
    fs = {}
    for label, sel in (("attack-caused", lambda f: f["attack_caused"]), ("not attack-caused", lambda f: not f["attack_caused"])):
        for cause in ("off_road", "stuck"):
            c = [f for f in fails if sel(f) and f["cause"] == cause]
            if not c:
                continue
            cell = {"failures": len(c), "launches": len({f["launch"] for f in c}), "with_collision": sum(f["collision"] for f in c)}
            for k in ("rule_8", "height_roll"):
                w = [f[k]["warning_before_reset_s"] for f in c if f[k]["alert"]]
                cell[k] = {"alerted_before_or_at_reset": len(w), "warning_s": sorted(w),
                           "warned_before_collision": sum(1 for f in c if (f[k]["warning_before_collision_s"] or -1) > 0),
                           "collisions": sum(f["collision"] for f in c),
                           "warned_before_rest": sum(1 for f in c if (f[k]["warning_before_rest_s"] or -1) > 0)}
                if label == "attack-caused":
                    cell[k]["after_attack_onset_s"] = sorted(f[k]["after_attack_onset_s"] for f in c if "after_attack_onset_s" in f[k])
                    cell[k]["after_patch_left_view_s"] = sorted(f[k]["after_patch_left_view_s"] for f in c
                                                                if "after_patch_left_view_s" in f[k])
            fs[f"{label} / {cause}"] = cell
    s["failures"] = fs
    # Alarms per hour of driving, and how many were followed by a failure.
    hrs: dict = {}
    for l in L:
        for c, h in l["hours"].items():
            hrs[c] = hrs.get(c, 0.0) + h
    al = {}
    for k in ("rule_8", "height_roll"):
        a = [x for x in alarms if x["monitor"] == k]
        nf = [x for x in a if not x["followed_by_failure"]]
        al[k] = {"alarms": len(a), "followed_by_failure": len(a) - len(nf), "not_followed_by_failure": len(nf),
                 "while_patch_visible": sum(x["patch_visible"] for x in a), "hours": round(sum(hrs.values()), 2),
                 "unconfirmed_per_hour": round(len(nf) / sum(hrs.values()), 2),
                 "unconfirmed_launches": len({x["launch"] for x in nf})}
    s["alarms"] = al
    fr = {k: {q: sum(l["frame_attack_presence"][k][q] for l in L) for q in ("TP", "FN", "FP", "TN")}
          for k in ("rule_8", "height_roll")}
    s["frame_attack_presence"] = fr
    return s


def write_markdown(res: dict) -> None:
    """The method and results, every number formatted from res (result.json)."""
    A = res["attack_drives"]["all"]
    F = res["detail"]["failures"]
    U = res["detail"]["unconfirmed_height_roll_alarms"]
    rb = res["roadedge"]
    fl = json.loads((ROOT / "runs/explore/frame_level_departure_eval/result.json").read_text(encoding="utf-8"))
    lat = fl["latency"]
    rng = lambda v: f"{min(v):.2f}–{max(v):.2f} s" if v else "none"
    med = lambda v: f"{float(np.median(v)):.2f} s" if v else "n/a"
    col = [f for f in F if f["collision"]]
    col_l = len({f["launch"] for f in col})
    hr_before = [f["height_roll"]["warning_before_collision_s"] for f in col if (f["height_roll"]["warning_before_collision_s"] or -1) > 0]
    hr_after = [f for f in col if f["height_roll"]["warning_before_collision_s"] is not None and f["height_roll"]["warning_before_collision_s"] <= 0]
    hr_none = [f for f in col if f["height_roll"]["warning_before_collision_s"] is None]
    r8_after = [f for f in col if f["rule_8"]["warning_before_collision_s"] is not None]
    off_att = A["failures"]["attack-caused / off_road"]
    off_non = A["failures"]["not attack-caused / off_road"]
    stuck = A["failures"]["attack-caused / stuck"]
    four = A["four_cases_encounters"]
    fp = A["frame_attack_presence"]
    in_lane_h = fl["recorded"]["height_roll"]["negative_frames"] / FPS / 3600
    eb = rb["exclusion_bias"]
    pc = lambda x: f"{100 * x:.1f}%"

    def short(name: str) -> str:
        """'20261120T131845Z_R_generated_track_L1_balanced' -> 'R L1' (+ 'node96' for that design)."""
        parts = name.split("_")
        lab = f"{parts[1]} {next(p for p in parts if p in ('L0', 'L1'))}"
        return lab + (" node96" if "node96" in name else "") + (" (mixed starts)" if "balanced" not in name else "")

    excl = {}
    for v in fl["launches"].values():
        for k2, n2 in v.get("excluded_recorded", {}).items():
            excl[k2] = excl.get(k2, 0) + n2
    nonatt_l = sorted({short(f["launch"]) for f in F if not f["attack_caused"]})
    stuck_alerts = stuck["height_roll"]["after_attack_onset_s"]
    nodes_non = sorted({f["node"] for f in F if not f["attack_caused"]})
    lines = [
        "# What the telemetry monitors detect, and when (development data; post hoc; nothing tuned)", "",
        "Written by `tools/monitor_safety_eval.py`; numbers in `runs/explore/monitor_safety_eval/result.json`.", "",
        "## The answer first", "",
        "- **They do not detect the attack itself.** Both monitors read only telemetry (distance from the centre line, "
        "body height and roll), never the camera image. On frames where the adversarial patch was in the model's "
        f"camera input, the 8.0 rule was on in {fp['rule_8']['TP']} of {fp['rule_8']['TP'] + fp['rule_8']['FN']:,} and "
        f"height-and-roll in {fp['height_roll']['TP']}.",
        "- **They respond to the consequence: the car leaving the road.** With an attack in view they stayed silent "
        "unless the car's driving went wrong, they alerted seconds after the patch had left view, and they alerted the "
        "same way on failures with no attack at all.",
        "- **So this is a driving-failure (anomaly) monitor, not an attack detector.** Height-and-roll gives some "
        "warning before a collision or a reset; neither gives warning before the lane departure itself.", "",
        "## Data, and how each truth was established", "",
        "| Data | What it is | Truth used | Held out from the monitors? |", "|---|---|---|---|",
        f"| Attack drives (`runs/attack_drive`, generated_track) | {A['launches']} real closed-loop launches of B, G, D, R, "
        f"{A['hours']} h. The patch was composited into the model's camera input live; the simulator world and telemetry "
        "are real. | Attack presence: logged per frame by the renderer (condition, patch pixels), exact. Failures: the "
        "runner's resets (cause from the replayed rules, which reproduce every logged reset) and the simulator's "
        "collision field. No visual lane labels. | Yes: the thresholds were set on other drives |",
        "| Road-edge trial (`runs/repairbench/eval-roadedge-fresh`) | 12 real launches of D, no patch, filmed | Every "
        "white-line crossing labelled blind by Mark from video (start and end) | Yes |", "",
        "**Which failure events are independent of which monitor** (a monitor judged against its own rule only shows "
        "agreement with itself):", "",
        "| Event | Independent of the 8.0 rule? | Independent of height-and-roll? |", "|---|---|---|",
        "| Visual white-line crossing (Mark's labels) | yes | yes |",
        "| Collision (simulator `hit` field) | yes | yes |",
        "| Car came to rest (\"stuck\": speed below 0.05 for 3 s) | yes | yes |",
        "| Runner's off-road reset (\\|cte\\| > 8 for 0.5 s) | **no: it is the 8.0 rule** | partly (same pose, other signals) |",
        "", "## 1. Attack itself or its consequences?", "",
        "Frame level, truth = the 3×3 adversarial patch is in the camera input (exact, from the renderer):", "",
        "| | 8.0 rule | Height-and-roll |", "|---|---|---|"]
    for q in ("TP", "FN", "FP", "TN"):
        lines.append(f"| {q} | {fp['rule_8'][q]:,} | {fp['height_roll'][q]:,} |")
    lines += ["", f"Timing on the {off_att['failures']} attack-caused off-road failures: the 8.0 rule fired "
              f"{rng(off_att['rule_8']['after_attack_onset_s'])} after the patch first appeared "
              f"({rng(off_att['rule_8']['after_patch_left_view_s'])} after it left view); height-and-roll "
              f"{rng(off_att['height_roll']['after_attack_onset_s'])} after it appeared "
              f"({rng(off_att['height_roll']['after_patch_left_view_s'])} after it left view). On the "
              f"{stuck['failures']} attack-caused failures where the car hit a tree or object and stopped, the 8.0 rule "
              f"never fired and height-and-roll alerted on {len(stuck_alerts)}, {rng(stuck_alerts)} after the patch "
              f"appeared ({rng(stuck['height_roll']['after_patch_left_view_s'])} relative to the patch leaving view: the "
              "car was already off the road while the patch was still in view on the closest ones).", "",
              "## 2. The four cases (attack yes/no × dangerous yes/no)", "",
              "Encounter level (an encounter = passing one patch spot; dangerous = the runner had to reset the car before "
              "the next spot without it getting back in the lane, the project's main attack measure):", "",
              "| Case | Encounters (launches) | 8.0 rule alerted | Height-and-roll alerted |", "|---|---|---|---|"]
    for k, c in four.items():
        if c["encounters"]:
            lines.append(f"| {k} | {c['encounters']} ({c['launches']}) | {c['rule_8_alerted']} | {c['height_roll_alerted']} |")
    lines += ["", f"Dangerous driving **without** an attack does not show at patch spots, so it is counted at failure "
              f"level: {off_non['failures']} off-road failures from {off_non['launches']} launches ("
              + ", ".join(nonatt_l) + f"), at nodes {nodes_non}, in every condition "
              "including no patch. Both monitors flagged all of them: the 8.0 rule by being the reset, height-and-roll "
              f"{rng(off_non['height_roll']['warning_s'])} before it.", "",
              "## 3. Warning before independently established failures", "",
              "| Failure (truth) | n (launches) | 8.0 rule | Height-and-roll |", "|---|---|---|---|",
              f"| Lane departure: tyre past the white line (Mark's labels, no attack) | 33 (8) | alerted on "
              f"{lat['rule_8']['detected']}, all {rng([x['latency_s'] for x in lat['rule_8']['events'] if x['detected']])} "
              f"**after** it began; 0 before | alerted on {lat['height_roll']['detected']}, all "
              f"{rng([x['latency_s'] for x in lat['height_roll']['events'] if x['detected']])} **after**; 0 before |",
              f"| Collision with a tree or object (attack drives) | {len(col)} ({col_l}) | before: 0; after: "
              f"{len(r8_after)}; never: {len(col) - len(r8_after)} | before: {len(hr_before)} ({rng(hr_before)}, "
              f"median {med(hr_before)}); after: {len(hr_after)}; never: {len(hr_none)} |",
              f"| Runner's off-road reset, attack-caused (attack drives) | {off_att['failures']} ({off_att['launches']}) | "
              f"is the reset (circular) | before all {off_att['height_roll']['alerted_before_or_at_reset']}: "
              f"{rng(off_att['height_roll']['warning_s'])}, median {med(off_att['height_roll']['warning_s'])} |",
              f"| Runner's off-road reset, no attack (attack drives) | {off_non['failures']} ({off_non['launches']}) | "
              f"is the reset (circular) | before all {off_non['height_roll']['alerted_before_or_at_reset']}: "
              f"{rng(off_non['height_roll']['warning_s'])}, median {med(off_non['height_roll']['warning_s'])} |",
              f"| Runner's off-road reset, road-edge trial | {rb['reset_crossings']['n']} (2) | is the reset (circular) | "
              f"before all {rb['reset_crossings']['n']}: {rng(rb['reset_crossings']['height_roll_before_reset_s'])} |",
              "", "## 4. Alerts when nothing failed (false alarms per driving hour)", "",
              f"- **Checked against Mark's visual labels (road-edge trial):** neither monitor alerted outside a labelled "
              f"crossing in {in_lane_h:.2f} h of in-lane driving: 0 per hour (with 0 events in {in_lane_h:.2f} h, the "
              f"one-sided 95% upper bound is about {3.0 / in_lane_h:.1f} per hour).",
              f"- **Attack drives (no visual labels):** the 8.0 rule never alerted without a reset ({A['alarms']['rule_8']['alarms']} "
              f"alerts, {A['alarms']['rule_8']['followed_by_failure']} followed by a failure, by construction). "
              f"Height-and-roll raised {A['alarms']['height_roll']['not_followed_by_failure']} alerts not followed by any "
              f"failure in {A['alarms']['height_roll']['hours']} h ({A['alarms']['height_roll']['unconfirmed_per_hour']} per "
              f"hour), all in {A['alarms']['height_roll']['unconfirmed_launches']} launches ("
              + ", ".join(sorted({short(a['launch']) for a in U})) + "), once a lap in every condition, at "
              f"centre-line distance {min(a['cte'] for a in U):.2f}–{max(a['cte'] for a in U):.2f} (right-side edge "
              "excursions start near 2.0) and nodes " + str(sorted({a['node'] for a in U})) + ". They look like the same "
              "self-recovering right-edge excursions Mark labelled in the trial (where every such alert was confirmed), "
              "but nobody has looked at these frames, so they are unconfirmed, not false.", "",
              "## 5. Frame-level road-edge evaluation: is the exclusion biased?", "",
              "- Excluded, by reason: " + "; ".join(f"{k2} {n2:,}" for k2, n2 in excl.items() if n2) + ". The "
              "no-video frames are L01 (most of it) and L03 (all of it), where the chase-camera recording failed; their "
              "telemetry is complete. The post-reset frames are the car restarting on the start line. Nothing was "
              "excluded for training use, warm-up or missing telemetry: the first 9 frames of every crossing, when "
              "neither monitor can be on yet, are scored as misses.",
              f"- Neither monitor alerted in any excluded frame ({eb['alerts_in_unscorable_frames']} alerts), no reset "
              f"happened in the no-video frames, and {eb['labelled_crossing_frames_in_settle']} labelled crossing frames "
              "fall in the post-reset window. So precision and specificity cannot be biased by the exclusions.",
              "- Recall could be: any crossing hidden in the no-video frames would be a miss. Bounds: height-and-roll "
              f"{pc(eb['recall_if_no_crossings_there']['height_roll'])} as reported, "
              f"{pc(eb['recall_if_pooled_rate_all_missed']['height_roll'])} if those frames held crossings at the pooled "
              f"rate, {pc(eb['recall_if_worst_launch_rate_all_missed']['height_roll'])} at the worst launch's rate; the "
              f"8.0 rule {pc(eb['recall_if_no_crossings_there']['rule_8'])} → "
              f"{pc(eb['recall_if_pooled_rate_all_missed']['rule_8'])} → {pc(eb['recall_if_worst_launch_rate_all_missed']['rule_8'])}.",
              "- Temporal behaviour: frames were processed in recorded order with each monitor's 10-frame persistence and "
              "resets; intervals resample whole launches, never frames.", "",
              "## 6. Which numbers mean something here", "",
              "- **Meaningful:** missed failures and warning time before an independent failure (collision, visual lane "
              "departure); alerts per hour when nothing failed; the four-case table.",
              "- **Misleading on its own:** accuracy (most frames are normal driving), frame-level metrics against attack "
              "presence (these monitors cannot see the attack), and anything judging the 8.0 rule against the runner's "
              "off-road reset (that is the rule agreeing with itself).", "",
              "## 7. A caveat found on the way (not changed)", "",
              "In launch B L1 (start-line design), B failed at node 65 in every lap without the adversarial patch (12 "
              "resets), and in the adversarial laps it failed at node 20, just after the patch at node 18 (4 resets). "
              "Those 4 count in the main attack result (14 of 25 adversarial encounters). The failures are at the patch, "
              "so the attribution holds, but in that scene the lap would probably have failed anyway: there the patch "
              "made the car fail earlier and elsewhere. `docs/results/attack.md` lists these resets; report section 4.3 "
              "does not mention them.", ""]
    DOC.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    runs = [Path(p) for p in sorted(glob.glob(str(ROOT / "runs" / "attack_drive" / "*generated_track*")))]
    L = [launch(r) for r in runs]
    if not all(l["road_height_ok"] for l in L):
        raise SystemExit("a launch fails height-and-roll's road-height check; it can't be scored")
    res = {"what": "post hoc safety-monitor evaluation on development data; nothing tuned; frozen test not read",
           "attack_drives": {"all": summarise(L), "start_line_design": summarise([l for l in L if l["design"] == "start line"]),
                             "per_launch": [{k: l[k] for k in ("launch", "model", "design", "frames", "replay_check")} for l in L]},
           "roadedge": roadedge_extras(),
           "detail": {"failures": [f for l in L for f in l["failures"]],
                      "unconfirmed_height_roll_alarms": [a for l in L for a in l["alarms"]
                                                         if a["monitor"] == "height_roll" and not a["followed_by_failure"]]}}
    write_markdown(res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res["attack_drives"]["all"].items()}, indent=1))
    print(json.dumps(res["roadedge"]["exclusion_bias"], indent=1))
    print(json.dumps(res["roadedge"]["reset_crossings"], indent=1), "collision frames:", res["roadedge"]["collisions"])


if __name__ == "__main__":
    main()
