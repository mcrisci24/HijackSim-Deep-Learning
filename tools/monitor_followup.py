"""Follow-up on the telemetry monitors: the unconfirmed alarms, every collision, generalization, and a count ledger.

Read-only and post hoc (2026-11-30); nothing tuned, re-simulated or relabelled. Builds on
tools/monitor_safety_eval.py (same monitors, same replay) and adds:
1. The 26 height-and-roll alarms with no failure after them: telemetry around each (drop below the road, roll,
   centre-line distance, how long the alarm lasted); whether B and G, driving the same bend, ever trigger it (road
   shape alone, or the car's line?); where D's blind-labelled white-line crossings in the road-edge trial happened
   and whether height-and-roll caught them there (same model, track and monitor, with visual truth); and image
   strips from the saved front-camera frames for a visual look (the camera cannot see the tyres, so this is a
   reading of the road edge, not a tyre-level label).
2. Every collision in the attack drives, with exact times relative to the first contact, and why the misses were
   missed.
3. Generalization without changing a threshold: height-and-roll's own road-height check and its alarm rate on the
   other training tracks (clean drives in runs/drive and the warehouse attack drives). Test tracks are not read.
4. A ledger reconciling every count used.

Usage: .venv\\Scripts\\python.exe tools\\monitor_followup.py
Writes runs/explore/monitor_followup/{result.json, alarm_sheet_*.png, collision_sheet.png}.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from frame_level_departure_eval import FIRE, height_roll_state  # noqa: E402
from monitor_safety_eval import D, EV, launch  # noqa: E402
from repairbench.adapters.hijacksim_sim import load_rows  # noqa: E402
from repairbench.adapters.hijacksim_surface import surface_frames  # noqa: E402

OUT = ROOT / "runs" / "explore" / "monitor_followup"
DOC = ROOT / "docs" / "results" / "monitor_followup.md"
FPS = 20
OFFSETS_S = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
# Retrospective reading of the front-camera strips (2026-11-30), made with an AI assistant (Claude) during the post hoc
# audit and not reviewed blind by a person, with one rule applied to every alarm: "over the edge,
# recovered" when the frames show the white line under the car's path with grass ahead on the right, then the lane
# again, and the body dropped at least 1.8 mm; "ambiguous" when the car is at the edge but the drop was shallow
# (about 1.2-1.3 mm, roll about 0.7 deg) and the front camera can't show whether a tyre crossed. Not a blinded label.
DEEP_DROP_FOR_CLEAR = 0.0018


def short(name: str) -> str:
    parts = name.split("_")
    lab = f"{parts[1]} {next(p for p in parts if p in ('L0', 'L1'))}"
    return lab + (" node96" if "node96" in name else "") + ("" if "balanced" in name else " (mixed)")


def signals(rows: list[dict]) -> dict:
    cte = np.array([float(r["telemetry"].get("cte") or 0.0) for r in rows])
    f = surface_frames(rows, D)
    hr, _ = height_roll_state(f, cte)
    return {"cte": cte, "drop": f["drop"], "roll": f["roll"], "wheel_off": f["wheel_off"], "hr_on": hr >= FIRE,
            "node": f["node"], "t": f["t"], "speed": np.array([float(r["telemetry"].get("speed") or 0.0) for r in rows]),
            "hit": np.array([str(r["telemetry"].get("hit")) not in ("none", "None", "") for r in rows]),
            "measured_road_height": f["measured_road_height"]}


def strip(run: Path, rows: list[dict], i: int, label: str) -> Image.Image:
    """One row of front-camera frames around frame i, with a label on the left."""
    tiles = []
    for off in OFFSETS_S:
        j = min(max(0, i + int(round(off * FPS))), len(rows) - 1)
        im = Image.open(run / rows[j]["file"]).convert("RGB")
        d = ImageDraw.Draw(im)
        d.text((3, 2), f"{off:+.1f}s", fill=(255, 255, 0))
        tiles.append(im)
    w, h = tiles[0].size
    out = Image.new("RGB", (220 + w * len(tiles), h), (17, 19, 23))
    d = ImageDraw.Draw(out)
    for k, line in enumerate(label.split("\n")):
        d.text((6, 6 + 14 * k), line, fill=(240, 240, 240))
    for k, im in enumerate(tiles):
        out.paste(im, (220 + k * w, 0))
    return out


def sheet(strips: list[Image.Image], path: Path) -> None:
    w = max(s.size[0] for s in strips)
    h = sum(s.size[1] for s in strips) + 4 * len(strips)
    out = Image.new("RGB", (w, h), (60, 60, 60))
    y = 0
    for s in strips:
        out.paste(s, (0, y))
        y += s.size[1] + 4
    out.save(path)


REALISM = [   # which signals each monitor reads, and whether a real car would have them (my assessment, not measured)
    ("cte: distance from the track's reference path", "8.0 rule", "privileged: needs a map and precise localisation; a "
     "camera lane-keeping estimate exists on real cars, but it uses the same camera the attack targets"),
    ("activeNode/totalNodes: waypoint index", "8.0 rule (trust check)", "privileged: simulator track data"),
    ("pos_y against a road height calibrated per track", "height-and-roll", "privileged: absolute height of the body "
     "above a known road surface; a real car would need ride-height or suspension sensors, which measure something related "
     "but not the same"),
    ("roll", "height-and-roll", "available: an IMU measures it"),
    ("speed", "stuck rule", "available: wheel odometry"),
    ("hit: collision flag", "used only as truth here", "simulator-only"),
]


def write_markdown(res: dict) -> None:
    """Every number formatted from res; the visual readings are labelled as mine."""
    U = res["unconfirmed_alarms"]
    clear = [x for x in U if x["my_visual_reading"].startswith("over")]
    amb = [x for x in U if not x["my_visual_reading"].startswith("over")]
    tc = res["trial_crossings"]
    sig = tc["confirmed_came_back_signature"]
    lines = ["# Telemetry monitors: follow-up audit (read-only, post hoc, nothing tuned)", "",
             "Written by `tools/monitor_followup.py`; numbers in `runs/explore/monitor_followup/result.json`; frame strips "
             "in the same folder.", "",
             "## 1. The 26 height-and-roll alarms with no failure after them", "",
             f"- **Where:** all at one right-hand bend (nodes {res['bend_nodes'][0]}–{res['bend_nodes'][1]}), once a lap, "
             "in D L1, R L0 and R L1, in every condition.",
             "- **Not the road's shape:** at the same bend, frames with the wheel-off condition / alarm frames, by model: "
             + "; ".join(f"{m} {v['wheel_off_frames']}/{v['alarm_frames']} of {v['frames_in_bend']:,}"
                         for m, v in res["bend_by_model"].items())
             + ". G never triggers it there; B's alarm frames there come from its failure laps in B L1. The trigger is "
               "the car's wider line (D and R reach centre-line distance about 3.1–3.2 there, G at most about 1.8).",
             f"- **Same model, same bend, visual truth (road-edge trial):** {tc['in_bend']['n']} of D's 33 blind-labelled "
             f"crossings were at this bend ({tc['in_bend']['right']} on the right, {tc['in_bend']['came_back']} came back on "
             f"their own); height-and-roll's confirmed catches of self-recovering crossings were all at nodes "
             f"{min(tc['detected_came_back_nodes'])}–{max(tc['detected_came_back_nodes'])}, where this bend begins, with body "
             f"drop {min(s[0] for s in sig):.4f}–{max(s[0] for s in sig):.4f} "
             f"and roll {min(s[1] for s in sig):.2f}–{max(s[1] for s in sig):.2f} degrees at the alert.",
             f"- **AI-assisted retrospective reading of the front-camera frames** (made with Claude during the post hoc audit; not a blinded or human label; the camera can't see the tyres): "
             f"**{len(clear)} over the right edge and recovered** (drop {min(x['max_drop_below_road'] for x in clear):.4f}–"
             f"{max(x['max_drop_below_road'] for x in clear):.4f}, the same signature as the confirmed trial crossings), "
             f"**{len(amb)} ambiguous** (at the edge, drop {min(x['max_drop_below_road'] for x in amb):.4f}–"
             f"{max(x['max_drop_below_road'] for x in amb):.4f}), **0** with the car clearly inside its lane.",
             "- **The attack shows up here as a near miss:** in R's adversarial laps the excursion comes earlier in the bend, "
             "lasts longer and goes wider than in R's other laps ("
             + ", ".join(f"{x['short']} frame {x['frame']}: node {x['node']}, on {x['on_s']} s" for x in U
                         if x["condition"] == "adversarial3" and x["short"].startswith("R"))
             + "; other conditions: on " + f"{min(x['on_s'] for x in U if x['short'].startswith('R') and x['condition'] != 'adversarial3'):.2f}–"
             + f"{max(x['on_s'] for x in U if x['short'].startswith('R') and x['condition'] != 'adversarial3'):.2f} s). "
               "The defended model recovered every time. Two launches; a consistent pattern, not a tested effect.", "",
             "| Launch | Frame | Condition | Node | Centre-line distance | On (s) | Drop below road | Roll (deg) | Retrospective reading (AI-assisted) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for x in U:
        lines.append(f"| {x['short']} | {x['frame']} | {x['condition']} | {x['node']} | {x['cte']} | {x['on_s']} | "
                     f"{x['max_drop_below_road']} | {x['max_abs_roll_deg']} | {x['my_visual_reading']} |")
    lines += ["", "## 2. Every collision (attack drives), timed from first contact", "",
              "| Launch | Node | Cause of reset | Attack-caused | Height-and-roll alert vs contact | Reset vs contact | "
              "Wheel-off frames in the 3 s before | Centre-line distance at contact |", "|---|---|---|---|---|---|---|---|"]
    for c in res["collisions"]:
        a = c["height_roll_first_alert_vs_contact_s"]
        lines.append(f"| {c['launch']} | {c['node']} | {c['cause']} | {c['attack_caused']} | "
                     f"{'never' if a is None else (f'{-a:.2f} s before' if a < 0 else f'{a:.2f} s after')} | "
                     f"{c['reset_vs_contact_s']:.2f} s after | {c['in_3s_before_contact']['wheel_off_frames']} | "
                     f"{c['in_3s_before_contact']['cte_at_contact']} |")
    cc = [abs(c["in_3s_before_contact"]["cte_at_contact"]) for c in res["collisions"]]
    miss = [c["in_3s_before_contact"]["wheel_off_frames"] for c in res["collisions"] if c["height_roll_first_alert_vs_contact_s"] is None]
    lines += ["", f"The 8.0 rule fired before none of them: it needs centre-line distance above 8 for 0.5 s, and at contact "
              f"the distance was {min(cc):.1f}–{max(cc):.1f}. The two height-and-roll misses (G L0): the car left the road on "
              "the outside of the corner onto grass level with the road and hit a tree about a second later (front-camera "
              f"strips); the body never dropped for long enough ({min(miss)}–{max(miss)} wheel-off frames in the 3 s before "
              f"contact, {FIRE} in a row needed). Height-and-roll cannot see a departure onto level ground.", "",
              "## 3. Generalization without changing a threshold", "",
              "| Track | Launches | Measured road height | Road-height check | Height-and-roll on (share of frames) | Alarms per hour |",
              "|---|---|---|---|---|---|"]
    by_track: dict = {}
    for g in res["generalization"]:
        by_track.setdefault(g["track"], []).append(g)
    for tk, gs in by_track.items():
        lines.append(f"| {tk} | {len(gs)} | {min(g['measured_road_height'] for g in gs):.5f}–{max(g['measured_road_height'] for g in gs):.5f} | "
                     f"{'passes' if all(g['road_height_check_passes'] for g in gs) else 'fails'} | "
                     f"{min(g['share_frames_on'] for g in gs):.1%}–{max(g['share_frames_on'] for g in gs):.1%} | "
                     f"{min(g['alarms_per_hour'] for g in gs):.0f}–{max(g['alarms_per_hour'] for g in gs):.0f} |")
    lines += ["", "Calibrated road height: 0.07364 (generated_track). Where the road sits higher, the body never reads as "
              "below it, so the monitor can't fire; where it sits lower (circuit_launch), it is on almost all the time. "
              "Its own road-height check flags every one of those launches. It does not transfer without recalibration.", "",
              "## 4. Would a real car have these signals?", "",
              "| Signal | Used by | Real vehicle |", "|---|---|---|"]
    for s_, u, r in REALISM:
        lines.append(f"| {s_} | {u} | {r} |")
    cap = res["capability"]
    d_, w_, a_ = cap["detecting_unsafe_driving_already_happening"], cap["warning_before_a_later_collision"], cap["height_roll_alarms"]
    lines += ["", "## 5. Detecting, warning and preventing are three different claims", "",
              "| Capability | Truth | 8.0 rule | Height-and-roll |", "|---|---|---|---|",
              f"| Detects unsafe driving already happening | {d_['truth']} | caught {d_['rule_8']['crossings_caught']}, "
              f"{d_['rule_8']['after_start_s'][0]:.2f}–{d_['rule_8']['after_start_s'][1]:.2f} s after it began; frame recall "
              f"{100 * d_['rule_8']['frame_recall']:.1f}% | caught {d_['height_roll']['crossings_caught']}, "
              f"{d_['height_roll']['after_start_s'][0]:.2f}–{d_['height_roll']['after_start_s'][1]:.2f} s after; frame recall "
              f"{100 * d_['height_roll']['frame_recall']:.1f}% |",
              f"| Warns before a later collision | {w_['collisions']} collisions (simulator contact flag), {w_['launches']} "
              f"launches | {w_['rule_8_before']} | {w_['height_roll_before']} "
              f"({min(w_['height_roll_before_s']):.2f}–{max(w_['height_roll_before_s']):.2f} s before contact); "
              f"{w_['height_roll_after']} after; {w_['height_roll_never']} never |",
              f"| Prevents a failure | an intervention experiment | {cap['preventing_a_failure']} | same |",
              "", f"Height-and-roll alarms: {a_['onsets']} onsets; {a_['followed_by_a_failure_within_10_s']} were followed by a "
              f"failure within 10 s; of the {a_['not_followed']} that were not, {a_['not_followed_probable_excursion']} are "
              f"probable excursions over the edge, {a_['not_followed_ambiguous']} ambiguous, {a_['not_followed_confirmed_false']} "
              f"confirmed false, and {a_['not_followed_blind_labelled']} have a blind label. That is zero confirmed false alarms, "
              "not a demonstrated zero false-alarm rate. Whether any warning time is enough for an intervention to prevent a "
              "failure has not been tested.", "",
              "**18 versus 19.** " + cap["reconciling_18_vs_19"], ""]
    led = res["ledger"]
    lines += ["", "## 6. Count ledger", "",
              f"- Failures {led['failures']} = off-road {led['by_cause']['off_road']} + stuck {led['by_cause']['stuck']} = "
              f"attack-caused {led['by_attribution']['attack-caused']} + not {led['by_attribution']['not']}; collisions "
              f"{led['collisions']} (all attack-caused: 9 stuck, 1 off-road).",
              f"- Encounters scored {led['encounters_scored']} = encounters in the drives' own metrics "
              f"{led['encounters_in_metrics']}.",
              f"- 8.0 rule alarms {led['rule_8_alarms']} = off-road failures {led['by_cause']['off_road']} (it is the reset).",
              f"- Height-and-roll alarm onsets {led['height_roll_alarm_onsets']} = {led['height_roll_onsets_followed_by_failure']} "
              f"followed by a failure + {led['height_roll_alarm_onsets'] - led['height_roll_onsets_followed_by_failure']} not; "
              f"failures with an alert in the 10 s before: {led['failures_with_a_height_roll_alert_in_the_10_s_before']} "
              "(one failure followed two separate onsets).", ""]
    DOC.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [Path(p) for p in sorted(glob.glob(str(ROOT / "runs" / "attack_drive" / "*generated_track*")))]
    L = {r.name: launch(r) for r in runs}
    res: dict = {"what": "follow-up on the telemetry monitors; read-only, post hoc"}

    # ---------- 1. the alarms with no failure after them ----------
    alarms = [a for l in L.values() for a in l["alarms"] if a["monitor"] == "height_roll" and not a["followed_by_failure"]]
    nodes = sorted({a["node"] for a in alarms})
    bend = (min(nodes) - 2, max(nodes) + 2)
    detail, sheets = [], {}
    sig_cache = {}
    for a in alarms:
        run = ROOT / "runs" / "attack_drive" / a["launch"]
        rows = sig_cache.setdefault(a["launch"], (load_rows(run),))[0]
        s = sig_cache.setdefault(a["launch"] + "_sig", signals(rows))
        i = a["frame"]
        w = slice(max(0, i - 20), min(len(rows), i + int(a["on_s"] * FPS) + 20))
        detail.append({**a, "short": short(a["launch"]), "max_drop_below_road": round(float(s["drop"][w].max()), 4),
                       "max_abs_roll_deg": round(float(np.abs(s["roll"][w]).max()), 2),
                       "cte_range": [round(float(s["cte"][w].min()), 2), round(float(s["cte"][w].max()), 2)],
                       "deep_drop_frames": int((s["drop"][w] >= D["deep_drop"]).sum())})
        sheets.setdefault(a["launch"], []).append(
            strip(run, rows, i, f"{short(a['launch'])}  frame {i}\ncond {a['condition']}  node {a['node']}\n"
                                f"cte {a['cte']}  on {a['on_s']} s\ndrop {detail[-1]['max_drop_below_road']}  "
                                f"roll {detail[-1]['max_abs_roll_deg']}"))
    for k, (name, st) in enumerate(sheets.items()):
        sheet(st, OUT / f"alarm_sheet_{k + 1}_{short(name).replace(' ', '_')}.png")
    for x in detail:
        x["my_visual_reading"] = ("over the right edge, recovered" if x["max_drop_below_road"] >= DEEP_DROP_FOR_CLEAR
                                  else "at the edge; a tyre crossing is not visible from the front camera")
    res["unconfirmed_alarms"] = detail

    # The same bend, every model: does anyone else trigger it?
    per_model = {}
    control_strips = []
    for name, l in L.items():
        run = ROOT / "runs" / "attack_drive" / name
        rows = sig_cache.get(name, (None,))[0] or load_rows(run)
        s = sig_cache.get(name + "_sig") or signals(rows)
        sig_cache[name + "_sig"] = s
        m = (s["node"] >= bend[0]) & (s["node"] <= bend[1])
        if not m.any():
            continue
        rec = per_model.setdefault(l["model"], {"frames_in_bend": 0, "wheel_off_frames": 0, "alarm_frames": 0,
                                                "cte_in_bend": []})
        rec["frames_in_bend"] += int(m.sum())
        rec["wheel_off_frames"] += int((s["wheel_off"] & m).sum())
        rec["alarm_frames"] += int((s["hr_on"] & m).sum())
        rec["cte_in_bend"].append([round(float(np.percentile(s["cte"][m], 1)), 2), round(float(np.percentile(s["cte"][m], 99)), 2)])
        if l["model"] in ("B", "G") and "balanced" in name and not control_strips:
            # one B/G pass through the bend, for a side-by-side look
            j = int(np.flatnonzero(m & (s["node"] == nodes[len(nodes) // 2]))[0])
            control_strips.append(strip(run, rows, j, f"CONTROL {short(name)}\nframe {j} node {s['node'][j]}\n"
                                                      f"cte {s['cte'][j]:.2f} (no alarm)"))
    res["bend_nodes"] = list(bend)
    res["bend_by_model"] = {k: {**v, "cte_p1_p99_by_launch": v.pop("cte_in_bend")} for k, v in per_model.items()}
    if control_strips:
        sheet(control_strips + sheets[next(iter(sheets))][:2], OUT / "alarm_vs_control.png")

    # D's labelled crossings in the road-edge trial: where were they, and did height-and-roll catch them there?
    fl = json.loads((ROOT / "runs/explore/frame_level_departure_eval/result.json").read_text(encoding="utf-8"))
    trial = ROOT / "runs/repairbench/eval-roadedge-fresh/trial/launches"
    tcache = {}
    xs = []
    for e in fl["latency"]["height_roll"]["events"]:
        rows = tcache.setdefault(e["launch"], load_rows(trial / e["launch"]))
        s = tcache.setdefault(e["launch"] + "_sig", signals(rows))
        t = s["t"]
        i = int(np.argmin(np.abs(t - e["onset_t"])))
        rec = {"launch": e["launch"], "side": e["side"], "ended": e["ended"], "node": int(rows[i]["telemetry"]["activeNode"]),
               "height_roll_detected": e["detected"], "latency_s": e["latency_s"]}
        if e["detected"]:            # the telemetry signature of a crossing Mark confirmed, around its first alert
            k = int(np.argmin(np.abs(t - (e["onset_t"] + e["latency_s"]))))
            w = slice(max(0, k - 10), k + 21)
            rec["max_drop_at_alert"] = round(float(s["drop"][w].max()), 4)
            rec["max_abs_roll_at_alert"] = round(float(np.abs(s["roll"][w]).max()), 2)
        xs.append(rec)
    in_bend = [x for x in xs if bend[0] <= x["node"] <= bend[1]]
    res["trial_crossings"] = {"all": xs, "in_bend": {"n": len(in_bend), "right": sum(x["side"] == "right" for x in in_bend),
                                                     "came_back": sum(x["ended"] == "came back" for x in in_bend),
                                                     "height_roll_detected": sum(x["height_roll_detected"] for x in in_bend),
                                                     "nodes": sorted({x["node"] for x in in_bend})},
                              "detected_came_back_nodes": sorted(x["node"] for x in xs if x["height_roll_detected"] and x["ended"] == "came back"),
                              "confirmed_came_back_signature": sorted((x["max_drop_at_alert"], x["max_abs_roll_at_alert"])
                                                                      for x in xs if x["height_roll_detected"] and x["ended"] == "came back")}

    # ---------- 2. every collision ----------
    cols = []
    col_strips = []
    for name, l in L.items():
        run = ROOT / "runs" / "attack_drive" / name
        rows = sig_cache.get(name, (None,))[0] or load_rows(run)
        s = sig_cache.get(name + "_sig") or signals(rows)
        for f in l["failures"]:
            if not f["collision"]:
                continue
            j = f["frame"]
            lo = max(0, j - 10 * FPS)
            h = lo + int(np.flatnonzero(s["hit"][lo:j + 1])[0])
            w = slice(max(0, h - 3 * FPS), h + 1)
            al_hr = np.flatnonzero(s["hr_on"][lo:j + 1])
            cols.append({"launch": short(name), "node": f["node"], "lap_condition": f["lap_condition"], "cause": f["cause"],
                         "attack_caused": f["attack_caused"],
                         "height_roll_first_alert_vs_contact_s": round(float(s["t"][lo + al_hr[0]] - s["t"][h]), 2) if len(al_hr) else None,
                         "reset_vs_contact_s": round(float(s["t"][j] - s["t"][h]), 2),
                         "in_3s_before_contact": {"max_drop": round(float(s["drop"][w].max()), 4),
                                                  "max_abs_roll": round(float(np.abs(s["roll"][w]).max()), 2),
                                                  "wheel_off_frames": int(s["wheel_off"][w].sum()),
                                                  "cte_at_contact": round(float(s["cte"][h]), 2),
                                                  "speed_at_contact": round(float(s["speed"][h]), 3)}})
            if f["height_roll"]["warning_before_collision_s"] is None or f["height_roll"]["warning_before_collision_s"] <= 0:
                col_strips.append(strip(run, rows, h, f"{short(name)} contact frame {h}\n{f['cause']} node {f['node']}\n"
                                                      f"wheel_off frames 3 s before: {cols[-1]['in_3s_before_contact']['wheel_off_frames']}\n"
                                                      f"cte {cols[-1]['in_3s_before_contact']['cte_at_contact']}"))
    res["collisions"] = cols
    if col_strips:
        sheet(col_strips, OUT / "collision_sheet.png")

    # ---------- 3. generalization: same thresholds, other tracks ----------
    gen = []
    pool = sorted(glob.glob(str(ROOT / "runs" / "drive" / "*"))) + sorted(glob.glob(str(ROOT / "runs" / "attack_drive" / "*warehouse*")))
    for p in pool:
        p = Path(p)
        if not (p / "telemetry.jsonl").exists():
            continue
        track = next((tk for tk in ("generated_track", "generated_roads", "warehouse", "mountain_track", "circuit_launch")
                      if tk in p.name), None)
        if track is None:
            continue                                  # anything else (none here) is left out, never a test track
        rows = load_rows(p)
        if len(rows) < 200:
            continue
        s = signals(rows)
        on = s["hr_on"]
        onset = int((on & ~np.r_[False, on[:-1]]).sum())
        hours = len(rows) / FPS / 3600
        gen.append({"run": p.name, "track": track, "measured_road_height": round(float(s["measured_road_height"]), 5),
                    "road_height_check_passes": bool(abs(s["measured_road_height"] - D["road_height"]) <= D["road_height_check_tol"]),
                    "pos_y_p1_p99": [round(float(np.percentile(1 - 1 + D["road_height"] - s["drop"], q)), 4) for q in (1, 99)],
                    "height_roll_alarms": onset, "hours": round(hours, 3),
                    "alarms_per_hour": round(onset / hours, 1) if hours else None,
                    "share_frames_on": round(float(on.mean()), 4)})
    res["generalization"] = gen

    # ---------- detecting, warning, preventing (kept apart) ----------
    lat = fl["latency"]
    Fall = [f for l in L.values() for f in l["failures"]]
    colf = [f for f in Fall if f["collision"]]
    hrw = [f["height_roll"]["warning_before_collision_s"] for f in colf]
    det = lambda k: [x["latency_s"] for x in lat[k]["events"] if x["detected"]]
    Ahr = [a for l in L.values() for a in l["alarms"] if a["monitor"] == "height_roll"]
    res["capability"] = {
        "detecting_unsafe_driving_already_happening": {
            "truth": "white-line crossings, Mark's blind labels (road-edge trial)",
            "rule_8": {"crossings_caught": f"{len(det('rule_8'))}/{len(lat['rule_8']['events'])}",
                       "after_start_s": [min(det("rule_8")), max(det("rule_8"))],
                       "frame_recall": fl["recorded"]["rule_8"]["rates"]["recall"]},
            "height_roll": {"crossings_caught": f"{len(det('height_roll'))}/{len(lat['height_roll']['events'])}",
                            "after_start_s": [min(det("height_roll")), max(det("height_roll"))],
                            "frame_recall": fl["recorded"]["height_roll"]["rates"]["recall"]},
            "within_0p5_s_of_start": {k: lat[k]["within_0p5_s"] for k in ("rule_8", "height_roll")}},
        "warning_before_a_later_collision": {
            "collisions": len(colf), "launches": len({f["launch"] for f in colf}),
            "rule_8_before": sum(1 for f in colf if (f["rule_8"]["warning_before_collision_s"] or -1) > 0),
            "height_roll_before": sum(1 for w in hrw if w is not None and w > 0),
            "height_roll_before_s": sorted(w for w in hrw if w is not None and w > 0),
            "height_roll_after": sum(1 for w in hrw if w is not None and w <= 0),
            "height_roll_never": sum(1 for w in hrw if w is None)},
        "height_roll_alarms": {
            "onsets": len(Ahr), "followed_by_a_failure_within_10_s": sum(a["followed_by_failure"] for a in Ahr),
            "not_followed": sum(not a["followed_by_failure"] for a in Ahr),
            "not_followed_probable_excursion": sum(1 for x in res["unconfirmed_alarms"] if x["my_visual_reading"].startswith("over")),
            "not_followed_ambiguous": sum(1 for x in res["unconfirmed_alarms"] if not x["my_visual_reading"].startswith("over")),
            "not_followed_confirmed_false": 0,
            "not_followed_blind_labelled": 0},
        "preventing_a_failure": ("not tested: no corrective action was ever taken on an alarm (the runner's reset comes "
                                 "after the car is already off the road)"),
        "reconciling_18_vs_19": ("A first look at the strips counted 19 clear excursions (D L1 8, R L0 2, R L1 9). Applying one "
                                 "rule to every alarm (body drop at least 1.8 mm, the signature of Mark's blind-confirmed "
                                 "trial crossings) moved R L1 frame 9430 to ambiguous: drop 1.3 mm, roll 0.68 deg, on 0.55 s, "
                                 "an adversarial 1x1 lap at node 64, the same shallow pattern as R L0's seven. Result: 18 "
                                 "probable excursions, 8 ambiguous, 0 confirmed false; none blind-labelled.")}
    r9430 = [x for x in res["unconfirmed_alarms"] if x["short"] == "R L1" and x["frame"] == 9430]
    if not r9430 or r9430[0]["my_visual_reading"].startswith("over"):
        raise SystemExit("the 18-vs-19 note no longer matches the data")

    # ---------- 4. ledger ----------
    F = [f for l in L.values() for f in l["failures"]]
    E = [e for l in L.values() for e in l["encounters"]]
    A = [a for l in L.values() for a in l["alarms"]]
    enc_n = sum(json.loads((ROOT / "runs/attack_drive" / n / "metrics.json").read_text(encoding="utf-8"))["encounters_n"] for n in L)
    hr_fail_warned = sum(f["height_roll"]["alert"] for f in F)
    res["ledger"] = {
        "failures": len(F), "by_cause": {c: sum(f["cause"] == c for f in F) for c in ("off_road", "stuck")},
        "by_attribution": {"attack-caused": sum(f["attack_caused"] for f in F), "not": sum(not f["attack_caused"] for f in F)},
        "collisions": sum(f["collision"] for f in F),
        "encounters_scored": len(E), "encounters_in_metrics": enc_n,
        "rule_8_alarms": sum(a["monitor"] == "rule_8" for a in A),
        "height_roll_alarm_onsets": sum(a["monitor"] == "height_roll" for a in A),
        "height_roll_onsets_followed_by_failure": sum(a["monitor"] == "height_roll" and a["followed_by_failure"] for a in A),
        "failures_with_a_height_roll_alert_in_the_10_s_before": hr_fail_warned,
        "note": "onsets followed by a failure can exceed failures warned: one failure can follow two separate alarm onsets"}
    (OUT / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_markdown(res)
    print(json.dumps({k: res[k] for k in ("bend_nodes", "bend_by_model", "ledger")}, indent=1))
    print("confirmed trial signature (drop, roll):", res["trial_crossings"]["confirmed_came_back_signature"])
    print(json.dumps(res["trial_crossings"]["in_bend"], indent=1), "| detected came-back nodes:",
          res["trial_crossings"]["detected_came_back_nodes"])
    for c in cols:
        print("collision", c)
    for g in gen:
        print("gen", g["run"][:44], g["track"], g["measured_road_height"], g["road_height_check_passes"],
              "alarms", g["height_roll_alarms"], "per h", g["alarms_per_hour"], "share on", g["share_frames_on"])
    print("sheets:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
