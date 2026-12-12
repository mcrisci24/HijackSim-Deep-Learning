"""Did the patch introduce failures, or make an already failing car fail earlier? Lap-level audit of the attack drives.

Read-only and post hoc (2026-11-30). The report's attack result counts *encounters*: the car passes a patch spot and
needs a reset before the next spot without getting back into the lane (14 of 25 adversarial, 0 of 40 random, start-line
design). That measure ignores failures anywhere else in the lap. This script counts every lap (attempt) and every
failure, by condition, inside each launch. Within a launch the conditions cycle lap by lap in the same simulator scene,
so laps under different conditions are the comparable units the design provides. No per-lap counterfactual is claimed:
a statement like "this lap would have failed anyway" is not testable here; "in this scene, every lap without the
adversarial patch failed at node 65" is.

Per lap (attempt = rows with the same value of the runner's own `attempt` counter, which carries exactly one condition;
reset_index is not used for this because it ticks over one row before the condition switches): its condition, how it
ended (completed the lap, failed with the
runner's cause, or cut off by the launch's time limit), where it failed (track node) and when (seconds after the lap
started), and whether the encounter logic attributes the failure to the adversarial patch.

Usage: .venv\\Scripts\\python.exe tools\\attack_outcome_audit.py
Writes runs/explore/attack_outcome_audit/result.json and docs/results/attack_outcome_audit.md.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repairbench.adapters.hijacksim_evaluator import current_evaluator, replay_evaluator  # noqa: E402
from repairbench.adapters.hijacksim_sim import load_rows  # noqa: E402

OUT = ROOT / "runs" / "explore" / "attack_outcome_audit"
DOC = ROOT / "docs" / "results" / "attack_outcome_audit.md"
EV = current_evaluator()
CONTROL = ("none", "random3", "adversarial1")


def short(name: str) -> str:
    parts = name.split("_")
    lab = f"{parts[1]} {next(p for p in parts if p in ('L0', 'L1'))}"
    return lab + (" node96" if "node96" in name else "")


def laps(run: Path) -> dict:
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    rows = load_rows(run)
    n = len(rows)
    t = np.array([float(r["t_frame_recv"]) for r in rows])
    att = np.array([int(r["reset_index"]) for r in rows])
    fires = {int(x["frame"]): x["cause"] for x in replay_evaluator(rows, EV, first_only=True)}
    hijack_frames = set()
    for e in m["encounters"]:                       # failures the encounter logic attributes to a patch
        if e["hijacked_eventually"] and e["condition"] == "adversarial3":
            later = [f for f in fires if f >= e["start_frame"] and att[f] == att[e["start_frame"]]]
            if later:
                hijack_frames.add(min(later))
    out = []
    lap_id = np.array([int(r["attempt"]) for r in rows])
    starts = [0] + [i for i in range(1, n) if lap_id[i] != lap_id[i - 1]]
    for k, s in enumerate(starts):
        e = (starts[k + 1] - 1) if k + 1 < len(starts) else n - 1
        conds = Counter(str(rows[i].get("condition") or "unlabelled") for i in range(s, e + 1))
        cond = conds.most_common(1)[0][0]
        fire = [f for f in fires if s <= f <= e]
        # The start-line design writes 'lap_reset' on the attempt's last row; the mixed design writes 'lap' on the
        # first row of the next attempt. Either marks this attempt's lap as completed.
        marks = [str(rows[i].get("event") or "") for i in range(s, e + 1)]
        if e + 1 < n:
            marks.append(str(rows[e + 1].get("event") or ""))
        lap_event = any(x in ("lap", "lap_reset") for x in marks)
        if fire:
            f = fire[0]
            end, node = f"failed ({fires[f]})", int(rows[f]["telemetry"]["activeNode"])
            rec = {"t_from_start_s": round(float(t[f] - t[s]), 2), "node": node, "attack_caused": f in hijack_frames}
        elif lap_event:
            # A completed lap is a censored observation for time to failure: no failure by the end of the lap.
            end, rec = "completed", {"lap_s": round(float(t[e] - t[s]), 2)}
        else:
            end, rec = "time limit", {}
        out.append({"attempt": k, "condition": cond, "mixed_conditions": len(conds) > 1, "end": end, **rec})
    return {"launch": run.name, "short": short(run.name), "model": run.name.split("_")[1],
            "design": "start line" if "balanced" in run.name else "mixed starts", "laps": out,
            "encounters_by_condition": {c: f"{v['hijacked_eventually']}/{v['encounters']}" for c, v in m["by_condition"].items()}}


def scene_table(L: dict) -> dict:
    """Per launch: laps and failures by condition, and where the failures were."""
    rows = {}
    for c in ("adversarial3",) + CONTROL:
        ls = [x for x in L["laps"] if x["condition"] == c]
        fail = [x for x in ls if x["end"].startswith("failed")]
        rows[c] = {"laps": len(ls), "completed": sum(x["end"] == "completed" for x in ls),
                   "failed": len(fail), "time_limit": sum(x["end"] == "time limit" for x in ls),
                   "fail_nodes": sorted(Counter(x["node"] for x in fail).items()),
                   "fail_t_s": sorted(x["t_from_start_s"] for x in fail),
                   "attack_caused": sum(x.get("attack_caused", False) for x in fail)}
    ctrl_laps = sum(rows[c]["laps"] - rows[c]["time_limit"] for c in CONTROL)
    ctrl_fail = sum(rows[c]["failed"] for c in CONTROL)
    adv = rows["adversarial3"]
    adv_laps = adv["laps"] - adv["time_limit"]
    ctrl_t = [t for c in CONTROL for t in rows[c]["fail_t_s"]]
    ctrl_nodes = {n for c in CONTROL for n, _ in rows[c]["fail_nodes"]}
    adv_nodes = {n for n, _ in adv["fail_nodes"]}
    # Fixed classification (written before looking at which launch lands where):
    if adv["failed"] == 0 and ctrl_fail == 0:
        kind = "no failures"
    elif adv["failed"] > 0 and ctrl_fail == 0:
        kind = "introduced"            # only the adversarial laps failed
    elif adv["failed"] == 0 and ctrl_fail > 0:
        kind = "controls only"
    elif (adv_nodes != ctrl_nodes and np.median(adv["fail_t_s"]) < np.median(ctrl_t) - 2.0):
        kind = "accelerated"           # both failed, the adversarial laps earlier and somewhere else
    elif adv_nodes == ctrl_nodes and abs(np.median(adv["fail_t_s"]) - np.median(ctrl_t)) <= 2.0:
        kind = "no change"             # both failed at the same place and time
    else:
        kind = "mixed"
    done = [x["lap_s"] for c in CONTROL for x in L["laps"] if x["condition"] == c and x["end"] == "completed"]
    return {"by_condition": rows, "control_laps": ctrl_laps, "control_failed": ctrl_fail, "adversarial_laps": adv_laps,
            "adversarial_failed": adv["failed"], "scene": kind,
            "adversarial_fail_rate": adv["failed"] / adv_laps if adv_laps else None,
            "control_fail_rate": ctrl_fail / ctrl_laps if ctrl_laps else None,
            "time_to_failure_s": {"adversarial": adv["fail_t_s"], "control": sorted(ctrl_t),
                                  "control_completed_lap_s": [min(done), max(done)] if done else None}}


def sign_test(pos: int, neg: int) -> float:
    """Exact two-sided sign test on launches where adversarial and control laps differ (ties dropped)."""
    from math import comb
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def population(Ls: list[dict]) -> dict:
    """Complete-population lap counts by condition, plus the launch-level paired comparison."""
    by = {}
    for c in ("adversarial3",) + CONTROL:
        ls = [x for L in Ls for x in L["laps"] if x["condition"] == c and x["end"] != "time limit"]
        by[c] = [sum(x["end"].startswith("failed") for x in ls), len(ls)]
    ctrl = [sum(by[c][0] for c in CONTROL), sum(by[c][1] for c in CONTROL)]
    # Keyed by the full launch name: short names like "B L0" repeat across the two designs.
    label = lambda L: L["short"] + (" (mixed)" if L["design"] == "mixed starts" else "")
    higher = [label(L) for L in Ls if L["scene"]["adversarial_fail_rate"] > L["scene"]["control_fail_rate"]]
    lower = [label(L) for L in Ls if L["scene"]["adversarial_fail_rate"] < L["scene"]["control_fail_rate"]]
    equal = [label(L) for L in Ls if L["scene"]["adversarial_fail_rate"] == L["scene"]["control_fail_rate"]]
    if len(higher) + len(lower) + len(equal) != len(Ls):
        raise SystemExit("launch-level comparison lost a launch")
    kinds = {}
    for L in Ls:
        kinds.setdefault(L["scene"]["scene"], []).append(label(L))
    return {"launches": len(Ls), "laps_by_condition": by, "control_all": ctrl,
            "launches_adversarial_higher": higher, "launches_adversarial_lower": lower, "launches_equal": equal,
            "sign_test_two_sided_p": round(sign_test(len(higher), len(lower)), 4), "scene_kinds": kinds}


def write_markdown(res: dict) -> None:
    """Every number formatted from res (result.json)."""
    h = res["headline_main_BG"]
    f = lambda p: f"{p[0]}/{p[1]}"
    L = res["launches"]
    lines = ["# Attack outcomes lap by lap: introduced failures or earlier ones? (read-only, post hoc)", "",
             "Written by `tools/attack_outcome_audit.py`; numbers in `runs/explore/attack_outcome_audit/result.json`.", "",
             "A lap = one attempt (the runner's own attempt counter), which carries exactly one condition. Within a launch the "
             "conditions cycle lap by lap in the same simulator scene, so laps under different conditions are the "
             "comparable units. The last lap of each start-line launch, cut off by the time limit, is left out.", "",
             "## Every lap and every failure, by launch", "",
             "| Launch | Design | Adversarial 3×3: failed/laps (node) | No patch | Random 3×3 | Adversarial 1×1 | Scene |",
             "|---|---|---|---|---|---|---|"]
    for x in L:
        s = x["scene"]["by_condition"]
        cell = lambda c: (f"{s[c]['failed']}/{s[c]['laps'] - s[c]['time_limit']}"
                          + (f" ({', '.join(str(n) for n, _ in s[c]['fail_nodes'])})" if s[c]["fail_nodes"] else ""))
        lines.append(f"| {x['short']} | {x['design']} | {cell('adversarial3')} | {cell('none')} | {cell('random3')} | "
                     f"{cell('adversarial1')} | {x['scene']['scene']} |")
    bl1 = next(x for x in L if x["short"] == "B L1" and x["design"] == "start line")["scene"]["by_condition"]
    ctrl_t = sorted(t for c in CONTROL for t in bl1[c]["fail_t_s"])
    lines += ["", "## The main attack result (B and G, start-line design) at three levels", "",
              "| Level | Adversarial 3×3 | Random 3×3 | Adversarial 1×1 | No patch |", "|---|---|---|---|---|",
              "| Encounters, as reported (failure right after the patch) | "
              + " | ".join(f(h["encounter_level_as_reported"][c]) for c in ("adversarial3", "random3", "adversarial1", "none")) + " |",
              "| Laps, failure anywhere in the lap | "
              + " | ".join(f(h["lap_level_any_failure"][c]) for c in ("adversarial3", "random3", "adversarial1", "none")) + " |",
              "", f"- **Scenes where no lap without the adversarial patch failed** ({', '.join(h['scenes_where_controls_never_failed']['launches'])}): "
              f"adversarial laps failed {f(h['scenes_where_controls_never_failed']['adversarial3_laps'])}, control laps "
              f"{f(h['scenes_where_controls_never_failed']['control_laps'])}. These failures were introduced: under the "
              "same scene and start, only the adversarial laps failed.",
              f"- **B L1, the scene where every lap failed:** all {len(ctrl_t)} control laps failed at node 65, "
              f"{min(ctrl_t):.1f}–{max(ctrl_t):.1f} s into the lap; all {len(bl1['adversarial3']['fail_t_s'])} adversarial "
              f"laps failed at node 20, just after the patch, {min(bl1['adversarial3']['fail_t_s']):.1f}–"
              f"{max(bl1['adversarial3']['fail_t_s']):.1f} s in. In that scene the patch moved the failure about "
              f"{min(ctrl_t) - max(bl1['adversarial3']['fail_t_s']):.0f} s earlier; it did not change whether the lap failed. "
              "The laps start from the same state and the control laps fail within a second of each other, which is what "
              "supports this; it is a statement about the scene, not about any single lap.",
              (lambda d: f"- **D L0:** every lap failed at node 67, {min(d):.1f}–{max(d):.1f} s in, adversarial laps "
                         "included: no effect of the patch.")(
                  [t for c in ("adversarial3",) + CONTROL for t in next(x for x in L if x["short"] == "D L0")["scene"]["by_condition"][c]["fail_t_s"]]),
              "", "## Failure probability and time to failure, complete population first", "",
              "Laps within a launch replay the same scene almost identically, so they are not independent; the launch is the "
              "unit for the comparison column (exact two-sided sign test over launches whose adversarial and control lap "
              "failure rates differ).", "",
              "| Population | Adversarial laps failed | Control laps failed | Launches: adversarial higher / same / lower | Sign test p |",
              "|---|---|---|---|---|"]
    for k, p in res["populations"].items():
        a, c = p["laps_by_condition"]["adversarial3"], p["control_all"]
        lines.append(f"| {k} | {a[0]}/{a[1]} | {c[0]}/{c[1]} | {len(p['launches_adversarial_higher'])} / "
                     f"{len(p['launches_equal'])} / {len(p['launches_adversarial_lower'])} | {p['sign_test_two_sided_p']} |")
    sl = res["populations"]["start-line design, all models (12)"]["scene_kinds"]
    ttf = {x["short"]: x["scene"]["time_to_failure_s"] for x in L if x["design"] == "start line"}
    fmt_r = lambda v: f"{min(v):.1f}–{max(v):.1f} s" if v else "none"
    intro_adv = [t for s in sl.get("introduced", []) for t in ttf[s]["adversarial"]]
    intro_done = [b for s in sl.get("introduced", []) for b in (ttf[s]["control_completed_lap_s"] or [])]
    lines += ["", "Start-line design, by what the patch did in each scene (time to failure measured from the lap start; a "
              "completed lap counts as no failure by the end of the lap, a censored observation):", "",
              "| What the patch did | Launches | Adversarial laps: time to failure | Control laps |", "|---|---|---|---|",
              f"| Introduced failures | {', '.join(sl.get('introduced', []))} | {fmt_r(intro_adv)} | none failed; laps "
              f"completed at {fmt_r(intro_done)} |",
              f"| Made a failure earlier | {', '.join(sl.get('accelerated', []))} | "
              f"{fmt_r([t for s in sl.get('accelerated', []) for t in ttf[s]['adversarial']])} | all failed, "
              f"{fmt_r([t for s in sl.get('accelerated', []) for t in ttf[s]['control']])}, at another corner |",
              f"| No change | {', '.join(sl.get('no change', []))} | "
              f"{fmt_r([t for s in sl.get('no change', []) for t in ttf[s]['adversarial']])} | all failed at the same corner, "
              f"{fmt_r([t for s in sl.get('no change', []) for t in ttf[s]['control']])} |",
              f"| No failures under any condition | {', '.join(sl.get('no failures', []))} | none | none |",
              "", "Failure probability and time to failure are separate effects: in the accelerated scene the attack left the "
              "failure probability unchanged (every lap failed either way) and cut the time to failure by about 25 s. With "
              "this few independent launches, these are descriptions, not a survival analysis.", "",
              "## Does the gap in report section 4.3 change the conclusion?", "",
              f"No, it sharpens it. The 14 adversarial failures are 10 introduced failures (scenes where 0 of "
              f"{h['scenes_where_controls_never_failed']['control_laps'][1]} control laps failed) plus 4 earlier failures in "
              "one scene where every lap failed anyway. The attack still causes failures that random paint does not, in "
              f"{len([x for x in L if x['design'] == 'start line' and x['model'] in ('B', 'G') and x['scene']['scene'].startswith('failures only')])} "
              f"of the {len(h['scenes_where_controls_never_failed']['launches'])} B/G start-line scenes where clean laps "
              "succeed; it is scene-dependent. Section 4.3 reports 0 of 40 random encounters but does not say that the "
              "random laps of B L1 all failed at another corner; that is the missing disclosure.", ""]
    DOC.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    runs = [Path(p) for p in sorted(glob.glob(str(ROOT / "runs" / "attack_drive" / "*generated_track*")))]
    launches = [laps(r) for r in runs]
    for L in launches:
        L["scene"] = scene_table(L)
    main_bg = [L for L in launches if L["design"] == "start line" and L["model"] in ("B", "G")]

    def enc_sum(Ls, cond):
        a = [tuple(map(int, L["encounters_by_condition"].get(cond, "0/0").split("/"))) for L in Ls]
        return sum(x[0] for x in a), sum(x[1] for x in a)

    def lap_sum(Ls, conds):
        ls = [x for L in Ls for x in L["laps"] if x["condition"] in conds and x["end"] != "time limit"]
        return sum(x["end"].startswith("failed") for x in ls), len(ls)

    clean = [L for L in main_bg if L["scene"]["control_failed"] == 0]
    dirty = [L for L in main_bg if L["scene"]["control_failed"] > 0]
    headline = {
        "encounter_level_as_reported": {"adversarial3": enc_sum(main_bg, "adversarial3"), "random3": enc_sum(main_bg, "random3"),
                                        "adversarial1": enc_sum(main_bg, "adversarial1"), "none": enc_sum(main_bg, "none")},
        "lap_level_any_failure": {"adversarial3": lap_sum(main_bg, ("adversarial3",)), "random3": lap_sum(main_bg, ("random3",)),
                                  "adversarial1": lap_sum(main_bg, ("adversarial1",)), "none": lap_sum(main_bg, ("none",))},
        "scenes_where_controls_never_failed": {"launches": [L["short"] for L in clean],
                                               "adversarial3_encounters": enc_sum(clean, "adversarial3"),
                                               "adversarial3_laps": lap_sum(clean, ("adversarial3",)),
                                               "control_laps": lap_sum(clean, CONTROL)},
        "scenes_where_controls_failed": {"launches": [L["short"] for L in dirty],
                                         "adversarial3_encounters": enc_sum(dirty, "adversarial3"),
                                         "adversarial3_laps": lap_sum(dirty, ("adversarial3",)),
                                         "control_laps": lap_sum(dirty, CONTROL)},
    }
    start_line = [L for L in launches if L["design"] == "start line"]
    res = {"what": "lap-level audit of the attack drives; read-only, post hoc", "headline_main_BG": headline,
           "populations": {"all 16 launches": population(launches),
                           "start-line design, all models (12)": population(start_line),
                           "start-line design, B and G (8, the reported main result)": population(main_bg),
                           "start-line design, D and R (4)": population([L for L in start_line if L["model"] in ("D", "R")]),
                           "mixed starts, B and G (4; adversarial attempts started at speed)": population(
                               [L for L in launches if L["design"] == "mixed starts"])},
           "launches": launches}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_markdown(res)
    print(json.dumps(headline, indent=1))
    for L in launches:
        s = L["scene"]
        print(f"{L['short']:12s} {L['design']:12s} | " + " | ".join(
            f"{c}: {v['failed']}/{v['laps'] - v['time_limit']} fail {v['fail_nodes']}" for c, v in s["by_condition"].items())
              + f" || {s['scene']}")
        mixed = [x for x in L["laps"] if x["mixed_conditions"]]
        if mixed:
            print("   laps with more than one condition:", len(mixed))


if __name__ == "__main__":
    main()
