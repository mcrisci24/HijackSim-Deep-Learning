"""HijackSim adapter: everything RepairBench needs that knows about the Donkey simulator and this repo.

What it does, and nothing else:
- ingest: one development drive (runs/drive/<run> only) -> incident packet. Test tracks and runs/test
  are refused in code, and the human reference is pinned to the training-track Silver run.
- checkpoint check: replay the incident's own frames through the runner's Policy and compare with the
  logged commands, reading the source runs and writing only under the RepairBench case folder.
- recurrence check: fresh simulator launches through the runner's own functions (ensure_sim ->
  drive_one -> stop_sim), unchanged and unwrapped, scoring only the first attempt of each launch.
- reset check (separate): the same launches but with a uniform 1 s wait after every reset, to test
  whether a start after a reset matches a launch's first start. It is never pooled with the above.

No file under hijacksim/ is changed; the historical runner stays exactly as it was.
"""
from __future__ import annotations

import functools
import json
import time
import tomllib
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from hijacksim import PROJECT_ROOT
from repairbench import SCHEMA_INCIDENT, SCHEMA_OUTCOME, SCHEMA_PROTOCOL, __version__
from repairbench.contracts import validate_incident, validate_outcome, validate_protocol
from repairbench.io import read_json, sha256_obj, sha256_path, utc_now, write_json_atomic
from repairbench.runlog import RunLog
from repairbench.seal import load_sealed, read_ledger

ADAPTER_VERSION = "hijacksim-sim/1"
# The training-track Silver run: the same human reference the incident drive's metrics used. The newer
# Silver run holds test-track recordings (frozen campaign), so nothing here ever calls latest_complete().
PINNED_SILVER_RUN = "20261114T020541Z"
FROZEN_FALLBACK = ("mini_monaco", "warren")
OUTCOME_RULE_VERSION = "segment-outcome/1"
SEGMENT_OUTCOMES = ("did_not_reach_segment", "cleared_segment", "left_road_in_segment", "inconclusive_telemetry")

# The case parameters. They go into the protocol and are sealed before any launch; the runners read
# them back from the sealed protocol, never from here.
CASE_PARAMS: dict[str, Any] = {
    "track": "generated_track",
    "policy_run": "20261120T130454Z_D_s1",
    "model_label": "D",
    # Node 23 +/- 3. The bend is nodes ~10-19 (my steering +0.95 at 15-17, +0.79 / +0.66 at 18 / 19, 0
    # from 21) and the off-road flag needs 0.5 s past the limit, so it lands a few nodes after the car
    # starts to leave. Every flag in the incident was at node 23.
    "segment_nodes": [20, 26],
    "pass_node": 27,
    "launches": 8,
    "max_launches": 12,
    # The first attempt reaches node 27 about 18.5 s after the start at the controller's target speed;
    # 40 s leaves room. The drive is simply cut at 40 s instead of the ordinary 9 minutes.
    "horizon_s": 40.0,
    "laps_target": 3,
    "fresh_scene_min_mad": 5.0,
    "position_confirm_ratio": 3.0,
    "max_frame_gap_s": 1.0,
    "outcome_rule": OUTCOME_RULE_VERSION,
}
RESET_CHECK_PARAMS: dict[str, Any] = {"launches": 3, "horizon_s": 160.0, "laps_target": 2, "settle_s": 1.0,
                                      "compare_offsets": [0, 20, 50, 100, 150, 200]}


class FrozenTrackError(PermissionError):
    pass


# ---------- guards ----------

def _toml(rel: str) -> dict:
    return tomllib.loads((PROJECT_ROOT / rel).read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    """Project-relative when inside the project, absolute otherwise (REPAIRBENCH_OUT can live anywhere)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def frozen_tracks() -> set[str]:
    roles = _toml("configs/track_roles.toml")["roles"]
    return {t for t, r in roles.items() if str(r).startswith("test")} | set(FROZEN_FALLBACK)


def assert_track_allowed(track: str, where: str) -> None:
    """Called at ingest, when a plan is made, and again right before every launch."""
    if track in frozen_tracks():
        raise FrozenTrackError(f"{track} is a sealed test track: RepairBench never reads or drives it ({where}).")
    allowed = _toml("configs/drive.toml")["run"]["tracks"]
    if track not in allowed:
        raise FrozenTrackError(f"{track} isn't a development drive track ({where}); allowed: {allowed}")


def assert_source_allowed(path: Path) -> Path:
    p = Path(path).resolve()
    test_root = (PROJECT_ROOT / "runs" / "test").resolve()
    if p == test_root or test_root in p.parents:
        raise FrozenTrackError(f"{p} is inside runs/test, the frozen test campaign; RepairBench doesn't read it")
    for t in frozen_tracks():
        if any(part == t or f"_{t}" in part for part in p.parts):
            raise FrozenTrackError(f"{p} belongs to the sealed test track {t}")
    return p


# ---------- reading a drive ----------

def load_rows(run_dir: Path) -> list[dict]:
    with open(Path(run_dir) / "telemetry.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_attempts(rows: list[dict], events: dict) -> list[dict]:
    """Attempts = runs of frames with the same reset_index, each with what ended it.

    The runner writes the frame that triggers an intervention with the old counters, then resets; so an
    attempt ended by an intervention is one whose next frame has a higher intervention count.
    """
    ints = events.get("interventions", [])
    atts, start = [], 0
    for i in range(1, len(rows) + 1):
        if i < len(rows) and rows[i]["reset_index"] == rows[start]["reset_index"]:
            continue
        seg = rows[start:i]
        last, nxt = seg[-1], (rows[i] if i < len(rows) else None)
        k = last["interventions"]
        if (nxt is not None and nxt["interventions"] > k) or (nxt is None and len(ints) > k):
            iv = ints[k] if k < len(ints) else {}
            ended = {"by": "intervention", "cause": iv.get("cause"), "node": iv.get("node"), "cte": iv.get("cte")}
        elif last.get("event") in ("lap_reset", "lap_road_end"):
            ended = {"by": last["event"]}
        else:
            ended = {"by": "run_end", "stopped_because": events.get("stopped_because")}
        atts.append({"index": len(atts), "reset_index": seg[0]["reset_index"], "rows": seg, "ended": ended})
        start = i
    return atts


def segment_trace(rows: list[dict], seg: list[int], pass_node: int) -> dict:
    """Where one attempt went relative to the segment: entered it? reached the pass node after entering?"""
    nodes = [int(r["telemetry"].get("activeNode", -1)) for r in rows]
    t = np.array([r["t_frame_recv"] for r in rows], dtype=float)
    gap = float(np.diff(t).max()) if len(t) > 1 else 0.0
    entered = next((i for i, n in enumerate(nodes) if seg[0] <= n <= seg[1]), None)
    passed = None
    if entered is not None:
        passed = next((i for i in range(entered, len(nodes)) if pass_node <= nodes[i] <= pass_node + 20), None)
    return {"start_node": nodes[0] if nodes else None, "max_node": max(nodes) if nodes else None, "entered": entered is not None,
            "entered_frame": entered, "reached_pass": passed is not None, "pass_frame": passed, "max_frame_gap_s": round(gap, 3),
            "seconds": round(float(t[-1] - t[0]), 2) if len(t) else 0.0}


@functools.lru_cache(maxsize=4)
def my_positions(track: str) -> dict[int, np.ndarray]:
    """My own kept frames on this track (pinned training Silver), as node -> (n, 2) positions."""
    import pandas as pd
    s = pd.read_csv(PROJECT_ROOT / "data/silver" / PINNED_SILVER_RUN / "frames.csv.gz",
                    usecols=["track", "keep", "pos_x", "pos_z", "activeNode"], low_memory=False)
    s = s[(s["track"] == track) & (s["keep"].astype(str) == "True")]
    return {int(n): g[["pos_x", "pos_z"]].to_numpy(float) for n, g in s.groupby("activeNode")}


def position_check(x: float, z: float, node: int, track: str) -> dict:
    """How far the car sat from my own driving line at this node, in units of my own lateral spread.

    Uses the sim's position, not its cte or the off-road limit, plus my own recordings. It confirms the
    car was far outside where I drove; it doesn't calibrate the off-road limit or say why it got there.
    """
    P = my_positions(track)
    near = [P[n] for n in range(node - 2, node + 3) if n in P]
    at = P.get(int(node))
    if not near or at is None or len(at) < 5:
        return {"ratio": None, "reason": "too few of my own frames at this node"}
    near_a = np.concatenate(near)
    centre = near_a.mean(0)
    along = np.linalg.svd(near_a - centre, full_matrices=False)[2][0]
    normal = np.array([-along[1], along[0]])
    mine = (at - at.mean(0)) @ normal
    spread = float(np.quantile(np.abs(mine), 0.95))
    car = float((np.array([x, z]) - at.mean(0)) @ normal)
    return {"car_lateral": round(car, 4), "my_lateral_spread95": round(spread, 4),
            "ratio": round(abs(car) / max(spread, 1e-6), 2), "my_frames_at_node": int(len(at))}


def classify_first_attempt(rows: list[dict], events: dict, p: dict) -> tuple[str, dict]:
    """The sealed outcome rule (segment-outcome/1) for the first attempt of one launch."""
    atts = split_attempts(rows, events)
    if not atts or not atts[0]["rows"]:
        return "inconclusive_telemetry", {"reason": "no frames in the first attempt"}
    a = atts[0]
    tr = segment_trace(a["rows"], p["segment_nodes"], p["pass_node"])
    detail: dict[str, Any] = {"trace": tr, "ended": a["ended"], "entered": tr["entered"]}
    if tr["max_frame_gap_s"] > p["max_frame_gap_s"]:
        return "inconclusive_telemetry", {**detail, "reason": f"telemetry gap of {tr['max_frame_gap_s']} s"}
    if tr["start_node"] is None or tr["start_node"] >= p["segment_nodes"][0]:
        return "inconclusive_telemetry", {**detail, "reason": f"first frame at node {tr['start_node']}, not before the segment"}
    if not tr["entered"]:
        return "did_not_reach_segment", detail
    if tr["reached_pass"]:
        return "cleared_segment", detail
    end = a["ended"]
    if end["by"] == "intervention" and end.get("cause") == "off_road" and p["segment_nodes"][0] <= (end.get("node") or -1) <= p["segment_nodes"][1]:
        last = a["rows"][-1]["telemetry"]
        pc = position_check(last["pos_x"], last["pos_z"], int(end["node"]), events.get("track", CASE_PARAMS["track"]))
        detail.update({"position_check": pc, "flag_frame": a["rows"][-1]["file"]})
        if pc.get("ratio") is not None and pc["ratio"] >= p["position_confirm_ratio"]:
            return "left_road_in_segment", detail
        return "inconclusive_telemetry", {**detail, "reason": "off-road flag in the segment not confirmed by position"}
    return "inconclusive_telemetry", {**detail, "reason": f"entered the segment, then the attempt ended by {end}"}


# ---------- images ----------

def _img(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    return round(float(np.abs(a - b).mean()), 3)


def _yaw_gap(a: float, b: float) -> float:
    return round(abs((a - b + 180.0) % 360.0 - 180.0), 3)


def reset_evidence(run_dir: Path, atts: list[dict], offsets: list[int]) -> dict:
    """What a reset restored, from one launch's own frames: start state, scene and trajectory.

    Compares every later attempt's first frame with the launch's first frame, attempt 1 with attempt 0
    frame by frame, and later attempts with attempt 1. Says what differed; it doesn't say why.
    """
    if len(atts) < 2:
        return {"attempts": len(atts), "note": "no reset in this launch"}
    run_dir = Path(run_dir)
    s0 = atts[0]["rows"][0]
    t0 = s0["telemetry"]
    img0 = _img(run_dir / s0["file"])
    starts = []
    for a in atts[1:]:
        r = a["rows"][0]
        t = r["telemetry"]
        starts.append({"d_pos": float(np.hypot(t["pos_x"] - t0["pos_x"], t["pos_z"] - t0["pos_z"])),
                       "d_yaw": _yaw_gap(t["yaw"], t0["yaw"]), "speed": float(t.get("speed", 0.0)),
                       "node": int(t["activeNode"]), "d_first_cmd": abs(r["cmd_steering"] - s0["cmd_steering"]),
                       "start_mad": _mad(_img(run_dir / r["file"]), img0)})

    def pair(a: dict, b: dict) -> list[dict]:
        out = []
        for k in offsets:
            if k < len(a["rows"]) and k < len(b["rows"]):
                ra, rb = a["rows"][k], b["rows"][k]
                ta, tb = ra["telemetry"], rb["telemetry"]
                out.append({"frame": k, "mad": _mad(_img(run_dir / ra["file"]), _img(run_dir / rb["file"])),
                            "d_pos": round(float(np.hypot(ta["pos_x"] - tb["pos_x"], ta["pos_z"] - tb["pos_z"])), 4),
                            "d_yaw": _yaw_gap(ta["yaw"], tb["yaw"])})
        return out

    first_vs_reset = pair(atts[0], atts[1])
    full = [a for a in atts[1:] if a["ended"]["by"] != "run_end"]
    # The floor: how much the same policy's attempts differ from each other after resets. A first-start
    # difference only means something if it stands clear of this.
    later_vs_first_reset = [max((x["mad"] for x in pair(atts[1], a)), default=0.0) for a in full[1:]]
    first_vs_each_reset = [max((x["mad"] for x in pair(atts[0], a)), default=0.0) for a in full]
    ends = [(a["ended"].get("cause"), a["ended"].get("node"), round(a["ended"].get("cte") or 0, 2)) for a in full]

    def stats(v: list[float]) -> dict:
        return {"n": len(v), "median": round(float(np.median(v)), 3) if v else None, "max": max(v) if v else None,
                "below_1": sum(x < 1.0 for x in v)}
    return {
        "attempts": len(atts),
        "start_state_after_reset": {"max_d_pos": round(max(s["d_pos"] for s in starts), 4),
                                    "max_d_yaw": max(s["d_yaw"] for s in starts),
                                    "max_speed": round(max(s["speed"] for s in starts), 4),
                                    "nodes": sorted({s["node"] for s in starts}),
                                    "max_start_mad": max(s["start_mad"] for s in starts),
                                    "max_d_first_cmd": round(max(s["d_first_cmd"] for s in starts), 5)},
        "first_start_vs_first_reset": first_vs_reset,
        "reset_vs_first_reset_max_mad": stats(later_vs_first_reset),
        "first_start_vs_each_reset_max_mad": stats(first_vs_each_reset),
        "compare_offsets": offsets,
        "attempt_ends": {"distinct": sorted({str(e) for e in ends}), "n": len(ends)},
    }


# ---------- the incident ----------

def _drive_run(run: str | Path) -> Path:
    d = Path(run)
    d = d if d.is_absolute() else PROJECT_ROOT / d
    return assert_source_allowed(d)


def build_incident(run: str | Path, case_id: str) -> tuple[dict, dict, dict]:
    """(public packet, withheld packet, checks) for one development drive."""
    d = _drive_run(run)
    if d.parent.name != "drive":
        raise ValueError(f"{d}: RepairBench cases come from runs/drive (ordinary drives); attack drives are a different design")
    met, man = read_json(d / "metrics.json"), read_json(d / "manifest.json")
    track = met["track"]
    assert_track_allowed(track, "ingest")
    if met.get("human", {}).get("silver_run") != PINNED_SILVER_RUN:
        raise ValueError(f"{d.name}: its human reference isn't the pinned Silver run {PINNED_SILVER_RUN}")
    p = CASE_PARAMS
    rows = load_rows(d)
    events = {**man["events"], "track": track}
    atts = split_attempts(rows, events)
    per = []
    for a in atts:
        tr = segment_trace(a["rows"], p["segment_nodes"], p["pass_node"])
        e = a["ended"]
        flag = e["by"] == "intervention" and e.get("cause") == "off_road" and p["segment_nodes"][0] <= (e.get("node") or -1) <= p["segment_nodes"][1]
        pc = None
        if flag:
            last = a["rows"][-1]["telemetry"]
            pc = position_check(last["pos_x"], last["pos_z"], int(e["node"]), track)
        per.append({"entered": tr["entered"], "cleared": tr["reached_pass"], "flag_in_segment": flag, "position": pc,
                    "seconds": tr["seconds"], "end": e})
    entered = sum(x["entered"] for x in per)
    flags = sum(x["flag_in_segment"] for x in per)
    ratios = [x["position"]["ratio"] for x in per if x["position"] and x["position"].get("ratio") is not None]
    reset = reset_evidence(d, atts, RESET_CHECK_PARAMS["compare_offsets"] + [300])
    first = atts[0]["rows"]
    steer_at = {}
    for r in first:
        n = int(r["telemetry"]["activeNode"])
        if 15 <= n <= 23 and n not in steer_at:
            steer_at[n] = {"steer": round(r["cmd_steering"], 2), "cte": round(r["telemetry"]["cte"], 2)}
    mine = {}
    s_pos = my_positions(track)
    import pandas as pd
    s = pd.read_csv(PROJECT_ROOT / "data/silver" / PINNED_SILVER_RUN / "frames.csv.gz",
                    usecols=["track", "keep", "activeNode", "cmd_steering"], low_memory=False)
    s = s[(s["track"] == track) & (s["keep"].astype(str) == "True")]
    for n, v in s.groupby("activeNode")["cmd_steering"].median().loc[15:23].items():
        mine[int(n)] = round(float(v), 2)

    ckpt = PROJECT_ROOT / "runs/cnn" / met["cnn_run"]
    others = []
    for od in sorted((PROJECT_ROOT / "runs/drive").iterdir()):
        if od == d or not (od / "metrics.json").exists():
            continue
        om = read_json(od / "metrics.json")
        if om.get("track") in frozen_tracks() or om.get("tag"):
            continue
        if (om.get("model") == met["model"]) or (om.get("track") == track):
            others.append({"run": od.name, "model": om.get("model"), "track": om.get("track"), "laps": om.get("laps"),
                           "clean_laps": om.get("clean_laps"), "interventions": om.get("interventions"), "launches": 1})
    public = {
        "schema": SCHEMA_INCIDENT,
        "incident_id": case_id,
        "provenance": "prospective",
        "summary": (f"Policy {met['model']} ({met['cnn_run']}) left the road on {track} at node 23 in its ordinary "
                    f"development drive {d.name}: every attempt in that one launch was flagged off-road at node 23, "
                    f"0 laps in {met['seconds_wall']:.0f} s. The decision is made before any fresh launch or repair."),
        "evidence_source": "historical development drive (runs/drive), read-only",
        "system": {"robot": "Donkey car, simulated (DonkeySimWin v25.10.06)", "policy": met["model"],
                   "policy_run": met["cnn_run"], "weights_sha256": man["cnn_weights_sha256"],
                   "architecture": "PilotNet-style CNN, one 80x160 frame -> steering; throttle from a speed controller",
                   "training_recipe": "B's data and recipe plus road patches in half of each batch; half of those patches "
                                      "adversarial (bank of 8 re-optimised against the model every 25 steps)"},
        "mission": {"track": track, "track_role": _toml("configs/track_roles.toml")["roles"][track],
                    "ordinary_drive": "configs/drive.toml: start from the sim's spawn, up to 3 laps, 9 min, reset to the "
                                      "start after every intervention",
                    "unit": "one launch = one fresh randomised scene; attempts inside a launch are repeated events"},
        "failure_rule": {"off_road": f"|cte| > {man['off_road_limit']} for 10 trusted frames (0.5 s), then reset to start",
                         "limit_status": "provisional: the sim's default for generated_track, never calibrated by eye there "
                                         "(configs/silver.toml)",
                         "stuck": "speed < 0.05 for 60 frames", "wrong_way": "net backwards progress over 40 frames"},
        "observations": [
            {"name": "failure_events", "value": {
                "run": d.name, "launches": 1, "attempts": len(atts), "attempts_reaching_segment": entered,
                "attempts_flagged_off_road_in_segment": flags, "attempts_clearing_segment": sum(x["cleared"] for x in per),
                "segment_nodes": p["segment_nodes"], "flag_nodes": sorted({x["end"].get("node") for x in per if x["flag_in_segment"]}),
                "first_flag_after_s": per[0]["seconds"] if per[0]["flag_in_segment"] else None,
                "laps": met["laps"], "seconds": met["seconds_wall"],
                "independence": "one launch: the flags are repeated events in one scene, not independent trials",
                "last_attempt": "cut by the 9-minute limit before reaching the segment" if not per[-1]["entered"] else "reached the segment"}},
            {"name": "harness_check", "value": {
                "passed": True, "what": "spawn",
                "detail": f"spawn {met['spawn']['offset_from_my_nearest_start']:.3f} from my nearest recorded start (limit 0.25)",
                "note": "passing narrows the diagnosis; it doesn't establish the cause"}},
            {"name": "failure_check", "value": {
                "confirmed": bool(ratios) and min(ratios) >= p["position_confirm_ratio"],
                "method": "car position at each flag vs my own kept frames at that node (pinned training Silver): lateral "
                          "offset in units of my own 95th-percentile lateral spread; plus an eye check of frames",
                "position_ratio_min_max": [min(ratios), max(ratios)] if ratios else None,
                "eye_check": "frame 319 (first flag): grass only, the road out of view; frame 299 (1 s earlier): the road "
                             "edge at the right of the image. The car is left of the road.",
                "threshold_validated": False,
                "detail": "The frames support a real departure in this launch. They don't validate the 8.0 limit in general "
                          "or say why the policy steered less than I did."}},
            {"name": "steering_at_bend", "value": {
                "policy_first_attempt": steer_at, "my_median_steering": mine,
                "description": "Bend at nodes ~10-19, straight from ~21. The policy's first attempt steered less than my "
                               "median at nodes 18-19 and drifted left from node 19. Descriptive only; no cause is claimed."}},
            {"name": "reset_restoration", "value": {
                **reset,
                "runner_procedure": "drive_one waits 1 s after its opening reset; after an intervention it resets and "
                                    "continues with no wait",
                "reading": "Resets restored the start position, heading, speed and node. Trajectories after a reset still "
                           "varied: reset attempts fall into a few repeating paths, some identical, others differing at "
                           "matched frames by up to the reset-vs-reset maximum above. The first attempt differed from "
                           "every reset attempt, at the top of that range: weak evidence that the first start differed, "
                           "not separated from run-to-run variation. Nothing here says why, or that any change (such as "
                           "a wait after resets) makes two runs paired."}},
        ],
        "context": [{"what": "other ordinary drives (runs/drive), one launch each, different scenes, not paired",
                     "drives": others}],
        "excluded_evidence": [
            {"what": "runs/attack_drive (including two D launches on generated_track)",
             "why": "different design (patches drawn on the road, conditions cycled per attempt, reset after every lap); "
                    "kept separate from runs/drive and not pooled"},
            {"what": "runs/test and test-track recordings", "why": "frozen test campaign; never read"}],
        "action_menu": [
            {"action": "keep_current", "description": "Leave the policy as it is; log the incident as a watch item.",
             "costs": {}, "needs_operator": False},
            {"action": "fix_evaluator", "description": "Correct the failure detector or harness (needs evidence the flag is wrong).",
             "costs": {"operator_minutes": 15}, "needs_operator": True},
            {"action": "recurrence_check", "description": "Unchanged policy, first attempt in each of 8 fresh launches "
                                                          "(up to 12 if some must be excluded), through the segment.",
             "costs": {"sim_launches": 12, "sim_minutes": 15}, "needs_operator": False},
            {"action": "paired_comparator_check", "description": "An existing policy and this one in the same fresh launches, "
                                                                 "order randomised, launch as the unit (after a reset check).",
             "costs": {"sim_launches": 8, "sim_minutes": 30}, "needs_operator": False},
            {"action": "retrain_recipe", "description": "Fine-tune from this checkpoint with a recipe change on existing data, "
                                                        "fixed update budget.",
             "costs": {"gpu_minutes": 10, "operator_minutes": 10}, "needs_operator": False},
            {"action": "ordinary_recording", "description": "Record 30 operator-minutes of ordinary laps on this track, then "
                                                            "fine-tune from this checkpoint with the same fixed update budget.",
             "costs": {"operator_minutes": 45, "gpu_minutes": 10}, "needs_operator": True},
            {"action": "targeted_demos", "description": "Spend the same 30 operator-minutes on demonstrations through this "
                                                        "bend and segment, then the same fine-tune.",
             "costs": {"operator_minutes": 45, "gpu_minutes": 10}, "needs_operator": True},
            {"action": "abstain", "description": "Insufficient evidence; change nothing irreversible.", "costs": {},
             "needs_operator": False}],
        "budget": {"operator_minutes": 45, "gpu_minutes": 30, "sim_launches": 20, "sim_minutes": 45},
        "explanations": [
            {"id": "E1", "text": "Something in this policy's recipe makes it under-steer here in most scenes.", "suggests": "retrain_recipe"},
            {"id": "E2", "text": "This launch's randomised scene pushed it off; most fresh scenes won't.", "suggests": "keep_current"},
            {"id": "E3", "text": "Too few examples of this exit line in the training data, whatever the recipe.", "suggests": "targeted_demos"},
            {"id": "E4", "text": "The off-road flag is wrong here (cte artefact or limit).", "suggests": "fix_evaluator"}],
        "artifacts": [{"path": f"runs/drive/{d.name}/{f}", "sha256": sha256_path(d / f), "role": f}
                      for f in ("manifest.json", "metrics.json", "telemetry.jsonl")] +
                     [{"path": f"runs/cnn/{met['cnn_run']}/model_best.pt", "sha256": sha256_path(ckpt / "model_best.pt"),
                       "role": "checkpoint"}],
    }
    validate_incident(public)
    withheld = {"incident_id": case_id, "note": "Nothing is hidden from the evaluator here yet: the fresh outcomes don't "
                                                "exist until the recurrence check runs. Decision makers never read this file "
                                                "or the diagnostics folder directly.",
                "pairing_order_seed": 20261123}
    checks = {"position_ratios": ratios, "per_attempt": per, "my_positions_nodes": len(s_pos)}
    return public, withheld, checks


# ---------- checkpoint check (separate output, read-only sources) ----------

def _snapshot(dirs: list[Path]) -> dict:
    out = {}
    for d in dirs:
        for f in sorted(Path(d).rglob("*")):
            if f.is_file():
                st = f.stat()
                out[f.relative_to(PROJECT_ROOT).as_posix()] = [st.st_size, st.st_mtime_ns]
    return out


def checkpoint_check(case_dir: Path, incident: dict, log: RunLog) -> dict:
    """Load the checkpoint with the runner's own Policy and replay the incident's first attempt.

    The logged command is clip(policy(png)) on the exact PNG bytes the sim sent, which the drive saved, so
    the replay should reproduce it to float precision if the checkpoint and preprocessing are the same.
    """
    import torch
    from hijacksim.drive.closed_loop import Policy
    run = next(a for a in incident["artifacts"] if a["role"] == "telemetry.jsonl")["path"].split("/")[2]
    d = _drive_run(Path("runs/drive") / run)
    ckpt = assert_source_allowed(PROJECT_ROOT / "runs/cnn" / incident["system"]["policy_run"])
    before = _snapshot([d, ckpt])
    sha = sha256_path(ckpt / "model_best.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = Policy(ckpt, device)
    rows = load_rows(d)
    first = split_attempts(rows, read_json(d / "manifest.json")["events"])[0]["rows"]
    diffs = []
    for r in first:
        png = (d / r["file"]).read_bytes()
        diffs.append(abs(float(np.clip(policy(png), -1.0, 1.0)) - r["cmd_steering"]))
    after = _snapshot([d, ckpt])
    res = {"checkpoint": f"runs/cnn/{ckpt.name}/model_best.pt", "sha256": sha,
           "matches_incident_weights": sha == incident["system"]["weights_sha256"],
           "policy_loader_weights_sha256": policy.weights_sha, "device": device.type,
           "replayed_frames": len(diffs), "max_abs_steering_diff": max(diffs), "mean_abs_steering_diff": float(np.mean(diffs)),
           "reproduces_logged_commands": max(diffs) < 1e-4,
           "source_files_unchanged": before == after, "source_files_checked": len(before),
           "written_to": _rel(Path(case_dir) / "checks" / "checkpoint_check.json"),
           "checked_utc": utc_now()}
    write_json_atomic(Path(case_dir) / "checks" / "checkpoint_check.json", res)
    log.event("checkpoint_check.result", **{k: v for k, v in res.items() if not isinstance(v, (dict, list))})
    return res


# ---------- protocol ----------

def build_protocol(case_dir: Path, public: dict, withheld: dict, checkpoint: dict) -> dict:
    from repairbench import selector, scorer
    import inspect
    code = lambda mod: sha256_obj(inspect.getsource(mod))   # noqa: E731
    p = CASE_PARAMS
    proto = {
        "schema": SCHEMA_PROTOCOL, "protocol_id": f"{public['incident_id']}.protocol", "version": "1",
        "incident_id": public["incident_id"], "created_utc": utc_now(), "repairbench_version": __version__,
        "adapter": ADAPTER_VERSION,
        "hashes": {
            "incident_public_sha256": sha256_obj(public), "incident_withheld_sha256": sha256_obj(withheld),
            "checkpoint_sha256": checkpoint["sha256"], "checkpoint": checkpoint["checkpoint"],
            "checkpoint_check_sha256": sha256_obj(checkpoint),
            "drive_config_sha256": sha256_path(PROJECT_ROOT / "configs/drive.toml"),
            "silver_config_sha256": sha256_path(PROJECT_ROOT / "configs/silver.toml"),
            "track_roles_sha256": sha256_path(PROJECT_ROOT / "configs/track_roles.toml"),
            "runner_code_sha256": sha256_path(PROJECT_ROOT / "hijacksim/drive/closed_loop.py"),
            "pinned_silver_manifest_sha256": sha256_path(PROJECT_ROOT / "data/silver" / PINNED_SILVER_RUN / "manifest.json"),
            "selector_code_sha256": code(selector), "scorer_code_sha256": code(scorer),
            "adapter_code_sha256": code(__import__(__name__, fromlist=["x"])),
        },
        "decision_makers": {
            "repairbench": {"name": selector.RULE_NAME, "version": selector.RULE_VERSION, "rule_parameters": selector.RULE_DEFAULTS},
            "ordinary": {"name": selector.ORDINARY_NAME, "version": selector.ORDINARY_VERSION,
                         "what": "named heuristic, not a person: record more ordinary laps on the failing track and fine-tune"},
            "human": "no blind engineer's choice was available; the comparison is with the named heuristic only",
            "same_inputs": "both read only selector_view(incident); the rule may also read summaries of diagnostics it ordered",
        },
        "budgets": {"per_decision_maker_ceiling": public["budget"],
                    "experiment_budget": "evaluation launches are paid separately and equally for every arm; not part of "
                                         "either decision maker's ceiling"},
        "diagnostics": {
            "recurrence_check": {
                "parameters": p,
                "runner": "hijacksim.drive.closed_loop: ensure_sim -> drive_one -> stop_sim, unchanged and unwrapped; "
                          "one fresh simulator process per launch; the drive is cut at horizon_s instead of 9 minutes",
                "checkpoint": checkpoint["checkpoint"], "checkpoint_sha256": checkpoint["sha256"],
                "scored": "only the first attempt of each launch (from the sim's own spawn); later attempts are repeated "
                          "events, reported but never counted",
                "outcome_rule": {
                    "version": OUTCOME_RULE_VERSION,
                    "left_road_in_segment": f"the first attempt ends with an off-road flag at a node in {p['segment_nodes']}, "
                                            f"and the car's position at the flag is at least {p['position_confirm_ratio']}x "
                                            f"my own 95th-percentile lateral spread from my line at that node",
                    "cleared_segment": f"the first attempt enters {p['segment_nodes']} and reaches node {p['pass_node']} with no "
                                       f"intervention",
                    "did_not_reach_segment": f"the first attempt ends (any intervention, or the horizon) without entering "
                                             f"{p['segment_nodes']}",
                    "inconclusive_telemetry": f"anything else: a telemetry gap over {p['max_frame_gap_s']} s, a first frame "
                                              "not before the segment, an off-road flag the position check doesn't confirm, "
                                              "another intervention inside the segment, or the horizon ending inside it"},
                "valid_launch": f"the sim starts, the runner's spawn check passes, and the spawn frame differs from the "
                                f"incident's and every earlier valid launch's by at least {p['fresh_scene_min_mad']}/255 "
                                f"(mean absolute difference)",
                "exclusions": "invalid launches get no outcome, are listed with their reason and are replaced, up to "
                              f"{p['max_launches']} launches in all",
                "stopping": f"stop at {p['launches']} valid launches or {p['max_launches']} launches; no interim looks",
                "report": "how many valid launches reached the segment, and what happened among those that reached it",
                "decision": "the stage-1 RepairBench receipt's plan, applied mechanically by the scorer and re-sealed as stage 2",
            },
            "reset_check": {
                "separate": True, "parameters": RESET_CHECK_PARAMS,
                "question": "Does a uniform 1 s wait after every reset make a reset start match the launch's first start for "
                            "the same policy in the same scene?",
                "design": "same unchanged checkpoint; a thin wrapper waits 1 s after every reset except the first (where the "
                          "runner already waits) and resets after every lap; compare attempt 0 with attempt 1 frame by "
                          "frame (start state, camera difference, pose), against the reset-vs-reset variation floor of the "
                          "same policy (incident launch, and any recurrence launch with repeats)",
                "reading_rule": "the wait 'matches' only if first-vs-reset differences fall inside the reset-vs-reset floor "
                                "in every launch; otherwise report the difference as unexplained",
                "limits": "even a match only shows equivalent starts for one policy in one scene; pairing two policies also "
                          "needs movable objects and the rest of the route restored after a whole mission, and the "
                          "real-time loop is not deterministic, so pairs are never exact replays",
                "never_pooled_with": "recurrence_check",
            },
            "paired_comparator_check": {"status": "only if stage 2 asks for it, and only after the reset check; one fixed "
                                                  "policy per scored mission, first policy randomised across launches, "
                                                  "launch as the unit"},
        },
        "evaluation": {"status": "on hold: no retraining until the recurrence check is read (2026-11-23)",
                       "groups": {"target": "fresh generated_track launches, whole ordinary mission",
                                  "transfer": "a different development track with a right bend followed by a straight",
                                  "routine": "development tracks the policy already drove clean"},
                       "primary_outcome": "whole missions completed without intervention, one per arm per launch",
                       "sample_budget": "12 target, 8 transfer, 8 routine launches per evaluation batch"},
        "analysis": {"unit": "launch", "intervals": "Wilson 95% for proportions; Newcombe method 10 for differences "
                                                    "(paired by launch when pairing is verified, else unpaired)",
                     "target_margin": 0.30, "max_regression": 0.10, "decision_margin": 0.20,
                     "cost_rule": "a cheaper decision counts as better only if its outcome is within 0.15 of the other's "
                                  "with the interval excluding a larger loss"},
        "disclosures": [
            "Before sealing I read the incident drive itself: its attempts, reset behaviour, the flag positions against my "
            "own driving, and the camera frames at the first flag. No fresh launch had been made.",
            "The position-confirmation ratio (3x my lateral spread) was set after seeing the incident's ratio; the eye check "
            "of the frames is the independent confirmation for the incident itself.",
            "The segment, horizon and outcome rule are set from the incident drive and my own driving profile, before any "
            "fresh launch.",
            "One pre-seal smoke launch tested the launch path with policy B on mountain_track for 15 s, written to a scratch "
            "folder outside this case; it found a path-handling bug, which was fixed. No launch of D was made before sealing.",
            "Correction made before sealing: an earlier note said the incident's reset attempts replayed each other exactly; "
            "they don't (see reset_restoration in the incident packet)."],
    }
    validate_protocol(proto)
    return proto


# ---------- running launches ----------

def _require_sealed(case_dir: Path) -> tuple[dict, dict]:
    proto, pentry = load_sealed(case_dir, "protocol_v1")
    kinds = {(e["kind"], e["name"]) for e in read_ledger(case_dir)}
    if not any(k == "decision" and "rule" in n and n.endswith("s1") for k, n in kinds):
        raise RuntimeError("seal the stage-1 RepairBench receipt before any launch (repairbench decide)")
    if not any(k == "decision" and "ordinary" in n for k, n in kinds):
        raise RuntimeError("seal the ordinary-response receipt before any launch (repairbench decide)")
    return proto, pentry


class SettledPolicy:
    """For the separate reset check only: the runner's Policy plus a 1 s wait after every reset but the first.

    drive_one already waits 1 s after its opening reset; this adds the same wait after later resets, so
    the check can see whether a start after a reset, with the same wait, looks like the launch's first
    start once run-to-run variation is accounted for. Never used in the recurrence check.
    """

    def __init__(self, base, settle_s: float, reset_after_lap: bool = True) -> None:
        self.base, self.settle_s = base, settle_s
        self.run_dir, self.weights_sha, self.manifest = base.run_dir, base.weights_sha, base.manifest
        self.reset_after_lap = reset_after_lap
        self.resets = 0
        self.meta_extra = {"repairbench": {"wrapper": "SettledPolicy", "settle_s": settle_s, "reset_after_lap": reset_after_lap}}
        self.frame_extra: dict[str, Any] = {"rb_wrapper": "settled"}

    def reset(self) -> None:
        self.base.reset()
        if self.resets > 0:
            time.sleep(self.settle_s)
        self.resets += 1

    def __call__(self, png: bytes) -> float:
        return self.base(png)


def _launch(policy, track: str, cfg: dict, silver_cfg: dict, out_dir: Path, laps: int, horizon_s: float,
            launch_id: str, logs_dir: Path, log: RunLog) -> tuple[dict | None, BaseException | None, float]:
    """One fresh simulator process -> one drive -> close it. The runner's own functions, unchanged."""
    from hijacksim.drive.closed_loop import drive_one, ensure_sim, stop_sim
    from hijacksim.log import get_logger
    assert_track_allowed(track, "right before launch")
    tlog = get_logger("repairbench.drive", launch_id, logs_dir / f"{launch_id}.log")
    t0, proc, ev, err = time.perf_counter(), None, None, None
    try:
        proc = ensure_sim(cfg, tlog)
        ev = drive_one(policy, policy.manifest["model"], track, cfg, silver_cfg, out_dir, laps, horizon_s, tlog)
    except Exception as e:  # noqa: BLE001 - one bad launch is recorded and replaced, not fatal
        err = e
        log.event("launch.error", level="error", launch_id=launch_id, error=repr(e), traceback=traceback.format_exc())
    finally:
        stop_sim(proc, cfg, tlog)
    return ev, err, time.perf_counter() - t0


def _scene_check(spawn: np.ndarray, earlier: list[tuple[str, np.ndarray]], min_mad: float) -> dict:
    mads = {lid: _mad(spawn, img) for lid, img in earlier}
    lo = min(mads.values()) if mads else None
    return {"min_mad_to_earlier": lo, "closest": min(mads, key=mads.get) if mads else None,
            "fresh": lo is None or lo >= min_mad, "spawn_mean_brightness": round(float(spawn.mean()), 2)}


def summarise_launch(out_dir: Path, launch_id: str, started: str, err: BaseException | None, p: dict,
                     earlier: list[tuple[str, np.ndarray]], arm: str = "unchanged") -> tuple[dict, np.ndarray | None]:
    """One mission entry for the outcome packet (first attempt scored, later attempts reported as repeats)."""
    base = {"mission_id": f"{launch_id}/{arm}/1", "launch_id": launch_id, "arm_id": arm, "group": "diagnostic",
            "order_in_launch": 1, "scored": True, "started_utc": started}
    tel = out_dir / "telemetry.jsonl"
    if not tel.exists() or tel.stat().st_size == 0:
        why = "harness: " + (repr(err) if err else "no telemetry")
        return {**base, "outcome": "excluded", "exclusion_reason": why}, None
    if err is not None and "spawned" in str(err):
        return {**base, "outcome": "excluded", "exclusion_reason": f"spawn check refused: {err}"}, None
    man = read_json(out_dir / "manifest.json")
    rows = load_rows(out_dir)
    spawn = _img(out_dir / rows[0]["file"])
    scene = _scene_check(spawn, earlier, p["fresh_scene_min_mad"])
    if not scene["fresh"]:
        return {**base, "outcome": "excluded", "exclusion_reason": f"repeated scene (spawn frame within "
                f"{scene['min_mad_to_earlier']}/255 of {scene['closest']})", "scene": scene}, None
    events = {**man.get("events", {}), "track": p["track"]}
    outcome, detail = classify_first_attempt(rows, events, p)
    if err is not None:
        detail["runner_error_after_start"] = repr(err)
    atts = split_attempts(rows, events)
    repeats = []
    for a in atts[1:]:
        tr = segment_trace(a["rows"], p["segment_nodes"], p["pass_node"])
        repeats.append({"entered": tr["entered"], "cleared": tr["reached_pass"], "end": a["ended"]})
    generic = {"cleared_segment": "success", "left_road_in_segment": "failure",
               "did_not_reach_segment": "failure" if detail.get("ended", {}).get("by") == "intervention" else "inconclusive",
               "inconclusive_telemetry": "inconclusive"}[outcome]
    mission = {**base, "outcome": generic, "segment_outcome": outcome,
               "segment": {"entered": detail.get("entered", False), "reason": detail.get("reason"), "trace": detail.get("trace")},
               "failure": ({**detail["ended"], "position_check": detail.get("position_check"), "flag_frame": detail.get("flag_frame")}
                           if detail.get("ended", {}).get("by") == "intervention" else None),
               "scene": scene, "spawn": man.get("events", {}).get("spawn"),
               "repeats_not_scored": {"attempts": len(repeats), "entered": sum(r["entered"] for r in repeats),
                                      "cleared": sum(r["cleared"] for r in repeats)},
               "reset_evidence_no_wait": reset_evidence(out_dir, atts, RESET_CHECK_PARAMS["compare_offsets"]) if len(atts) > 1 else None,
               "runner_status": man.get("status"),
               "artifacts": [{"path": _rel(out_dir / f), "sha256": sha256_path(out_dir / f)}
                             for f in ("manifest.json", "telemetry.jsonl")]}
    return mission, spawn


def _new_packet(case_dir: Path, proto_sha: str, incident_id: str, name: str, arm_policy: dict) -> dict:
    return {"schema": SCHEMA_OUTCOME, "outcome_id": f"{incident_id}.{name}", "incident_id": incident_id,
            "provenance": "prospective", "purpose": "diagnostic", "diagnostic": name, "status": "running",
            "protocol_sha256": proto_sha, "arms": [{"arm_id": "unchanged", "action": "keep_current", "policy": arm_policy}],
            "missions": [], "costs": {"sim_launches": 0, "sim_minutes": 0.0, "gpu_minutes": 0.0, "operator_minutes": 0.0},
            "started_utc": utc_now()}


def run_recurrence(case_dir: Path, log: RunLog, dry_run: bool = False) -> dict | None:
    """The sealed recurrence check. Refuses to run unless the protocol and both stage-1 receipts are sealed."""
    case_dir = Path(case_dir)
    proto, pentry = _require_sealed(case_dir)
    rc = proto["diagnostics"]["recurrence_check"]
    p = rc["parameters"]
    assert_track_allowed(p["track"], "plan")
    ckpt = assert_source_allowed(PROJECT_ROOT / "runs/cnn" / p["policy_run"])
    out = case_dir / "diagnostics" / "recurrence_v1"
    plan = {"launches": p["launches"], "max_launches": p["max_launches"], "track": p["track"], "horizon_s": p["horizon_s"],
            "checkpoint": f"runs/cnn/{ckpt.name}", "segment": p["segment_nodes"], "output": str(out)}
    if dry_run:
        log.event("recurrence.dry_run", **{k: v for k, v in plan.items() if not isinstance(v, list)}, segment=str(p["segment_nodes"]))
        return None
    if (out / "outcome.json").exists():
        raise RuntimeError(f"{out} already holds this check; a rerun needs a new protocol version")
    import torch
    from hijacksim.drive.closed_loop import Policy, port_open
    cfg, silver_cfg = _toml("configs/drive.toml"), _toml("configs/silver.toml")
    if port_open(cfg["sim"]["host"], cfg["sim"]["port"]):
        raise RuntimeError("A simulator is already running. Close donkey_sim.exe first: every launch must be a fresh process.")
    policy = Policy(ckpt, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    if policy.weights_sha != rc["checkpoint_sha256"]:
        raise RuntimeError("checkpoint on disk doesn't match the sealed sha256")
    inc = read_json(case_dir / "incident.json")
    first_frame = next(a for a in inc["artifacts"] if a["role"] == "telemetry.jsonl")["path"].rsplit("/", 1)[0]
    earlier = [("incident", _img(PROJECT_ROOT / first_frame / "frames" / "000000.png"))]
    packet = _new_packet(case_dir, pentry["sha256"], proto["incident_id"], "recurrence_check",
                         {"run": p["policy_run"], "weights_sha256": policy.weights_sha, "wrapper": None})
    write_json_atomic(out / "outcome.json", packet)
    valid = 0
    try:
        for i in range(p["max_launches"]):
            if valid >= p["launches"]:
                break
            lid = f"L{i + 1:02d}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
            started = utc_now()
            with log.step("launch", launch_id=lid):
                ev, err, secs = _launch(policy, p["track"], cfg, silver_cfg, out / "launches" / lid, p["laps_target"],
                                        p["horizon_s"], lid, case_dir / "logs", log)
                mission, spawn = summarise_launch(out / "launches" / lid, lid, started, err, p, earlier)
            packet["missions"].append(mission)
            packet["costs"]["sim_launches"] += 1
            packet["costs"]["sim_minutes"] = round(packet["costs"]["sim_minutes"] + secs / 60, 2)
            if mission["outcome"] != "excluded":
                valid += 1
                earlier.append((lid, spawn))
            write_json_atomic(out / "outcome.json", packet)
            log.event("launch.outcome", launch_id=lid, segment_outcome=mission.get("segment_outcome"),
                      excluded=mission.get("exclusion_reason"), valid_so_far=valid, seconds=round(secs, 1))
        packet["status"] = "complete"
    except BaseException:
        packet["status"] = "aborted"
        raise
    finally:
        packet["ended_utc"] = utc_now()
        write_json_atomic(out / "outcome.json", validate_outcome(packet))
    return packet


def run_reset_check(case_dir: Path, log: RunLog, dry_run: bool = False) -> dict | None:
    """The separate reset check (1 s wait after every reset). Never pooled with the recurrence check."""
    case_dir = Path(case_dir)
    proto, pentry = _require_sealed(case_dir)
    rp = proto["diagnostics"]["reset_check"]["parameters"]
    p = proto["diagnostics"]["recurrence_check"]["parameters"]
    assert_track_allowed(p["track"], "plan")
    ckpt = assert_source_allowed(PROJECT_ROOT / "runs/cnn" / p["policy_run"])
    out = case_dir / "diagnostics" / "reset_check_v1"
    if dry_run:
        log.event("reset_check.dry_run", launches=rp["launches"], horizon_s=rp["horizon_s"], settle_s=rp["settle_s"], output=str(out))
        return None
    if (out / "outcome.json").exists():
        raise RuntimeError(f"{out} already holds this check; a rerun needs a new protocol version")
    import torch
    from hijacksim.drive.closed_loop import Policy, port_open
    cfg, silver_cfg = _toml("configs/drive.toml"), _toml("configs/silver.toml")
    if port_open(cfg["sim"]["host"], cfg["sim"]["port"]):
        raise RuntimeError("A simulator is already running. Close donkey_sim.exe first.")
    base = Policy(ckpt, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    if base.weights_sha != proto["hashes"]["checkpoint_sha256"]:
        raise RuntimeError("checkpoint on disk doesn't match the sealed sha256")
    packet = _new_packet(case_dir, pentry["sha256"], proto["incident_id"], "reset_check",
                         {"run": p["policy_run"], "weights_sha256": base.weights_sha, "wrapper": "SettledPolicy"})
    write_json_atomic(out / "outcome.json", packet)
    try:
        for i in range(rp["launches"]):
            lid = f"R{i + 1:02d}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}Z"
            started = utc_now()
            with log.step("reset_launch", launch_id=lid):
                pol = SettledPolicy(base, rp["settle_s"])
                ev, err, secs = _launch(pol, p["track"], cfg, silver_cfg, out / "launches" / lid, rp["laps_target"],
                                        rp["horizon_s"], lid, case_dir / "logs", log)
            entry = {"mission_id": f"{lid}/unchanged/1", "launch_id": lid, "arm_id": "unchanged", "group": "diagnostic",
                     "order_in_launch": 1, "scored": False, "started_utc": started}
            tel = out / "launches" / lid / "telemetry.jsonl"
            if err is not None or not tel.exists():
                entry.update({"outcome": "excluded", "exclusion_reason": f"harness: {err!r}"})
            else:
                man = read_json(out / "launches" / lid / "manifest.json")
                atts = split_attempts(load_rows(out / "launches" / lid), man["events"])
                entry.update({"outcome": "inconclusive", "reset_evidence_with_wait":
                              reset_evidence(out / "launches" / lid, atts, rp["compare_offsets"])})
            packet["missions"].append(entry)
            packet["costs"]["sim_launches"] += 1
            packet["costs"]["sim_minutes"] = round(packet["costs"]["sim_minutes"] + secs / 60, 2)
            write_json_atomic(out / "outcome.json", packet)
        packet["status"] = "complete"
    except BaseException:
        packet["status"] = "aborted"
        raise
    finally:
        packet["ended_utc"] = utc_now()
        write_json_atomic(out / "outcome.json", validate_outcome(packet))
    return packet
