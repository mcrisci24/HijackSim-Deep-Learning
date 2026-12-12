"""The road-edge trial: the shadow detector, launch-and-location counting, the sample, scoring and the guards.

Everything here is synthetic and offline. The live parts (simulator, chase-view capture) are checked by the
capture test, not by these tests.
"""
import random
from pathlib import Path

import numpy as np
import pytest

hs = pytest.importorskip("repairbench.adapters.hijacksim_surface")
from repairbench import cli  # noqa: E402

D = hs.SURFACE_PARAMS["detector"]
P = hs.SURFACE_PARAMS
H = D["road_height"]


def _rows(n, y=None, roll=None, node0=0, reset_at=(), t0=1000.0):
    y = y if y is not None else [H] * n
    roll = roll if roll is not None else [0.0] * n
    att, rows = 0, []
    for i in range(n):
        att += int(i in reset_at)
        rows.append({"reset_index": att, "t_frame_recv": t0 + 0.05 * i, "cmd_steering": 0.0,
                     "telemetry": {"pos_y": y[i], "roll": roll[i], "cte": 0.0, "speed": 0.4,
                                   "activeNode": (node0 + i // 10) % 108, "totalNodes": 108}})
    return rows


def test_a_right_side_wheel_drop_is_a_departure_and_fires_after_ten_frames():
    n = 200
    y, roll = [H] * n, [0.0] * n
    for i in range(100, 130):                       # 1.5 s with the right side down
        y[i], roll[i] = H - 0.0015, -1.25
    f = hs.surface_frames(_rows(n, y, roll), D)
    deps = hs.departures(f, D)
    assert [(e["side"], e["kind"], e["onset_frame"]) for e in deps] == [("right", "departure", 100)]
    fires = hs.shadow_fires(f, D)
    assert fires[0]["frame"] == 109 and fires[0]["t"] - f["t"][100] == pytest.approx(0.45)


def test_level_dips_and_the_pull_away_squat_are_not_departures():
    n = 300
    y, roll = [H] * n, [0.0] * n
    for i in range(13, 36):                         # the squat after the opening reset
        y[i] = H - 0.0024
    for i in range(150, 164):                       # the lap seam: lower but level
        y[i], roll[i] = H - 0.0019, 0.1
    f = hs.surface_frames(_rows(n, y, roll), D)
    assert hs.departures(f, D) == [] and hs.shadow_fires(f, D) == []


def test_fully_off_and_level_still_counts():
    n = 200
    y, roll = [H] * n, [0.0] * n
    for i in range(100, 104):
        y[i], roll[i] = H - 0.0015, 0.7            # left side drops first
    for i in range(104, 150):
        y[i] = H - 0.0038                           # then all four wheels are off, level
    deps = hs.departures(hs.surface_frames(_rows(n, y, roll), D), D)
    assert len(deps) == 1 and deps[0]["side"] == "left" and deps[0]["duration_s"] >= 2.0


def test_repeats_at_one_place_in_one_launch_count_once():
    ev = [{"launch": "D", "side": "left", "node": 22}] * 31 + [
        {"launch": "R", "side": "right", "node": 15}, {"launch": "R", "side": "right", "node": 16},
        {"launch": "L01", "side": "right", "node": 58}, {"launch": "L03", "side": "right", "node": 49}]
    c = hs.by_side_launch_location(ev, 108, 3)
    assert (c["left"]["events"], c["left"]["distinct_launches"], c["left"]["distinct_locations"],
            c["left"]["launch_locations"]) == (31, 1, 1, 1)
    assert (c["right"]["events"], c["right"]["distinct_launches"], c["right"]["distinct_locations"],
            c["right"]["launch_locations"]) == (4, 3, 3, 3)


def test_locations_close_around_the_loop():
    loc = hs.locations([106, 1, 50], 108, 3)
    assert loc[106] == loc[1] != loc[50]


def test_every_fire_sits_inside_its_own_sheet_and_random_sheets_stay_clear():
    fires = [{"detector": "current", "t": 1030.0}, {"detector": "shadow", "t": 1030.4},
             {"detector": "shadow", "t": 1060.0}]
    sheets = hs.plan_sheets("S01", [1000.0, 1200.0], fires, [1100.0], P, random.Random(1))
    fire_sheets = [s for s in sheets if s["kind"] == "fire"]
    for s in fire_sheets:
        assert all(s["panel_t"][0] <= x["t"] <= s["panel_t"][-1] for x in s["fires"])
    assert sum(len(s["fires"]) for s in fire_sheets) == 3
    rand = [s for s in sheets if s["kind"] == "random"]
    assert len(rand) == P["sample"]["random_sheets_per_launch"]
    for s in rand:
        a, b = s["panel_t"][0], s["panel_t"][-1]
        assert all(not (a - 5.0 <= x["t"] <= b + 5.0) for x in fires)
        assert not (a - 2.0 <= 1100.0 <= b)


def _sheet(sid, launch, kind, t0, fires=()):
    return {"sheet_id": sid, "launch": launch, "kind": kind, "fires": list(fires),
            "panel_t": [t0 + 0.25 * k for k in range(16)], "panel_node": [10] * 16}


def _result(labels, sheets, fires):
    return hs.score(sheets, labels, fires, lambda launch, t: 10 if launch != "S04" else 60, 108, P)


def test_misses_false_alarms_and_random_finds():
    sheets = [_sheet("AAAA", "S01", "fire", 1000.0, [{"detector": "current", "t": 1003.0}]),
              _sheet("BBBB", "S02", "fire", 1000.0, [{"detector": "shadow", "t": 1001.0}]),
              _sheet("CCCC", "S03", "random", 1000.0),
              _sheet("DDDD", "S04", "fire", 1000.0, [{"detector": "shadow", "t": 1002.0}])]
    fires = {"S01": [{"detector": "current", "t": 1003.0}, {"detector": "shadow", "t": 1001.5}],
             "S02": [{"detector": "shadow", "t": 1001.0}], "S04": [{"detector": "shadow", "t": 1002.0}]}
    labels = {"AAAA": {"label": "yes", "first_off_panel": 5, "side": "right"},
              "BBBB": {"label": "yes", "first_off_panel": 2, "side": "right"},
              "CCCC": {"label": "yes", "first_off_panel": 8, "side": "left"},
              "DDDD": {"label": "no", "first_off_panel": None, "side": None}}
    r = _result(labels, sheets, fires)
    cur, sh = r["detectors"]["current"], r["detectors"]["shadow"]
    assert r["reference_departures"]["right"]["events"] == 2 and r["departures_found_in_random_footage"] == 1
    assert cur["missed"]["right"]["launch_locations"] == 1 and sh["missed"]["right"]["launch_locations"] == 0
    assert cur["missed"]["left"]["events"] == 1 and sh["missed"]["left"]["events"] == 1   # the random find
    assert sh["false_alarm_sheets"] == ["DDDD"] and cur["false_alarm_sheets"] == []
    assert cur["time_to_flag_s"]["right"]["values"] == [2.0]


def _res(miss_cur, miss_sh, launches=5, fa_cur=0, fa_sh=0, unclear=0, sheets=20, med_cur=1.3, med_sh=0.45):
    side = lambda m, n: {"launch_locations": m, "events": m, "distinct_launches": n, "distinct_locations": n,  # noqa: E731
                         "by_location": {}}
    det = lambda m, fa, med: {"missed": {"left": side(0, 0), "right": side(m, m)}, "false_alarm_sheets": ["x"] * fa,  # noqa: E731
                              "time_to_flag_s": {"left": {"median": None}, "right": {"median": med}}}
    return {"sheets": sheets, "unclear_sheets": unclear,
            "reference_departures": {"left": side(0, 0), "right": side(launches, launches)},
            "detectors": {"current": det(miss_cur, fa_cur, med_cur), "shadow": det(miss_sh, fa_sh, med_sh)}}


def test_decision_rule_branches():
    assert hs.decide(_res(3, 0, launches=3), P)[0] == "collect specific missing evidence"
    assert hs.decide(_res(3, 0, unclear=6), P)[0] == "collect specific missing evidence"
    assert hs.decide(_res(0, 0, med_cur=0.6), P)[0] == "keep the evaluator"
    assert hs.decide(_res(3, 0), P)[0] == "recommend the surface detector"
    assert hs.decide(_res(3, 0, fa_sh=2), P)[0] == "keep the evaluator"
    assert hs.decide(_res(2, 3), P)[0] == "keep the evaluator"


def test_labels_from_excel_in_either_encoding(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_bytes("sheet_id,left_road,first_off_panel,side,notes\r\nAAAA,yes,3,right,panels 3\x965\r\n".encode("latin-1"))
    assert hs.read_labels(p, ["AAAA"], 16)["AAAA"]["side"] == "right"
    p.write_bytes("﻿sheet_id,left_road,first_off_panel,side,notes\nAAAA,no,,,ok\n".encode("utf-8"))
    assert hs.read_labels(p, ["AAAA"], 16)["AAAA"]["label"] == "no"
    p.write_text("sheet_id,left_road,first_off_panel,side,notes\nAAAA,yes,3,,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        hs.read_labels(p, ["AAAA"], 16)                       # a yes needs a side


def test_held_out_launches_are_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(hs, "held_out_launches", lambda: {"L02-held"})
    with pytest.raises(PermissionError):
        hs.assert_not_held_out(tmp_path / "L02-held")


def test_the_input_check_connects_exactly_as_the_runner_does_and_capture_sends_nothing():
    conf = hs.runner_conf({"sim": {"host": "127.0.0.1", "port": 9091, "car_name": "x", "img_enc": "PNG"}})
    assert conf["cam_config"] == {"img_enc": "PNG"} and conf["exe_path"] == "remote"
    assert hs.capture_touches_sim() == []


def test_compare_phases_sees_a_changed_input():
    import io
    from PIL import Image

    def png(v):
        b = io.BytesIO()
        Image.fromarray(np.full((120, 160, 3), v, np.uint8)).save(b, format="PNG")
        return b.getvalue()
    same = [(i, 0.05 * i, png(100), {"speed": 0.0}) for i in range(10)]
    phases = {"off_before": same, "on": same, "off_after": same}
    r = hs.compare_phases(phases, {k: [0.1] * 10 for k in phases})
    assert r["across_max_mad_vs_last_off_frame"]["on"] == 0.0 and r["on_frames_identical_to_an_off_frame"] == 10
    changed = {**phases, "on": [(i, 0.05 * i, png(110), {"speed": 0.0}) for i in range(10)]}
    assert hs.compare_phases(changed, {k: [0.1] * 10 for k in changed})["across_max_mad_vs_last_off_frame"]["on"] == 10.0


def test_motion_onset_skips_the_scene_switch():
    t = np.arange(60) * 0.05
    m = np.full(60, 0.2)
    m[5] = 40.0                                     # the scene loads
    m[30:] = 6.0                                    # the car pulls away
    assert hs.motion_onset(t, m) == pytest.approx(t[30])


def test_launch_dry_run_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("REPAIRBENCH_OUT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["hijacksim", "surface-launches", "--case", "c1", "--dry-run"]) == 0
    assert list(tmp_path.rglob("*")) == []


def test_launches_refuse_without_a_sealed_protocol(tmp_path, monkeypatch):
    monkeypatch.setenv("REPAIRBENCH_OUT", str(tmp_path))
    with pytest.raises(Exception):
        hs.run_launches(tmp_path / "c1", log=None, dry_run=False)


# ---------- capture retry 1 ----------

def test_the_recorder_targets_the_window_and_masks_the_hud():
    src = hs.lavfi_source((123456, "donkey_sim"), "gfxcapture", 20)
    graph = src[-1]
    assert src[:2] == ["-f", "lavfi"] and "gfxcapture=hwnd=123456" in graph and "capture_cursor=0" in graph
    assert "hwdownload" in graph and graph.count("drawbox=") == 2 and "t=fill" in graph
    assert hs.capture_touches_sim() == []


def test_a_frozen_recording_fails_both_liveness_checks():
    assert not hs.transition_check(np.zeros(200))["ok"]
    t = 1000 + 0.05 * np.arange(400)
    speed = np.r_[np.zeros(100), np.full(300, 0.3)]
    assert not hs.moving_check(t, np.zeros(400), t, speed)["ok"]


def test_a_live_recording_passes_and_the_offset_is_measured():
    change = np.full(200, 0.3)
    change[40] = 30.0                                            # the menu-to-track switch
    assert hs.transition_check(change)["ok"]
    t = 1000 + 0.05 * np.arange(400)
    speed = np.r_[np.zeros(100), np.full(300, 0.3)]               # still 5 s, then moving
    rng = np.random.default_rng(0)
    video_change = np.r_[rng.uniform(0.1, 0.3, 102), rng.uniform(3, 6, 298)]   # visible motion 0.1 s later
    assert hs.moving_check(t, video_change, t, speed)["ok"]
    onsets = hs.move_onsets(t, speed)
    assert len(onsets) == 1 and onsets[0] == pytest.approx(t[100])
    assert hs.offset_at(onsets[0], t, video_change)["offset_s"] == pytest.approx(0.1, abs=0.051)


@pytest.mark.parametrize("g", [0.8, -0.8])
def test_the_lateral_controller_holds_a_target_whichever_way_steering_works(g):
    ctl = hs.LateralController(g, 0.3)
    cte, rate, dt = 0.0, 0.0, 0.05
    for target in (1.7, 0.0):
        peak = []
        for _ in range(int(8 / dt)):
            u = ctl.steer(cte, target, 0.3, dt)
            rate += g * u * dt
            cte += rate * dt
            peak.append(cte)
        assert abs(cte - target) < 0.15
        if target > 0:
            assert max(peak) < target + 0.15                       # a near-edge pass mustn't overshoot into the edge
    curved = hs.LateralController(g, 0.3)                          # a bend: a steady push the integral must cancel
    cte, rate = 0.0, 0.0
    for _ in range(int(12 / dt)):
        u = curved.steer(cte, 0.0, 0.3, dt)
        rate += (g * u + 0.15) * dt
        cte += rate * dt
    assert abs(cte) < 0.3


def test_the_pulse_test_recovers_the_steering_response():
    rows, cte, rate, t = [], 0.0, 0.05, 1000.0
    for phase, secs, u in (("straight", 1.5, 0.0), ("pulse_plus", 0.5, 0.3), ("pulse_minus", 0.5, -0.3)):
        for _ in range(int(secs / 0.05)):
            rate += -0.9 * u * 0.05                                 # true g = -0.9
            cte += rate * 0.05
            t += 0.05
            rows.append({"t_frame_recv": t, "phase": phase, "telemetry": {"cte": cte, "speed": 0.3}})
    ident = hs.identify_plant(rows)
    assert ident["ok"] and ident["g"] == pytest.approx(-0.9, rel=0.25) and ident["sign"].endswith("lowers cte")


def test_retry_dry_run_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(hs, "configuration_check", lambda: {"configuration_matched": True})
    log = type("L", (), {"event": lambda *a, **k: None})()
    res = hs.capture_retry(tmp_path / "c1", log, dry_run=True)
    assert "plan" in res and list(tmp_path.rglob("*")) == []


# ---------- manual calibration ----------

def _manual_trace():
    """Start, stop, near-edge pass, stop, crossing, stop, drive off: what the assignment asks Mark to do."""
    seg = [("still", 2.5, 0.0, 0.0), ("drive", 10, 0.4, 0.2), ("stop", 2.5, 0.0, 0.1), ("near", 6, 0.3, 1.8),
           ("drive", 5, 0.4, 0.1), ("stop", 2.5, 0.0, 0.0), ("cross", 5, 0.25, 3.0), ("drive", 5, 0.4, 0.2),
           ("stop", 2.5, 0.0, 0.0), ("drive", 2, 0.4, 0.0)]
    t, sp, c = [], [], []
    now = 1000.0
    for _, secs, v, cte in seg:
        for k in range(int(secs / 0.05)):
            t.append(now)
            sp.append(v)
            bump = cte * np.sin(np.pi * k / max(1, int(secs / 0.05) - 1))   # rises to the peak and back
            c.append(bump)
            now += 0.05
    return np.array(t), np.array(sp), np.array(c)


def test_maneuvers_come_from_the_full_stops_not_a_detector():
    t, sp, c = _manual_trace()
    m = hs.maneuver_windows(t, sp, c, np.ones(len(t), bool))
    assert m["method"] == "full stops" and len(m["starts"]) == 4
    assert m["near_edge_pass"]["peak_cte"] == pytest.approx(1.8, abs=0.05)
    assert m["deliberate_crossing"]["peak_cte"] == pytest.approx(3.0, abs=0.05)
    assert m["near_edge_pass"]["peak_t"] < m["deliberate_crossing"]["peak_t"]


def test_without_the_stops_the_first_two_right_excursions_are_used():
    t, sp, c = _manual_trace()
    m = hs.maneuver_windows(t, np.full(len(t), 0.4), c, np.ones(len(t), bool))
    assert m["method"].startswith("fallback") and m["deliberate_crossing"]["peak_cte"] == pytest.approx(3.0, abs=0.05)


def test_the_calibration_config_redirects_only_the_bronze_folder(tmp_path, monkeypatch):
    import tomllib
    folder = hs.PROJECT_ROOT / "runs" / "repairbench" / "_pytest_manual_cfg"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        cfg = tomllib.loads(hs.calibration_record_config(folder).read_text(encoding="utf-8"))
        orig = tomllib.loads((hs.PROJECT_ROOT / "configs" / "record.toml").read_text(encoding="utf-8"))
        assert cfg["paths"]["bronze_dir"].endswith("_pytest_manual_cfg/bronze") and cfg["paths"]["bronze_dir"] != "data/bronze"
        assert {k: v for k, v in cfg.items() if k != "paths"} == {k: v for k, v in orig.items() if k != "paths"}
        assert {k: v for k, v in cfg["paths"].items() if k != "bronze_dir"} == \
               {k: v for k, v in orig["paths"].items() if k != "bronze_dir"}
    finally:
        import shutil as _sh
        _sh.rmtree(folder, ignore_errors=True)


def test_the_turning_rate_crosscheck_finds_a_known_lag():
    t = 1000 + 0.05 * np.arange(400)
    rng = np.random.default_rng(1)
    yaw = np.convolve(rng.normal(size=400) ** 2, np.ones(7) / 7, mode="same")
    video = np.interp(t - 0.15, t, yaw)                              # the video sees each turn 0.15 s later
    r = hs.xcorr_offset(t, video, t, yaw, t[200])
    assert r["lag_s"] == pytest.approx(0.15, abs=0.051) and r["trusted"]


def test_the_menu_switch_is_judged_against_the_menu_not_the_drive():
    t = 1000 + 0.05 * np.arange(600)
    change = np.r_[np.zeros(100), [84.0], np.full(99, 0.05), np.full(400, 13.0)]   # menu, switch, still car, driving
    assert not hs.transition_check(change)["ok"]                    # the whole-video rule misfires on a long drive
    r = hs.transition_before(t, change, t[200])                       # recording starts at frame 200
    assert r["ok"] and r["peak_change"] == 84.0 and r["seconds_before_recording"] == pytest.approx(5.0)


def test_each_manual_pass_has_its_own_folder_and_pass_2_is_about_the_stops():
    assert hs.manual_dir(1) == "manual_calibration_1" and hs.manual_dir(2) == "manual_calibration_2"
    steps = hs.manual_plan(hs.PROJECT_ROOT, 2)["steps"]
    assert sum("FULL STOP" in s for s in steps) == 3
    args = cli.build_parser().parse_args(["hijacksim", "surface-manual-calibration", "--pass", "2", "--dry-run"])
    assert args.pass_no == 2


def _pull_away(n=120, depart=60, creep=18, lag_frames=0, spike_at=None):
    """A stop and a gentle pull-away: speed creeps up for `creep` frames before it passes 0.05, and the video
    starts changing `lag_frames` after the car leaves rest. An optional one-frame flicker spike while still."""
    t = 1000.0 + np.arange(n) * 0.05
    speed = np.zeros(n)
    speed[depart:depart + creep] = np.linspace(0.001, 0.049, creep)
    speed[depart + creep:] = np.linspace(0.06, 0.15, n - depart - creep)
    change = np.full(n, 0.02)
    v0 = depart + lag_frames
    change[v0:] = np.minimum(0.5 + 0.4 * np.arange(n - v0), 12.0)
    if spike_at is not None:
        change[spike_at] = 0.6
    return t, speed, change


def test_rest_departure_walks_back_through_the_creep():
    t, speed, _ = _pull_away()
    onsets = hs.move_onsets(t, speed)
    assert onsets == [pytest.approx(t[78])]                 # speed passes 0.05 after an 18-frame creep
    assert hs.rest_departure(t, speed, onsets[0]) == pytest.approx(t[60])


def test_video_departure_matches_the_same_event_and_ignores_a_spike():
    t, speed, change = _pull_away(spike_at=55)              # flicker 0.25 s before the car moves
    ts = hs.rest_departure(t, speed, hs.move_onsets(t, speed)[0])
    assert hs.video_departure(t, change, ts)["offset_s"] == pytest.approx(0.0, abs=1e-6)
    # the old speed>0.05 check puts the creep in its "still" window, so its threshold blows up (pass 2's failure)
    old = hs.offset_at(hs.move_onsets(t, speed)[0], t, change)
    assert old["threshold"] > 1.0 and old["offset_s"] != pytest.approx(0.0, abs=1e-6)


def test_video_departure_measures_a_real_lag():
    t, speed, change = _pull_away(lag_frames=4)             # video 0.2 s behind
    ts = hs.rest_departure(t, speed, hs.move_onsets(t, speed)[0])
    assert hs.video_departure(t, change, ts)["offset_s"] == pytest.approx(0.2, abs=1e-6)
    lag = hs.speed_lag(t, change, t, speed, ts)
    assert lag["lag_s"] == pytest.approx(0.2, abs=0.051) and lag["r"] > 0.8


def test_alignment_from_rest_flags_a_lag_over_tolerance():
    t, speed, change = _pull_away()
    res = hs.alignment_from_rest(t, change, t, speed, ["start"])
    assert res["within_tolerance"] and res["starts"][0]["which"] == "start" and res["starts"][0]["creep_s"] == 0.9
    t, speed, change = _pull_away(lag_frames=8)             # 0.4 s behind: outside 0.25 s
    assert not hs.alignment_from_rest(t, change, t, speed)["within_tolerance"]


# ---- white-line calibration (pass 3): rules fixed before the drive -------------------------------------------

def test_wl_zone_table_is_safe_and_follows_the_rule():
    zt = hs.wl_zone_table()
    assert zt["min_gap_nodes"] >= 4 and zt["merge_rule_safe"]            # includes the start/finish seam
    assert zt["groups_follow_rule"] and zt["flag"] is None
    assert zt["check_locations_per_side"] == 4 and len(zt["controls"]) == 2
    lo, hi = hs.WL_EXCLUDED
    for z in hs.WL_ZONES:                                                  # no zone touches nodes 22-30
        assert z["nodes"][1] < lo or z["nodes"][0] > hi
    seam = [z for z in zt["zones"] if z["id"] == "Z8"][0]["gap_to_next"]
    assert seam == {"zone": "Z1", "nodes": hs.circ_dist(103, 1)} and hs.circ_dist(103, 1) == 6


def test_wl_steps_cover_every_zone_in_driving_order():
    steps = " ".join(hs.wl_steps())
    pos = [steps.index(f"{z['id']} (") for z in sorted(hs.WL_ZONES, key=lambda z: z["nodes"][0])]
    assert pos == sorted(pos) and "LAP 2 = LEFT" in steps and "NEAR-LINE ONLY" in steps


def _wl_feat(cte, node=None, t0=1000.0):
    cte = np.asarray(cte, float)
    n = len(cte)
    return {"t": t0 + 0.05 * np.arange(n), "cte": cte, "node": np.asarray(node if node is not None else [15] * n),
            "g": np.zeros(n), "kappa": np.zeros(n)}


def test_wl_excursions_find_maneuvers_and_their_zones():
    cte = np.zeros(400)
    cte[50:80] = 1.6                  # right, 1.5 s, in Z2
    cte[200:230] = -4.5               # left, in Z5
    cte[300:305] = 1.6                # 0.25 s wobble: ignored
    cte[340:370] = 1.6                # right, but in the gap between zones
    node = np.full(400, 15)
    node[200:230] = 51
    node[340:370] = 9
    f = _wl_feat(cte, node)
    ms = hs.wl_excursions(f["t"], f["cte"], f["node"])
    assert [(m["side"], m["zone"]) for m in ms] == [("right", "Z2"), ("left", "Z5"), ("right", None)]


def _wl_lab(past, first=None, last=None, side="right", unclear=()):
    lab = {"past": past, "side": side if past == "yes" else "", "first_wheel": "", "unclear_panels": list(unclear),
           "notes": ""}
    if past == "yes":
        lab["first"], lab["last"] = first, last
    return lab


def test_wl_boundaries_handle_obscured_panels_panel_one_and_grazes():
    times = [100.0 + 0.25 * k for k in range(32)]
    b = hs.wl_boundaries(hs.wl_panel_states(_wl_lab("yes", 10, 20)), times)
    assert b["out"] == (times[8], times[9]) and b["back"] == (times[19], times[20]) and not b["graze"]
    b = hs.wl_boundaries(hs.wl_panel_states(_wl_lab("yes", 10, 20, unclear=(8, 9))), times)
    assert b["out"] == (times[6], times[9])                     # obscured panels widen the interval
    b = hs.wl_boundaries(hs.wl_panel_states(_wl_lab("yes", 1, 20)), times)
    assert b["out"] is None and b["back"] == (times[19], times[20])   # already under way in panel 1
    assert hs.wl_boundaries(hs.wl_panel_states(_wl_lab("yes", 12, 12)), times)["graze"]


def test_wl_frame_labels_drop_frames_between_disagreeing_panels():
    times = [100.0 + 0.25 * k for k in range(32)]
    t = np.arange(100.0, 107.75, 0.05)
    y = hs.wl_frame_labels(t, hs.wl_panel_states(_wl_lab("yes", 10, 20)), times, "right")
    assert y["right"][t < times[8] - 1e-9].max() == 0 and np.all(y["right"][(t >= times[9]) & (t <= times[19])] == 1)
    assert np.all(np.isnan(y["right"][(t > times[8] + 1e-9) & (t < times[9] - 1e-9)]))
    assert np.nanmax(y["left"]) == 0


def _wl_sheet(feat, lab, t0=None, zone="Z3", side="right"):
    times = [(t0 if t0 is not None else feat["t"][0]) + 0.25 * k for k in range(32)]
    idx = np.flatnonzero((feat["t"] >= times[0] - 1e-6) & (feat["t"] <= times[-1] + 1e-6))
    st = hs.wl_panel_states(lab)
    return {"sheet_id": "S01", "label": lab, "states": st, "times": times, "idx": idx, "zone": zone, "side": side,
            "y": hs.wl_frame_labels(feat["t"][idx], st, times, lab["side"] if lab["past"] == "yes" else None)}


def _wl_crossing_feat():
    cte = np.r_[np.linspace(0.5, 2.0, 80), np.full(40, 2.0), np.linspace(2.0, 0.5, 40)]   # 8 s at 20 fps
    return _wl_feat(cte)


def test_wl_judge_on_time_late_miss_false_and_unclear():
    f = _wl_crossing_feat()
    p = {"L_right": 1.5, "L_left": 9.0}
    cross = f["t"][np.argmax(f["cte"] > 1.5)]
    first = int(np.ceil((cross - f["t"][0]) / 0.25)) + 1          # first panel at or after the crossing
    last = 28
    j = hs.wl_judge(_wl_sheet(f, _wl_lab("yes", first, last)), f, p)
    assert j["kind"] == "ok" and j["timed_on"] == "out"
    assert j["detector_alarm_t"] - j["detector_cross_t"] == pytest.approx(0.45)   # alarm = 10th frame
    assert hs.wl_judge(_wl_sheet(f, _wl_lab("yes", first, last)), f, {"L_right": 1.95, "L_left": 9.0})["kind"] == "off_time"
    assert hs.wl_judge(_wl_sheet(f, _wl_lab("yes", first, last)), f, {"L_right": 5.0, "L_left": 9.0})["kind"] == "miss"
    assert hs.wl_judge(_wl_sheet(f, _wl_lab("no")), f, p)["kind"] == "false"
    j = hs.wl_judge(_wl_sheet(f, _wl_lab("unclear")), f, p)
    assert j["kind"] == "unclear" and not j["correct"]
    j = hs.wl_judge(_wl_sheet(f, _wl_lab("yes", 1, last), t0=f["t"][60]), f, p)   # under way in panel 1
    assert j["timed_on"] == "back"


def test_wl_fit_and_selection_recover_a_plain_threshold():
    rng = np.random.default_rng(0)
    parts, t0 = [], 1000.0
    plan = [(z, side, peak) for z, peak in (("Z1", 1.9), ("Z2", 2.1), ("Z4", 1.8), ("Z6", 2.0))
            for side in ("right", "left")]
    for z, side, peak in plan:
        ramp = np.r_[np.linspace(0.3, peak, 70), np.full(20, peak), np.linspace(peak, 0.3, 70)]
        parts.append(_wl_feat((ramp if side == "right" else -ramp) + rng.normal(0, 0.01, len(ramp)), t0=t0))
        t0 += 10.0
    feat = {k: np.concatenate([fp[k] for fp in parts]) for k in parts[0]}
    sheets = []
    for (z, side, _), fp in zip(plan, parts):
        past = np.abs(fp["cte"]) > 1.5                             # the true line at 1.5
        times = [fp["t"][0] + 0.25 * k for k in range(32)]
        pp = [k + 1 for k, tt in enumerate(times) if past[int(np.argmin(np.abs(fp["t"] - tt)))]]
        sh = _wl_sheet(feat, _wl_lab("yes", pp[0], pp[-1], side=side), t0=fp["t"][0], zone=z, side=side)
        sh["sheet_id"] = f"{z}{side}"
        sheets.append(sh)
    p = hs.wl_fit("W1", sheets, feat)
    assert p["L_right"] == pytest.approx(1.5, abs=0.1) and p["L_left"] == pytest.approx(1.5, abs=0.1)
    assert hs.wl_select(sheets, feat)["chosen"] == "W1"            # no heading or bend effect to find


def test_wl_check_counts_a_missing_zone_as_wrong():
    f = _wl_crossing_feat()
    p = {"L_right": 1.5, "L_left": 9.0}
    cross = f["t"][np.argmax(f["cte"] > 1.5)]
    first = int(np.ceil((cross - f["t"][0]) / 0.25)) + 1
    good = [dict(_wl_sheet(f, _wl_lab("yes", first, 28), zone=z), sheet_id=z) for z in ("Z3", "Z5", "Z7")]   # Z8 missing
    res = hs.wl_check_result(good, [], f, p)
    assert res["right"]["check_correct"] == 3 and res["right"]["check_of"] == 4
    assert res["right"]["check_zones"]["Z8"]["why"].startswith("no maneuver")
    assert not res["right"]["passes"]                              # missing controls count as wrong too
    fc = _wl_feat(np.full(160, 0.8))
    ctl = [dict(_wl_sheet(fc, _wl_lab("no"), zone=z), sheet_id=z) for z in ("C1", "C2")]
    res = hs.wl_check_result([], ctl, fc, p)
    assert res["right"]["controls_correct"] and res["right"]["check_correct"] == 0


def test_wl_read_labels_refuses_bad_rows(tmp_path):
    p = tmp_path / "labels.csv"
    head = "sheet_id,past,side,first_past_panel,last_past_panel,first_wheel,unclear_panels,notes\n"
    p.write_text(head + "S01,yes,right,5,9,rear,3 4,\nS02,no,,,,,,\n", encoding="utf-8")
    labs = hs.wl_read_labels(p, ["S01", "S02"])
    assert labs["S01"]["unclear_panels"] == [3, 4] and labs["S02"]["past"] == "no"
    p.write_text(head + "S01,yes,,5,9,,,\nS02,no,,,,,,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        hs.wl_read_labels(p, ["S01", "S02"])                       # a yes needs a side
    with pytest.raises(ValueError):
        hs.wl_read_labels(p, ["S01", "S02", "S03"])                # every sheet needs a row


def test_wl_pass3_dry_run_writes_nothing(tmp_path, monkeypatch):
    # This dry run reads the sealed protocol of case d-node23, which lives with the large run outputs kept outside
    # the repository (README, "Data and large artifacts"). Without that folder there is nothing to check, so I skip.
    case = Path(__file__).resolve().parents[2] / "runs" / "repairbench" / "d-node23"
    if not case.exists():
        pytest.skip("needs runs/repairbench/d-node23 (external run outputs)")
    monkeypatch.setenv("REPAIRBENCH_OUT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["hijacksim", "surface-manual-calibration", "--case", "c3", "--pass", "3", "--dry-run"]) == 0
    assert cli.main(["hijacksim", "surface-whiteline-score", "--case", "c3", "--dry-run"]) == 0
    assert list(tmp_path.rglob("*")) == []


def test_wl_attempts_get_their_own_folders():
    assert hs.manual_dir(3) == "manual_calibration_3"                       # attempt 1 keeps its original name
    assert hs.manual_dir(3, 2) == "manual_calibration_3_attempt2"
    with pytest.raises(ValueError):
        hs.manual_dir(3, 0)
    args = cli.build_parser().parse_args(["hijacksim", "surface-manual-calibration", "--pass", "3", "--attempt", "2"])
    assert args.attempt == 2
    assert cli.build_parser().parse_args(["hijacksim", "surface-whiteline-score", "--attempt", "2"]).attempt == 2
    assert hs.wl_plan(hs.PROJECT_ROOT, 2)["folder"].endswith("manual_calibration_3_attempt2")


def test_wl_short_cues_follow_the_zones_in_driving_order():
    stops = [z for z in hs.WL_CUE_ZONES if z]
    assert stops == [z["id"] for z in sorted(hs.WL_ZONES, key=lambda z: z["nodes"][0])]
    touch = [txt for kind, txt in hs.WL_SHORT_CUES if kind == "touch"]
    assert len(touch) == 2 and all("TOUCH" in t for t in touch)            # the two controls


def test_wl_combining_rule_uses_topup_only_for_gaps():
    base = [{"sheet_id": "S01", "zone": "Z3", "side": "left"}, {"sheet_id": "S02", "zone": "Z7", "side": "right"}]
    top = [{"sheet_id": "S01", "zone": "Z7", "side": "left"}, {"sheet_id": "S02", "zone": "Z7", "side": "right"}]
    picked = hs.wl_pick_sheets(base, top)
    assert [(k["zone"], k["side"], k["source"][-1]) for k in picked] == [("Z3", "left", "9"), ("Z7", "right", "9"),
                                                                         ("Z7", "left", "0")]
