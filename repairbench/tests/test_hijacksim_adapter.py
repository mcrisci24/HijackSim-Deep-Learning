"""The HijackSim adapter: frozen tracks refused before launch, the sealed outcome rule, the reset-check wrapper."""
from pathlib import Path

import pytest

hs = pytest.importorskip("repairbench.adapters.hijacksim_sim")
from repairbench.runlog import RunLog  # noqa: E402

P = dict(hs.CASE_PARAMS)


@pytest.mark.parametrize("track", ["mini_monaco", "warren"])
def test_frozen_tracks_are_refused_before_any_launch(monkeypatch, tmp_path, track):
    import hijacksim.drive.closed_loop as cl
    called = []
    monkeypatch.setattr(cl, "ensure_sim", lambda *a, **k: called.append("ensure_sim"))
    monkeypatch.setattr(cl, "drive_one", lambda *a, **k: called.append("drive_one"))
    with pytest.raises(hs.FrozenTrackError):
        hs._launch(None, track, {}, {}, tmp_path / "out", 1, 1.0, "t", tmp_path, RunLog("t", None, echo=False))
    assert called == [] and not (tmp_path / "out").exists()


def test_frozen_campaign_paths_are_refused():
    with pytest.raises(hs.FrozenTrackError):
        hs.assert_source_allowed(hs.PROJECT_ROOT / "runs" / "test" / "anything")
    with pytest.raises(hs.FrozenTrackError):
        hs.assert_source_allowed(hs.PROJECT_ROOT / "runs" / "drive" / "20990101T000000Z_B_warren")


def test_attack_drives_are_not_ingested_as_ordinary_drives():
    runs = sorted((hs.PROJECT_ROOT / "runs" / "attack_drive").glob("*_generated_track_*"))
    if not runs:
        pytest.skip("no attack drives on this machine")
    with pytest.raises(ValueError):
        hs.build_incident(runs[0], "should-fail")


def test_the_launcher_refuses_without_a_sealed_protocol(tmp_path):
    with pytest.raises(Exception):
        hs.run_recurrence(tmp_path, RunLog("t", None, echo=False), dry_run=True)


# ---------- the sealed outcome rule on synthetic telemetry ----------

def _rows(nodes, reset_index=0, interventions=0, t0=0.0, dt=0.05):
    return [{"reset_index": reset_index, "interventions": interventions, "laps_done": 0, "event": "",
             "t_frame_recv": t0 + i * dt, "file": f"frames/{i:06d}.png", "cmd_steering": 0.0,
             "telemetry": {"activeNode": n, "pos_x": 0.0, "pos_z": float(i), "yaw": 0.0, "speed": 0.4, "cte": 0.0,
                           "totalNodes": 108}} for i, n in enumerate(nodes)]


def _flagged(last_node=23):
    first = _rows(list(range(0, last_node + 1)))
    after = _rows([0, 0, 1], reset_index=1, interventions=1, t0=10.0)
    ev = {"interventions": [{"cause": "off_road", "node": last_node, "cte": -9.2}], "stopped_because": "time_limit",
          "track": "generated_track"}
    return first + after, ev


def test_left_the_road_there_needs_the_position_check(monkeypatch):
    rows, ev = _flagged()
    monkeypatch.setattr(hs, "position_check", lambda *a, **k: {"ratio": 12.0})
    assert hs.classify_first_attempt(rows, ev, P)[0] == "left_road_in_segment"
    monkeypatch.setattr(hs, "position_check", lambda *a, **k: {"ratio": 1.2})
    out, det = hs.classify_first_attempt(rows, ev, P)
    assert out == "inconclusive_telemetry" and "not confirmed" in det["reason"]


def test_cleared_did_not_reach_and_inconclusive():
    ev = {"interventions": [], "stopped_because": "time_limit", "track": "generated_track"}
    assert hs.classify_first_attempt(_rows(list(range(0, 31))), ev, P)[0] == "cleared_segment"
    assert hs.classify_first_attempt(_rows(list(range(0, 15))), ev, P)[0] == "did_not_reach_segment"
    assert hs.classify_first_attempt(_rows(list(range(0, 23))), ev, P)[0] == "inconclusive_telemetry"   # horizon inside it
    gap = _rows(list(range(0, 31)))
    for i, r in enumerate(gap):
        r["t_frame_recv"] += 2.0 * (i > 10)
    assert hs.classify_first_attempt(gap, ev, P)[0] == "inconclusive_telemetry"
    early, ev2 = _flagged(last_node=10)
    assert hs.classify_first_attempt(early, ev2, P)[0] == "did_not_reach_segment"


def test_only_the_first_attempt_is_classified(monkeypatch):
    monkeypatch.setattr(hs, "position_check", lambda *a, **k: {"ratio": 12.0})
    ev = {"interventions": [], "stopped_because": "time_limit", "track": "generated_track"}
    rows = _rows(list(range(0, 31))) + _rows(list(range(0, 24)), reset_index=1, t0=10.0)
    assert hs.classify_first_attempt(rows, ev, P)[0] == "cleared_segment"


def test_settled_policy_waits_after_every_reset_but_the_first(monkeypatch):
    waits = []
    monkeypatch.setattr(hs.time, "sleep", lambda s: waits.append(s))

    class Base:
        run_dir, weights_sha, manifest = Path("x"), "0" * 64, {"model": "D"}
        resets = 0

        def reset(self):
            Base.resets += 1

        def __call__(self, png):
            return 0.1

    pol = hs.SettledPolicy(Base(), 1.0)
    for _ in range(3):
        pol.reset()
    assert waits == [1.0, 1.0] and Base.resets == 3 and pol(b"") == 0.1 and pol.reset_after_lap
