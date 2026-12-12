"""Spoken cues for white-line pass 3: a fixed sequence per zone. "Stop." -> 5 s -> "Sweep ..." -> "Back to your
lane." after 1.5 s out (or 6 s at most) -> next zone. Pure logic only; nothing is spoken here."""
import pytest

wv = pytest.importorskip("repairbench.adapters.wl_voice")


def run(script):
    """script: list of (node, cte, seconds); rows at 20 per second."""
    cp, t, said = wv.CuePlanner(), 1000.0, []
    for node, cte, secs in script:
        for _ in range(int(secs / 0.05)):
            said += cp.update(node % 108, 0, 0.1, t, cte)
            t += 0.05
    return said


def test_stop_then_sweep_then_back_then_next():
    said = run([(0, 0.0, 5.2), (2, 1.6, 2.0), (6, 0.0, 1.0), (9, 0.0, 0.5)])
    assert said == ["Stop.", "Sweep right now.", "Back to your lane.", "Stop."]


def test_back_comes_at_eight_seconds_even_if_never_out():
    said = run([(0, 0.0, 5.2), (3, 0.5, 8.2)])
    assert said == ["Stop.", "Sweep right now.", "Back to your lane."]


def test_lap_two_is_left():
    cp = wv.CuePlanner()
    cp.i = 10
    said, t = [], 0.0
    for node, cte, secs in [(106, 0.0, 0.5), (107, 0.0, 5.2), (1, -5.5, 2.0)]:
        for _ in range(int(secs / 0.05)):
            said += cp.update(node, 1, 0.1, t, cte)
            t += 0.05
    assert said == ["Stop.", "Sweep left now, all the way to the far white line.", "Back to your lane."]


def test_topup_plan_and_left_timing():
    cp = wv.CuePlanner(wv.WL_TOPUP)
    assert [(t["zone"], t["side"]) for t in cp.targets] == [("Z4", "left"), ("Z7", "left"), ("C2", "right"),
                                                           ("Z8", "right"), ("Z8", "left")]
    said, t = [], 0.0
    for node, cte, secs in [(36, 0.0, 0.5), (38, 0.0, 5.2), (40, -3.5, 3.0), (42, -5.5, 1.6), (44, -0.5, 1.0)]:
        for _ in range(int(secs / 0.05)):
            said += cp.update(node, 0, 0.1, t, cte)
            t += 0.05
    # no "back" while only in the oncoming lane (-3.5); "back" once past -5.0 for 1.5 s
    assert said == ["Stop.", "Sweep left now, all the way to the far white line.", "Back to your lane."]


def test_next_stop_waits_until_back_in_own_lane():
    cp = wv.CuePlanner([("Z4", "left", 0), ("Z5", "left", 0)])
    said, t = [], 0.0
    for node, cte, secs in [(38, 0.0, 5.2), (41, -5.5, 1.6), (47, -4.0, 2.0), (48, -0.5, 0.5)]:
        for _ in range(int(secs / 0.05)):
            said += cp.update(node, 0, 0.1, t, cte)
            t += 0.05
    assert said[-2:] == ["Back to your lane.", "Stop."] and said.count("Stop.") == 2
