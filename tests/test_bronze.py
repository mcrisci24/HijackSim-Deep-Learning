"""Tests for the Bronze recorder pieces that don't need the simulator."""
import json
import os
import stat

import pytest

from hijacksim.bronze.inputs import ScriptedInput, apply_deadzone, combine_throttle
from hijacksim.bronze.session import PNG_MAGIC, BronzeSessionWriter, image_ext
from hijacksim.hashing import cached_sha256, sha256_bytes

FAKE_PNG = PNG_MAGIC + b"fake-image-body"


def test_deadzone_zeroes_drift_and_keeps_full_range():
    assert apply_deadzone(0.03, 0.05) == 0.0
    assert apply_deadzone(-0.05, 0.05) == 0.0
    assert apply_deadzone(1.0, 0.05) == pytest.approx(1.0)
    assert apply_deadzone(-1.0, 0.05) == pytest.approx(-1.0)
    # just past the deadzone starts near 0, no jump
    assert 0.0 < apply_deadzone(0.06, 0.05) < 0.02
    with pytest.raises(ValueError):
        apply_deadzone(0.5, 1.0)


def test_throttle_mapping():
    assert combine_throttle(1.0, 0.0, 0.5, 0.3) == pytest.approx(0.5)
    assert combine_throttle(0.0, 1.0, 0.5, 0.3) == pytest.approx(-0.3)
    assert combine_throttle(0.0, 0.0, 0.5, 0.3) == 0.0
    assert combine_throttle(2.0, -1.0, 0.5, 0.3) == pytest.approx(0.5)   # clipped


def test_image_ext_reads_magic_bytes():
    assert image_ext(FAKE_PNG) == "png"
    assert image_ext(b"\xff\xd8\xff\xe0rest") == "jpg"
    with pytest.raises(ValueError):
        image_ext(b"GIF89a")


def test_scripted_input_starts_recording_then_quits():
    s = ScriptedInput(n_frames=3)
    samples = [s.read() for _ in range(4)]
    assert samples[0].toggle_record and not any(x.toggle_record for x in samples[1:])
    assert [x.quit for x in samples] == [False, False, False, True]


def _unlock(folder):
    # pytest can't delete read-only files on Windows, so I undo it after asserting.
    for p in folder.rglob("*"):
        if p.is_file():
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)


def test_session_writer_complete(tmp_path):
    d = tmp_path / "gen" / "S1"
    w = BronzeSessionWriter(d, {"track": "gen"}, flush_every=2)
    assert json.loads((d / "manifest.json").read_text())["status"] == "recording"
    for i in range(3):
        w.write_frame(FAKE_PNG + bytes([i]), {"cmd_steering": i / 10})
    w.close("complete", {"stop_reason": "user_stop"})

    m = json.loads((d / "manifest.json").read_text())
    rows = [json.loads(line) for line in (d / "telemetry.jsonl").read_text().splitlines()]
    assert m["status"] == "complete" and m["frames_saved"] == 3 and m["telemetry_rows"] == 3
    assert m["frame_formats"] == {"png": 3}
    assert [r["frame_idx"] for r in rows] == [0, 1, 2]
    for r in rows:
        data = (d / r["file"]).read_bytes()
        assert sha256_bytes(data) == r["sha256"] and len(data) == r["bytes"]
    # Bronze is locked after a clean close
    assert not os.access(d / "telemetry.jsonl", os.W_OK)
    _unlock(d)


def test_session_writer_refuses_existing_folder(tmp_path):
    d = tmp_path / "S1"
    d.mkdir()
    with pytest.raises(FileExistsError):
        BronzeSessionWriter(d, {})


def test_failed_session_is_not_marked_complete(tmp_path):
    d = tmp_path / "S2"
    w = BronzeSessionWriter(d, {})
    w.write_frame(FAKE_PNG, {})
    w.close("failed", {"error": "boom"})
    m = json.loads((d / "manifest.json").read_text())
    assert m["status"] == "failed" and m["error"] == "boom"
    assert os.access(d / "telemetry.jsonl", os.W_OK)   # not locked, so it can be inspected/cleaned
    with pytest.raises(ValueError):
        BronzeSessionWriter(tmp_path / "S3", {}).close("done")


def test_hash_cache_invalidates_when_file_changes(tmp_path):
    f = tmp_path / "x.bin"
    cache = tmp_path / "cache.json"
    f.write_bytes(b"one")
    h1 = cached_sha256(f, cache)
    assert cached_sha256(f, cache) == h1
    f.write_bytes(b"two-longer")       # size changes -> new key
    assert cached_sha256(f, cache) == sha256_bytes(b"two-longer") != h1


def _died_session(tmp_path, n=3):
    """A session whose recorder 'died': rows flushed, manifest still 'recording'."""
    d = tmp_path / "gen" / "S9"
    w = BronzeSessionWriter(d, {"track": "gen", "sim": {}}, flush_every=1)
    for i in range(n):
        w.write_frame(FAKE_PNG + bytes([i]), {"segment_id": 0, "reset_index": i // 2})
    w._tel.close()   # the process is gone; nothing else gets written
    (d / "record.log").write_text("x | simulator loaded scene 'gen_scene'\n", encoding="utf-8")
    return d


def test_recover_stamps_a_died_session(tmp_path):
    from hijacksim.bronze.recover import recover_session
    d = _died_session(tmp_path)
    (d / "frames" / "000003.png").write_bytes(FAKE_PNG)   # written after the last flush
    before = (d / "manifest.json").read_bytes()
    recover_session(d)
    m = json.loads((d / "manifest.json").read_text())
    assert m["status"] == "recovered" and m["telemetry_rows"] == 3
    assert m["recovery"]["orphan_frames"] == ["frames/000003.png"]
    assert m["sim"]["scene_loaded"] == "gen_scene" and m["stats"]["resets"] == 1
    assert (d / "manifest.recording.json").read_bytes() == before   # original kept
    assert not os.access(d / "telemetry.jsonl", os.W_OK)
    _unlock(d)


def test_recover_refuses_bad_or_finished_sessions(tmp_path):
    from hijacksim.bronze.recover import recover_session
    d = _died_session(tmp_path)
    (d / "frames" / "000001.png").write_bytes(FAKE_PNG + b"changed")
    with pytest.raises(ValueError):
        recover_session(d)   # a row no longer matches its file
    assert json.loads((d / "manifest.json").read_text())["status"] == "recording"

    ok = tmp_path / "ok"
    w = BronzeSessionWriter(ok, {})
    w.write_frame(FAKE_PNG, {})
    w.close("complete")
    with pytest.raises(ValueError):
        recover_session(ok)   # only 'recording' sessions
    _unlock(ok)
