"""The disposable array cache and the shared logger: correctness, invalidation and failure handling."""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hijacksim import cache as cache_mod
from hijacksim.cache import ArrayCache, clear, key_digest
from hijacksim.log import get_logger

KEY = {"what": "test", "weights_sha256": "abc", "patch": 10, "mean": [0.1, 0.2, 0.3]}


def arrays():
    rng = np.random.default_rng(0)
    return {"mean_map": rng.random((80, 160), dtype=np.float32), "one": rng.random((80, 160), dtype=np.float32)}


def test_round_trip_is_bit_exact(tmp_path):
    c = ArrayCache("occ", root=tmp_path, mode="on")
    a = arrays()
    assert c.get(KEY, ("mean_map", "one")) is None and c.stats["miss"] == 1
    c.put(KEY, a)
    got = c.get(KEY, ("mean_map", "one"))
    assert c.stats["hit"] == 1
    for k in a:
        assert got[k].dtype == a[k].dtype and np.array_equal(got[k], a[k])


@pytest.mark.parametrize("field,value", [("weights_sha256", "abd"), ("patch", 11), ("mean", [0.1, 0.2, 0.30001])])
def test_any_key_change_is_a_miss(tmp_path, field, value):
    c = ArrayCache("occ", root=tmp_path, mode="on")
    c.put(KEY, arrays())
    assert c.get({**KEY, field: value}, ("mean_map",)) is None


def test_key_order_doesnt_matter():
    assert key_digest({"a": 1, "b": 2}) == key_digest({"b": 2, "a": 1})


def test_corrupt_entry_is_rejected_and_replaced(tmp_path, caplog):
    log = logging.getLogger("t.cache")
    c = ArrayCache("occ", log=log, root=tmp_path, mode="on")
    path = c.put(KEY, arrays())
    path.write_bytes(path.read_bytes()[:100])          # a truncated file under the real name
    with caplog.at_level(logging.WARNING, logger="t.cache"):
        assert c.get(KEY, ("mean_map", "one")) is None
    assert c.stats["rejected"] == 1 and "unreadable" in caplog.text and path.name in caplog.text
    c.put(KEY, arrays())
    assert c.get(KEY, ("mean_map", "one")) is not None


def test_entry_with_a_different_stored_key_is_rejected(tmp_path):
    c = ArrayCache("occ", root=tmp_path, mode="on")
    other = {**KEY, "patch": 99}
    src = c.put(other, arrays())
    src.replace(c.path_for(KEY))                      # right name, wrong content
    assert c.get(KEY, ("mean_map",)) is None and c.stats["rejected"] == 1


def test_missing_array_is_rejected(tmp_path):
    c = ArrayCache("occ", root=tmp_path, mode="on")
    c.put(KEY, {"mean_map": np.zeros(3)})
    assert c.get(KEY, ("mean_map", "one")) is None and c.stats["rejected"] == 1


def test_interrupted_write_leaves_nothing_under_the_real_name(tmp_path, monkeypatch):
    c = ArrayCache("occ", root=tmp_path, mode="on")

    def dies_half_way(path, **kw):
        Path(path).write_bytes(b"PK\x03\x04 half a file")
        raise KeyboardInterrupt

    monkeypatch.setattr(cache_mod.np, "savez", dies_half_way)
    with pytest.raises(KeyboardInterrupt):
        c.put(KEY, arrays())
    assert not c.path_for(KEY).exists()
    assert not list(c.dir.glob("*tmp*"))              # the temp file was cleaned up too
    monkeypatch.undo()
    assert c.get(KEY, ("mean_map",)) is None and c.stats["rejected"] == 0


def test_off_and_rebuild_modes(tmp_path):
    off = ArrayCache("occ", root=tmp_path, mode="off")
    off.put(KEY, arrays())
    assert not (tmp_path / "occ").exists()
    on = ArrayCache("occ", root=tmp_path, mode="on")
    on.put(KEY, arrays())
    rb = ArrayCache("occ", root=tmp_path, mode="rebuild")
    assert rb.get(KEY, ("mean_map",)) is None and rb.stats["bypassed"] == 1
    new = {"mean_map": np.ones((2, 2), np.float32), "one": np.ones((2, 2), np.float32)}
    rb.put(KEY, new)
    assert np.array_equal(on.get(KEY, ("mean_map",))["mean_map"], new["mean_map"])


def test_bad_mode_fails_clearly(monkeypatch):
    monkeypatch.setenv("HIJACKSIM_CACHE", "sometimes")
    with pytest.raises(ValueError, match="HIJACKSIM_CACHE"):
        cache_mod.cache_mode()


def test_prune_only_touches_its_own_entries(tmp_path):
    keep_other_ns = tmp_path / "other" / "x.npz"
    keep_other_ns.parent.mkdir(parents=True)
    keep_other_ns.write_bytes(b"not mine")
    c = ArrayCache("occ", root=tmp_path, mode="on", max_mb=0.15)   # room for one ~102 KB entry
    note = c.dir / "README.txt"
    c.put({**KEY, "n": 1}, arrays())
    note.write_text("leave me")
    c.put({**KEY, "n": 2}, arrays())
    left = list(c.dir.glob("*.npz"))
    assert len(left) == 1 and left[0] == c.path_for({**KEY, "n": 2}) and c.stats["pruned"] == 1
    assert note.exists() and keep_other_ns.exists()


def test_clear_stays_inside_the_cache_root(tmp_path):
    outside = tmp_path / "precious.npz"
    outside.write_bytes(b"x")
    root = tmp_path / "cache"
    ArrayCache("occ", root=root, mode="on").put(KEY, arrays())
    with pytest.raises(ValueError, match="not inside"):
        clear("..", root=root)
    assert len(clear("occ", root=root)) == 1 and outside.exists()


def test_occlusion_key_tracks_weights_input_bytes_and_window_order(tmp_path):
    from hijacksim.model.report import occlusion_key
    (tmp_path / "model_best.pt").write_bytes(b"weights v1")
    run = pd.Series({"dir": tmp_path, "model": "G",
                     "manifest": {"config": {"models": {"G": {"arch": "gru", "seq_len": 10}}}}})
    met = {"input_hw": [80, 160], "train_channel_mean": [0.5] * 3, "train_channel_std": [0.2] * 3}
    win = np.random.default_rng(1).integers(0, 255, (4, 10, 8, 8, 3), dtype=np.uint8)
    dev = torch.device("cpu")
    k = occlusion_key(run, met, win, dev)
    assert occlusion_key(run, met, win.copy(), dev) == k
    assert occlusion_key(run, met, win[:, ::-1], dev) != k            # same frames, different history order
    assert occlusion_key(run, {**met, "train_channel_mean": [0.6] * 3}, win, dev) != k
    (tmp_path / "model_best.pt").write_bytes(b"weights v2")
    assert occlusion_key(run, met, win, dev) != k


def test_get_logger_twice_has_no_duplicate_handlers_and_closes_files(tmp_path):
    f = tmp_path / "a.log"
    log1 = get_logger("t.stage", "run1", f)
    fh1 = [h for h in log1.handlers if isinstance(h, logging.FileHandler)][0]
    log2 = get_logger("t.stage", "run1", f)
    assert log1 is log2 and len(log2.handlers) == 2
    assert fh1.stream is None                                       # the old file handle was closed
    log2.info("once")
    for h in log2.handlers:
        h.flush()
    assert f.read_text(encoding="utf-8").count("once") == 1


def test_console_level_doesnt_thin_the_run_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HIJACKSIM_LOG_LEVEL", "WARNING")
    f = tmp_path / "b.log"
    log = get_logger("t.stage", "run2", f)
    log.info("routine")
    log.warning("loud")
    for h in log.handlers:
        h.flush()
    out = capsys.readouterr().out
    assert "routine" not in out and "loud" in out
    text = f.read_text(encoding="utf-8")
    assert "routine" in text and "loud" in text


def test_uncaught_exception_lands_in_the_newest_run_log(tmp_path, monkeypatch):
    from hijacksim import log as logmod
    monkeypatch.setattr(sys, "__excepthook__", lambda *a: None)     # keep pytest's output clean
    f = tmp_path / "c.log"
    log = get_logger("t.stage", "run3", f)
    try:
        raise RuntimeError("Gold leakage check failed: lap 7 in both splits")
    except RuntimeError:
        logmod._excepthook(*sys.exc_info())
    for h in log.handlers:
        h.flush()
    text = f.read_text(encoding="utf-8")
    assert "uncaught exception" in text and "Traceback" in text and "lap 7 in both splits" in text
