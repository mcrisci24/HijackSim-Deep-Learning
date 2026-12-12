"""Tests for the CNN pieces that don't need Gold data or a GPU."""
import numpy as np
import pandas as pd
import pytest
import torch

from hijacksim.model.data import augment, select_frames
from hijacksim.model.net import PilotNet, n_params
from hijacksim.model.report import lap_bootstrap

AUG = {"flip_prob": 1.0, "brightness": [1.0, 1.0], "contrast": [1.0, 1.0]}


def test_pilotnet_shape_and_size():
    net = PilotNet((80, 160), dropout=0.0)
    out = net(torch.zeros(4, 3, 80, 160))
    assert out.shape == (4,)
    assert n_params(net) == 386_619


def test_flip_mirrors_image_and_negates_steering():
    img = torch.zeros(1, 2, 4, 3, dtype=torch.uint8)
    img[0, :, 0, :] = 255                       # left column bright
    x, y = augment(img, torch.tensor([0.4]), AUG, torch.Generator().manual_seed(0))
    assert torch.allclose(y, torch.tensor([-0.4]))
    assert x[0, :, :, -1].min() == 1.0 and x[0, :, :, 0].max() == 0.0   # bright column now on the right


def test_no_flip_keeps_label():
    x, y = augment(torch.zeros(3, 2, 4, 3, dtype=torch.uint8), torch.tensor([0.1, -0.2, 0.3]),
                   {**AUG, "flip_prob": 0.0}, torch.Generator().manual_seed(0))
    assert torch.allclose(y, torch.tensor([0.1, -0.2, 0.3]))


def _index():
    rows = []
    for t, role in [("ta", "train"), ("tb", "train"), ("tc", "train_extra"), ("tt", "test_far")]:
        for i in range(40):
            rows.append({"array_row": len(rows), "track": t, "track_role": role,
                         "split": "val" if i >= 30 else "train", "steer_shift_6": 0.1 if i != 5 else np.nan})
    return pd.DataFrame(rows)


def test_select_frames_by_role_and_label():
    sel = select_frames(_index(), ["train"], 6)
    assert set(sel["track"]) == {"ta", "tb"}
    assert sel["steer_shift_6"].notna().all() and len(sel) == 2 * 39
    with pytest.raises(ValueError):
        select_frames(_index(), ["train", "test_far"], 6)


def test_matched_subsample_is_equal_per_track_and_keeps_all_val():
    sel = select_frames(_index(), ["train", "train_extra"], 6, match_n=30)
    tr = sel[sel["split"] == "train"]
    assert tr["track"].value_counts().to_dict() == {"ta": 10, "tb": 10, "tc": 10}
    assert (sel["split"] == "val").sum() == 30
    again = select_frames(_index(), ["train", "train_extra"], 6, match_n=30)
    assert sel["array_row"].tolist() == again["array_row"].tolist()   # same frames every time


def test_lap_bootstrap_sign_and_interval():
    unit = np.repeat(np.arange(10), 50)
    rng = np.random.default_rng(0)
    eb = rng.normal(0, 0.2, 500)
    ea = eb * 0.5   # model a has half the error everywhere
    d, lo, hi = lap_bootstrap(ea, eb, unit, 500)
    assert d < 0 and lo <= d <= hi and hi < 0


# ---------- CNN+GRU (model G) ----------

def test_gru_shape_and_window_input():
    from hijacksim.model.net import PilotNetGRU, build_net, seq_len_of
    net = PilotNetGRU((80, 160), dropout=0.0, hidden=64)
    assert net(torch.zeros(2, 10, 3, 80, 160)).shape == (2,)
    g = {"arch": "gru", "seq_len": 10, "gru_hidden": 64}
    assert isinstance(build_net(g, {"net": {"dropout": 0.3}}, (80, 160)), PilotNetGRU)
    assert seq_len_of(g) == 10 and seq_len_of({}) == 1


def _frames():
    # One session: frames 0-5 train, a dropped frame, 7-9 train, then 10-12 val (split change),
    # then a second session. Rows are shuffled to check the output comes back in sel's order.
    rows = []
    for f in [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]:
        rows.append({"session": "s1", "segment_id": 0, "frame_idx": f, "t_frame_recv": f * 0.05,
                     "split": "val" if f >= 10 else "train"})
    for f in range(3):
        rows.append({"session": "s2", "segment_id": 0, "frame_idx": f, "t_frame_recv": 100 + f * 0.05, "split": "train"})
    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=0).reset_index(drop=True)


def test_history_windows_never_cross_a_break():
    from hijacksim.model.data import history_index
    sel = _frames()
    h = history_index(sel, 4, 0.1)
    key = list(zip(sel["session"], sel["frame_idx"]))
    win = {key[i]: [key[j][1] for j in h[i]] for i in range(len(sel))}
    assert win[("s1", 5)] == [2, 3, 4, 5]          # a full window, oldest first
    assert win[("s1", 1)] == [0, 0, 0, 1]          # start of a run: padded with the first frame
    assert win[("s1", 8)] == [7, 7, 7, 8]          # frame 6 was dropped: new run at 7
    assert win[("s1", 11)] == [10, 10, 10, 11]     # train -> val: new run
    assert all(key[j][0] == "s2" for j in h[[i for i, k in enumerate(key) if k[0] == "s2"]].ravel())


def test_history_window_breaks_on_a_time_gap():
    from hijacksim.model.data import history_index
    sel = pd.DataFrame({"session": "s", "segment_id": 0, "frame_idx": [0, 1, 2], "t_frame_recv": [0.0, 0.05, 2.0],
                        "split": "train"})
    assert history_index(sel, 3, 0.1)[2].tolist() == [2, 2, 2]


def test_window_augment_uses_one_lighting_draw_per_window():
    u8 = torch.full((2, 5, 4, 6, 3), 100, dtype=torch.uint8)
    x, _ = augment(u8, torch.zeros(2), {"flip_prob": 0.0, "brightness": [0.5, 1.5], "contrast": [1.0, 1.0]},
                   torch.Generator().manual_seed(1))
    assert x.shape == (2, 5, 3, 4, 6)
    for b in range(2):
        assert torch.allclose(x[b], x[b, 0].expand_as(x[b]))   # every frame of a window scaled the same
    assert not torch.allclose(x[0], x[1])                     # different windows, different draws
