"""Tests for closed-loop driving pieces that don't need the simulator."""
import io

import numpy as np
import pytest
import torch
from PIL import Image

from hijacksim.drive.closed_loop import Policy, main, wrapped_step
from hijacksim.model.data import to_input


def test_wrapped_step_handles_the_finish_line():
    assert wrapped_step(10, 12, 100) == 2
    assert wrapped_step(99, 1, 100) == 2       # forwards across the finish line
    assert wrapped_step(1, 99, 100) == -2      # backwards across it


@pytest.mark.parametrize("track", ["warren", "mini_monaco"])
def test_test_tracks_are_refused_before_anything_starts(track):
    with pytest.raises(SystemExit):
        main(["--models", "A", "--tracks", track])


def test_policy_preprocessing_matches_training_input():
    # The closed-loop policy decodes PNG bytes itself; it must give exactly the tensor training used.
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    p = Policy.__new__(Policy)
    p.crop, p.device = 40, torch.device("cpu")
    p.mean = torch.tensor([0.4, 0.45, 0.42]).view(1, 3, 1, 1)
    p.std = torch.tensor([0.2, 0.19, 0.14]).view(1, 3, 1, 1)
    got = p.preprocess(buf.getvalue())
    want = to_input(torch.from_numpy(img[40:]).unsqueeze(0), p.mean.view(3), p.std.view(3))
    assert torch.allclose(got, want, atol=1e-6)


def test_spawn_check_catches_the_offset_start():
    # 2026-11-14: a second connection spawned the car at x 5.16 on warehouse (cte -6.6) instead of
    # my start at x 5.95. The check must flag that and pass my own start.
    from hijacksim.drive.closed_loop import my_start_positions, spawn_offset
    starts = my_start_positions("warehouse")
    if not starts:
        pytest.skip("no warehouse Bronze sessions on this machine")
    assert spawn_offset({"pos_x": starts[0][0], "pos_z": starts[0][1]}, starts) == 0.0
    assert spawn_offset({"pos_x": 5.163, "pos_z": 4.451}, starts) > 0.25


def test_gru_policy_window_matches_training_windows():
    # The policy's window after a reset must be what history_index gives at the start of a run.
    import pandas as pd
    from collections import deque
    from hijacksim.model.data import history_index

    seen = []

    class Rec(torch.nn.Module):
        def forward(self, x):
            seen.append(x[0, :, 0, 0, 0].tolist())   # one number per frame identifies it
            return torch.zeros(1)

    p = Policy.__new__(Policy)
    p.seq_len, p.window, p.net = 4, deque(maxlen=4), Rec()
    p.preprocess = lambda png: torch.full((1, 3, 2, 2), float(png))
    for f in range(6):
        p(f)
    sel = pd.DataFrame({"session": "s", "segment_id": 0, "frame_idx": range(6),
                        "t_frame_recv": [i * 0.05 for i in range(6)], "split": "train"})
    assert seen == [[float(j) for j in w] for w in history_index(sel, 4, 0.1)]
    p.reset()
    p(9)
    assert seen[-1] == [9.0, 9.0, 9.0, 9.0]
