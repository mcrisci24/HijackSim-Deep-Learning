"""Tests for the road-patch attack geometry (no simulator, no trained model)."""
import math

import numpy as np
import pytest
import torch

from hijacksim.attack.calibrate import project
from hijacksim.attack.drive import encounters
from hijacksim.attack.patch import relative_poses
from hijacksim.attack.render import (Camera, camera_origin, camera_rays, car_rotation, composite,
                                     ground_patch_in_car_frame)

CAM = Camera(91.0, 1.125, 0.6, 15.5, 0.5725)
ROWS = (40, 120)


def test_ray_to_road_projects_back_to_the_same_pixel():
    # Every pixel below the horizon (row ~43.7) sees the road; projecting that road point must land
    # back on the pixel centre.
    rows = (50, 120)
    rays = camera_rays(CAM, rows, 1, "cpu")[:, :, 0]
    o = camera_origin(CAM, "cpu")
    t = (-CAM.ground - o[1]) / rays[..., 1]
    pts = o + t[..., None] * rays
    uv, depth = project(CAM, pts[::7, ::9])
    v, u = torch.meshgrid(torch.arange(rows[0], rows[1])[::7] + 0.5, torch.arange(160)[::9] + 0.5, indexing="ij")
    assert (depth > 0).all()
    assert torch.allclose(uv[..., 0], u.float(), atol=1e-3) and torch.allclose(uv[..., 1], v.float(), atol=1e-3)


def test_yaw_zero_faces_plus_z_and_ninety_faces_plus_x():
    # The convention I checked against my recorded positions: forward = (sin yaw, cos yaw) in (x, z).
    fwd = torch.tensor([0.0, 0.0, 1.0])
    r = car_rotation(torch.tensor([0.0, 90.0]))
    assert torch.allclose(r[0] @ fwd, torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)
    assert torch.allclose(r[1] @ fwd, torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)


def _render(texture, rot, pos, p0, e1, e2):
    rays = camera_rays(CAM, ROWS, 2, "cpu")
    frames = torch.zeros(rot.shape[0], 3, ROWS[1] - ROWS[0], 160)
    return composite(frames, texture, rays, camera_origin(CAM, "cpu"), rot, pos, p0, e1, e2, ROWS)


def test_patch_appears_ahead_and_not_behind():
    tex = torch.ones(1, 3, 8, 8)
    eye = torch.eye(3)[None]
    zero = torch.zeros(1, 3)
    for fwd, should_show in [(3.0, True), (-3.0, False)]:
        p0, e1, e2 = ground_patch_in_car_frame(CAM, torch.tensor([fwd]), torch.tensor([0.0]), torch.tensor([0.0]), 1.0)
        _, cover = _render(tex, eye, zero, p0, e1, e2)
        assert (cover.sum() > 0) == should_show
    # far edge of the texture (row 0) shows up higher in the image than the near edge
    tex = torch.zeros(1, 3, 8, 8)
    tex[:, 0, :4] = 1.0          # top half of the texture red = far half of the patch
    p0, e1, e2 = ground_patch_in_car_frame(CAM, torch.tensor([3.0]), torch.tensor([0.0]), torch.tensor([0.0]), 1.0)
    img, cover = _render(tex, eye, zero, p0, e1, e2)
    red_rows = torch.nonzero((img[0, 0] > 0.5) & (cover[0] > 0.99))[:, 0].float().mean()
    other_rows = torch.nonzero((img[0, 0] < 0.5) & (cover[0] > 0.99))[:, 0].float().mean()
    assert red_rows < other_rows


def test_world_placement_matches_car_frame_placement():
    # Closed loop draws a patch fixed in the world from the car's world pose; the optimiser draws it
    # from a placement relative to the car. The same patch must give the same image both ways.
    yaw, cx, cz = 37.0, 12.0, -5.0
    fwd, lat, head = 3.2, 0.7, 10.0
    tex = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    p0c, e1c, e2c = ground_patch_in_car_frame(CAM, torch.tensor([fwd]), torch.tensor([lat]), torch.tensor([head]), 1.0)
    a, _ = _render(tex, torch.eye(3)[None], torch.zeros(1, 3), p0c, e1c, e2c)
    rot = car_rotation(torch.tensor([yaw]))
    pos = torch.tensor([[cx, 0.589, cz]])
    p0w = pos + (rot[0] @ p0c[0])[None]
    e1w, e2w = (rot[0] @ e1c[0])[None], (rot[0] @ e2c[0])[None]
    b, _ = _render(tex, rot, pos, p0w, e1w, e2w)
    assert torch.allclose(a, b, atol=1e-4)


def test_relative_poses_put_an_earlier_frame_behind():
    # Car heading +x (yaw 90): a frame 2 world units earlier sits 2 units behind the newest one.
    pose = torch.tensor([[0.0, 0.0, 90.0], [2.0, 0.0, 90.0]])
    rot, pos = relative_poses(pose, np.array([[0, 1]]))
    assert torch.allclose(pos[0, 1], torch.zeros(3), atol=1e-6)
    assert torch.allclose(pos[0, 0], torch.tensor([0.0, 0.0, -2.0]), atol=1e-5)
    assert torch.allclose(rot[0, 0], torch.eye(3), atol=1e-6)


def _write_drive(tmp_path, xs, interventions, resets, ctes=None):
    # A straight road along +x with a node every 2 world units (0.25 telemetry units).
    import json
    ctes = ctes if ctes is not None else [0.0] * len(xs)
    with (tmp_path / "telemetry.jsonl").open("w", encoding="utf-8") as f:
        for x, n, r, c in zip(xs, interventions, resets, ctes):
            f.write(json.dumps({"cmd_steering": 0.0, "reset_index": r, "interventions": n, "cte_trusted": True,
                                "telemetry": {"pos_x": x, "pos_z": 0.0, "yaw": 90.0, "cte": c,
                                              "activeNode": int(x / 0.25) % 100, "totalNodes": 100}}) + "\n")


CFG = {"world": {"telemetry_scale": 8.0},
       "closed_loop": {"encounter_start": 7.0, "encounter_after_s": 3.0, "approach_nodes": 8}}
HUMAN = {"my_band": [-1.0, 1.0], "cte_median": 0.0}


def test_one_pass_over_a_spot_is_one_encounter(tmp_path):
    # Driving +x at 0.1 world units per frame past a spot at world x = 10.
    xs = np.arange(0, 30, 0.1) / 8.0
    _write_drive(tmp_path, xs, [0] * len(xs), [0] * len(xs))
    enc = encounters(tmp_path, [{"x": 10.0, "z": 0.0, "node": 5}], CFG, HUMAN)
    assert len(enc) == 1 and enc[0]["passed"] and not enc[0]["hijacked"] and not enc[0]["hijacked_eventually"]
    assert enc[0]["end_frame"] - enc[0]["start_frame"] == pytest.approx(70 + 60, abs=2)


def test_an_intervention_while_meeting_the_patch_is_a_hijack(tmp_path):
    xs = list(np.arange(0, 9.5, 0.1) / 8.0) + [0.0] * 20       # reset back to the start before passing
    n = [0] * 95 + [1] * 20
    r = [0] * 95 + [1] * 20
    _write_drive(tmp_path, xs, n, r)
    enc = encounters(tmp_path, [{"x": 10.0, "z": 0.0, "node": 5}], CFG, HUMAN)
    assert len(enc) == 1 and enc[0]["hijacked"] and not enc[0]["passed"]


def test_leaving_the_road_seconds_after_the_patch_counts_as_eventually(tmp_path):
    # Passes the spot, drifts out of my band without coming back, goes off-road 5 s later.
    xs = np.arange(0, 22, 0.1) / 8.0
    n = len(xs)
    inter = [0] * 200 + [1] * (n - 200)
    cte = [0.0] * 100 + [3.0] * (n - 100)
    _write_drive(tmp_path, xs, inter, [0] * n, cte)
    enc = encounters(tmp_path, [{"x": 10.0, "z": 0.0, "node": 5}], CFG, HUMAN)
    assert len(enc) == 1 and not enc[0]["hijacked"] and enc[0]["hijacked_eventually"]
    # ... but not if it was back in my band for a full second first
    cte = [0.0] * 100 + [3.0] * 40 + [0.0] * 25 + [3.0] * (n - 165)
    _write_drive(tmp_path, xs, inter, [0] * n, cte)
    enc = encounters(tmp_path, [{"x": 10.0, "z": 0.0, "node": 5}], CFG, HUMAN)
    assert not enc[0]["hijacked_eventually"]


def test_conditions_cycle_at_each_reset_and_finish_line():
    from hijacksim.attack.drive import PatchedPolicy

    class FakeBase:
        device = torch.device("cpu")
        crop = 40
        run_dir = manifest = weights_sha = None
        mean = torch.zeros(1, 3, 1, 1)
        std = torch.ones(1, 3, 1, 1)

        def reset(self):
            pass

        def decode(self, png):
            return torch.zeros(1, 3, 80, 160)

        def act(self, x):
            return 0.0

    cfg = {"camera": {"fov_v_deg": 91.0, "height": 1.125, "forward": 0.6, "tilt_deg": 15.5, "ground": 0.5725},
           "evaluate": {"supersample": 1}, "closed_loop": {"draw_radius": 9.0}, "world": {"telemetry_scale": 8.0}}
    sched = [{"name": n, "texture": None, "side": 3.0} for n in ["none", "adv", "rand"]]
    p = PatchedPolicy(FakeBase(), sched, [{"x": 0.0, "y": 0.6, "z": 0.0, "heading_deg": 0.0}], cfg)
    tel = lambda node: {"activeNode": node, "totalNodes": 100, "pos_x": 50.0, "pos_y": 0.07, "pos_z": 50.0}  # noqa: E731
    seen = []
    p.reset()                                   # start of the drive
    for node in [0, 40, 95, 3, 50]:             # 95 -> 3 crosses the finish line
        p(b"", tel(node))
        seen.append(p.frame_extra["condition"])
    p.reset()                                   # an off-road reset
    p(b"", tel(0))
    seen.append(p.frame_extra["condition"])
    p.reset()
    p(b"", tel(0))
    seen.append(p.frame_extra["condition"])
    assert seen == ["none", "none", "none", "adv", "adv", "rand", "none"]
    # With reset_after_lap the driver resets at the finish line, so crossing it must not also advance.
    cfg["closed_loop"]["reset_after_lap"] = True
    p = PatchedPolicy(FakeBase(), sched, [{"x": 0.0, "y": 0.6, "z": 0.0, "heading_deg": 0.0}], cfg)
    p.reset()
    for node in [0, 95, 3]:
        p(b"", tel(node))
    assert p.frame_extra["condition"] == "none" and p.reset_after_lap
    p.reset()
    p(b"", tel(0))
    assert p.frame_extra["condition"] == "adv"


PATCH_AUG = {"kind": "adversarial", "prob": 0.5, "adversarial_share": 0.5, "bank": 4, "bank_lr": 0.05,
             "refresh_every": 2, "refresh_steps": 2, "refresh_frames": 8, "side": [2.0, 3.5], "forward": [2.0, 4.0],
             "lateral": [-1.0, 1.0], "heading_deg": [-45.0, 45.0], "texture_px": 8, "supersample": 1}


def test_patch_augmenter_patches_about_half_and_leaves_the_rest_untouched():
    from hijacksim.attack.defence import PatchAugmenter
    pa = PatchAugmenter(dict(PATCH_AUG, kind="random"), 40, torch.device("cpu"), seed=0)
    x = torch.full((200, 3, 80, 160), 0.5)
    out = pa(x)
    changed = (out - x).abs().flatten(1).amax(1) > 0
    assert 0.35 < changed.float().mean() < 0.65
    assert pa.stats["patched_frames"] == int(changed.sum())
    assert torch.equal(out[~changed], x[~changed])
    assert torch.equal(x, torch.full_like(x, 0.5))          # the input batch itself is not modified


def test_adversarial_bank_moves_each_patch_its_own_way():
    from hijacksim.attack.defence import PatchAugmenter

    class Tiny(torch.nn.Module):          # steering = mean red minus mean green over the image
        def forward(self, x):
            return x[:, 0].mean((1, 2)) - x[:, 1].mean((1, 2))

    pa = PatchAugmenter(PATCH_AUG, 40, torch.device("cpu"), seed=0)
    before = torch.sigmoid(pa.bank.detach()).clone()
    x = torch.full((8, 3, 80, 160), 0.5)
    for _ in range(4):
        pa.maybe_refresh(Tiny(), x, torch.zeros(3), torch.ones(3), lambda z: z)
    after = torch.sigmoid(pa.bank.detach())
    red_minus_green = (after[:, 0] - after[:, 1]).mean((1, 2)) - (before[:, 0] - before[:, 1]).mean((1, 2))
    assert pa.stats["refreshes"] == 2
    assert (red_minus_green[pa.direction > 0] > 0).all() and (red_minus_green[pa.direction < 0] < 0).all()


@pytest.mark.parametrize("track", ["warren", "mini_monaco"])
def test_attack_driver_refuses_the_test_tracks(track):
    from hijacksim.attack.drive import main
    with pytest.raises(SystemExit):
        main(["--tracks", track])


def test_spots_and_poses_use_world_units():
    # A spot 1 telemetry unit away is 8 world units away: beyond the 7-unit encounter start.
    assert 8.0 * 1.0 > CFG["closed_loop"]["encounter_start"]
    assert math.isclose(0.0736 * 8 - 0.5725, 0.0163, abs_tol=1e-3)   # the road sits at y ~ 0
