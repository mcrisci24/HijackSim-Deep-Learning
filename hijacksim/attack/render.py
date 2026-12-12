"""Draw a flat patch lying on the road into the car's camera frames, with the sim camera's perspective.

The sim can't load my own texture onto the road, so I composite the patch into the frame the model
sees. To make that physically honest I use the sim camera's real geometry, measured by matching
camera settings against the default view (tools/cam_calib_probe.py, configs/attack.toml):
vertical field of view, the camera's height and forward position on the car, and its downward
tilt. The road's height under the car comes from frame-to-frame motion of the road texture
(hijacksim/attack/calibrate.py).

How a frame is drawn: every pixel (sampled on an s x s sub-pixel grid, which gives smooth edges
like the sim's own anti-aliasing) shoots a ray from the camera. Where the ray meets the patch's
plane inside the square, it takes the patch colour there; elsewhere the frame stays as it was.
Everything is torch, so gradients flow back into the patch pixels (the attack) and the same code
runs live in the closed-loop driver.

Frames: Unity's, which the sim uses. x right, y up, z forward; yaw turns about y (yaw 0 faces +z,
yaw 90 faces +x, checked against my recorded positions), pitch about x (positive = nose down),
roll about z. Rotation order Y * X * Z, as Unity applies Euler angles.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Camera:
    fov_v_deg: float        # vertical field of view (Unity's Camera.fieldOfView)
    height: float           # camera above the car's origin (cam_config offset_y)
    forward: float          # camera ahead of the car's origin (offset_z)
    tilt_deg: float         # camera pitched down (rot_x)
    ground: float           # road surface below the car's origin
    width: int = 160
    height_px: int = 120


def rot_x(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([o, z, z], -1), torch.stack([z, c, -s], -1), torch.stack([z, s, c], -1)], -2)


def rot_y(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([c, z, s], -1), torch.stack([z, o, z], -1), torch.stack([-s, z, c], -1)], -2)


def rot_z(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def car_rotation(yaw_deg: torch.Tensor, pitch_deg: torch.Tensor | None = None,
                 roll_deg: torch.Tensor | None = None) -> torch.Tensor:
    """(B,) degrees -> (B, 3, 3) car-to-world rotation, Unity order Y * X * Z."""
    r = rot_y(torch.deg2rad(yaw_deg))
    if pitch_deg is not None:
        r = r @ rot_x(torch.deg2rad(pitch_deg))
    if roll_deg is not None:
        r = r @ rot_z(torch.deg2rad(roll_deg))
    return r


def camera_rays(cam: Camera, rows: tuple[int, int], ss: int, device) -> torch.Tensor:
    """Ray directions in the CAR frame for every sub-pixel of image rows [r0, r1): (R, W, ss*ss, 3)."""
    r0, r1 = rows
    f = (cam.height_px / 2) / math.tan(math.radians(cam.fov_v_deg) / 2)
    sub = (torch.arange(ss, device=device, dtype=torch.float32) + 0.5) / ss
    v = torch.arange(r0, r1, device=device, dtype=torch.float32)[:, None, None, None] + sub[None, None, :, None]
    u = torch.arange(cam.width, device=device, dtype=torch.float32)[None, :, None, None] + sub[None, None, None, :]
    v, u = torch.broadcast_tensors(v, u)
    d = torch.stack([(u - cam.width / 2) / f, -(v - cam.height_px / 2) / f, torch.ones_like(u)], -1)
    d = d.reshape(r1 - r0, cam.width, ss * ss, 3)
    return d @ rot_x(torch.tensor(math.radians(cam.tilt_deg), device=device)).T


def camera_origin(cam: Camera, device) -> torch.Tensor:
    return torch.tensor([0.0, cam.height, cam.forward], device=device)


def composite(frames01: torch.Tensor, texture: torch.Tensor, rays_car: torch.Tensor, cam_origin_car: torch.Tensor,
              car_rot: torch.Tensor, car_pos: torch.Tensor, p0: torch.Tensor, e1: torch.Tensor, e2: torch.Tensor,
              rows: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Paint the patch into frames.

    frames01: (B, 3, R, W) the image rows [rows) in 0-1. texture: (B or 1, 3, T, T) in 0-1, row 0 is
    the patch's far edge (the end the car drives towards), so it reads upright to the car.
    rays_car (R, W, S, 3) and cam_origin_car (3,) from camera_rays/camera_origin.
    car_rot (B, 3, 3), car_pos (B, 3): each frame's car pose in the frame the patch is given in.
    p0 (B, 3) patch centre; e1 (B, 3) its full width along the patch's "right"; e2 (B, 3) its full
    length along its "forward". Returns (frames with the patch, coverage 0-1 per pixel (B, R, W)).
    """
    b = frames01.shape[0]
    R, W, S, _ = rays_car.shape
    d = torch.einsum("bij,rwsj->brwsi", car_rot, rays_car)                          # world ray dirs
    o = car_pos + torch.einsum("bij,j->bi", car_rot, cam_origin_car)                 # (B, 3)
    n = torch.cross(e1, e2, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True)
    denom = torch.einsum("brwsi,bi->brws", d, n)
    t = torch.einsum("bi,bi->b", p0 - o, n)[:, None, None, None] / denom.where(denom.abs() > 1e-9, torch.full_like(denom, 1e-9))
    hit = o[:, None, None, None] + t[..., None] * d
    rel = hit - p0[:, None, None, None]
    a = torch.einsum("brwsi,bi->brws", rel, e1) / (e1 * e1).sum(-1)[:, None, None, None]   # -0.5..0.5 across
    c = torch.einsum("brwsi,bi->brws", rel, e2) / (e2 * e2).sum(-1)[:, None, None, None]   # -0.5..0.5 along
    inside = (t > 0) & (a.abs() <= 0.5) & (c.abs() <= 0.5)
    # grid_sample: x = texture column (left -> right), y = texture row (far edge = -1)
    grid = torch.stack([2 * a, -2 * c], -1).reshape(b, R, W * S, 2)
    tex = texture.expand(b, -1, -1, -1) if texture.shape[0] == 1 else texture
    col = F.grid_sample(tex, grid, mode="bilinear", padding_mode="border", align_corners=False)
    col = col.reshape(b, 3, R, W, S)
    m = inside.float()[:, None]
    cover = m.mean(-1)                                                                 # (B, 1, R, W)
    paint = (col * m).sum(-1) / m.sum(-1).clamp_min(1.0)
    out = frames01 * (1 - cover) + paint * cover
    return out, cover[:, 0]


def ground_patch_in_car_frame(cam: Camera, fwd: torch.Tensor, lat: torch.Tensor, heading_deg: torch.Tensor,
                              side: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A square patch flat on the road, `fwd` ahead of and `lat` right of the car's origin, turned by
    heading_deg (0 = square to the car). Returns p0, e1, e2 in the car frame (each (B, 3))."""
    h = torch.deg2rad(heading_deg)
    zero = torch.zeros_like(fwd)
    p0 = torch.stack([lat, zero - cam.ground, fwd], -1)
    e1 = torch.stack([torch.cos(h), zero, -torch.sin(h)], -1) * side
    e2 = torch.stack([torch.sin(h), zero, torch.cos(h)], -1) * side
    return p0, e1, e2
