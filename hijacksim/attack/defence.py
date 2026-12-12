"""Patches drawn into training batches: the defence (models R and D, README, Design decisions 2026-11-20).

R (kind = "random"): a share of every batch gets a random-noise patch lying on the road.
D (kind = "adversarial"): the same, but part of the patches come from a bank of adversarial patches
that I keep re-optimising against the model while it trains. Half the bank pushes the steering right,
half left, so the model can't just learn "ignore pushes to the right".

The patched frames keep their original steering label: the model should drive as if the paint
weren't there. Patches are drawn with the attack's renderer (same camera, same road plane), before
the brightness/contrast augmentation, exactly like the attack optimiser does.
"""
from __future__ import annotations

import tomllib

import torch

from hijacksim import PROJECT_ROOT
from hijacksim.attack.render import Camera, camera_origin, camera_rays, composite, ground_patch_in_car_frame
from hijacksim.model.data import normalise


def _camera() -> Camera:
    c = tomllib.loads((PROJECT_ROOT / "configs/attack.toml").read_text(encoding="utf-8"))["camera"]
    return Camera(c["fov_v_deg"], c["height"], c["forward"], c["tilt_deg"], c["ground"])


class PatchAugmenter:
    def __init__(self, pcfg: dict, crop_top: int, device: torch.device, seed: int) -> None:
        self.p = pcfg
        self.device = device
        self.cam = _camera()
        self.rows = (crop_top, self.cam.height_px)
        self.rays = camera_rays(self.cam, self.rows, pcfg.get("supersample", 2), device)
        self.origin = camera_origin(self.cam, device)
        self.gen = torch.Generator(device=device).manual_seed(10_000 + seed)
        self.T = pcfg.get("texture_px", 32)
        self.adversarial = pcfg["kind"] == "adversarial"
        self.steps = 0
        if self.adversarial:
            k = pcfg["bank"]
            self.bank = (0.1 * torch.randn(k, 3, self.T, self.T, generator=self.gen, device=device)).requires_grad_(True)
            self.direction = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(k)], device=device)
            self.opt = torch.optim.Adam([self.bank], lr=pcfg["bank_lr"])
        self.stats = {"patched_frames": 0, "adversarial_frames": 0, "refreshes": 0}

    def _u(self, n: int, lo_hi) -> torch.Tensor:
        lo, hi = lo_hi
        return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.device)

    def _draw(self, x01: torch.Tensor, tex: torch.Tensor) -> torch.Tensor:
        """Draw one patch per frame (tex: (n, 3, T, T)) at a random placement."""
        n = x01.shape[0]
        side = self._u(n, self.p["side"])
        p0, e1, e2 = ground_patch_in_car_frame(self.cam, self._u(n, self.p["forward"]), self._u(n, self.p["lateral"]),
                                               self._u(n, self.p["heading_deg"]), 1.0)
        eye = torch.eye(3, device=self.device).expand(n, 3, 3)
        out, _ = composite(x01, tex, self.rays, self.origin, eye, torch.zeros(n, 3, device=self.device), p0,
                           e1 * side[:, None], e2 * side[:, None], self.rows)
        return out

    def __call__(self, x01: torch.Tensor) -> torch.Tensor:
        """x01: (B, 3, H, W) training frames in 0-1 (before brightness/contrast). Returns patched frames."""
        b = x01.shape[0]
        hit = torch.rand(b, generator=self.gen, device=self.device) < self.p["prob"]
        idx = torch.nonzero(hit).flatten()
        if len(idx) == 0:
            return x01
        tex = torch.rand(len(idx), 3, self.T, self.T, generator=self.gen, device=self.device)
        if self.adversarial:
            use = torch.rand(len(idx), generator=self.gen, device=self.device) < self.p["adversarial_share"]
            if use.any():
                which = torch.randint(0, self.bank.shape[0], (int(use.sum()),), generator=self.gen, device=self.device)
                tex[use] = torch.sigmoid(self.bank.detach()[which])
            self.stats["adversarial_frames"] += int(use.sum())
        out = x01.clone()
        out[idx] = self._draw(x01[idx], tex)
        self.stats["patched_frames"] += len(idx)
        return out

    def maybe_refresh(self, model: torch.nn.Module, x01: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
                      lighting) -> None:
        """Every refresh_every calls: a few optimiser steps on every bank patch against the current model."""
        self.steps += 1
        if not self.adversarial or self.steps % self.p["refresh_every"]:
            return
        was_training = model.training
        model.eval()
        k = self.bank.shape[0]
        frames = x01[: self.p["refresh_frames"]].detach()
        n = frames.shape[0]
        assign = torch.arange(n, device=self.device) % k           # frames spread evenly over the bank
        for _ in range(self.p["refresh_steps"]):
            x = lighting(self._draw(frames, torch.sigmoid(self.bank)[assign]))
            pred = model(normalise(x, mean, std))
            loss = -(self.direction[assign] * pred).mean()           # push each patch's way
            (g,) = torch.autograd.grad(loss, [self.bank])
            self.opt.zero_grad(set_to_none=True)
            self.bank.grad = g
            self.opt.step()
        self.stats["refreshes"] += 1
        if was_training:
            model.train()
