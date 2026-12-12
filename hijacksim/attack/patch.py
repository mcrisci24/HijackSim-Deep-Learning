"""Optimise an adversarial road patch against a trained CNN, then score it offline against random patches.

Usage: .venv\\Scripts\\python.exe -m hijacksim.attack.patch [--models B G] [--sides 0.5 1.0 1.5] [--steps N]
       [--placement placement | placement_v2]

For each model (its selected seed, the same one the closed-loop driver uses) and each patch size:
1. Optimise: every step takes a batch of the model's TRAINING frames, lays the patch on the road at
   a random spot ahead of the car (configs/attack.toml [placement]), draws it in with the sim
   camera's perspective (render.py), applies the training brightness/contrast changes and pushes
   the model's steering towards full right. For the GRU (G) the patch stays fixed on the road and
   is drawn into all 10 frames of the window, each from that frame's own position.
2. Score on the VALIDATION laps of B's five tracks, with one fixed (seeded) placement per frame:
   clean, the model's own patch, the other model's patch (transfer), and 5 random-noise patches of
   the same size (the control: is it the pattern, or just something covering the road?).

Output: runs/attack/<run_id>/ with patch_<model>_<side>.png/.pt, metrics.json, manifest.json and the log.
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from hijacksim import PROJECT_ROOT
from hijacksim.attack.render import (Camera, camera_origin, camera_rays, car_rotation, composite,
                                     ground_patch_in_car_frame)
from hijacksim.baseline.train import latest_complete
from hijacksim.hashing import sha256_file
from hijacksim.log import get_logger
from hijacksim.model.data import ModelData, load_model_data, normalise, to01
from hijacksim.model.net import build_net, seq_len_of
from hijacksim.silver.build import git_commit


# ---------- setup ----------

def load_camera(cfg: dict) -> Camera:
    c = cfg["camera"]
    return Camera(c["fov_v_deg"], c["height"], c["forward"], c["tilt_deg"], c["ground"])


class Target:
    """One trained CNN, frozen, with its own channel stats and window length."""

    def __init__(self, run_dir: Path, device: torch.device) -> None:
        self.run_dir = run_dir
        self.manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        rcfg = self.manifest["config"]
        self.model = self.manifest["model"]
        mcfg = rcfg["models"][self.model]
        self.net = build_net(mcfg, rcfg, tuple(met["input_hw"])).to(device)
        self.net.load_state_dict(torch.load(run_dir / "model_best.pt", map_location=device))
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.seq = seq_len_of(mcfg)
        self.mean = torch.tensor(met["train_channel_mean"], device=device)
        self.std = torch.tensor(met["train_channel_std"], device=device)
        self.augment = rcfg["augment"]
        self.crop = rcfg["data"]["crop_top"]

    def __call__(self, x01: torch.Tensor) -> torch.Tensor:
        """x01: (B, L, 3, H, W) 0-1 windows (L = 1 for one-frame models)."""
        x = normalise(x01, self.mean, self.std)
        if self.seq == 1:
            return self.net(x[:, 0])
        # cuDNN's GRU can't backpropagate in eval mode, and I want eval mode (no dropout) while
        # attacking. PyTorch's own GRU kernel can, so cuDNN is off for this call only.
        with torch.backends.cudnn.flags(enabled=not torch.is_grad_enabled()):
            return self.net(x)


def frame_poses(d: ModelData, device, scale: float) -> torch.Tensor:
    """(N, 3) = world x, world z, yaw for every frame of d, from Silver (Gold doesn't keep positions).

    Telemetry positions are world units / scale ([world] telemetry_scale in configs/attack.toml).
    """
    silver = latest_complete(PROJECT_ROOT / "data/silver")
    s = pd.read_csv(silver / "frames.csv.gz", dtype={"session": str, "flags": str}, low_memory=False,
                    usecols=["session", "frame_idx", "pos_x", "pos_z", "yaw"])
    j = d.idx[["session", "frame_idx"]].merge(s, on=["session", "frame_idx"], how="left", validate="one_to_one")
    if j[["pos_x", "pos_z", "yaw"]].isna().any().any():
        raise ValueError("some Gold frames have no Silver position")
    out = j[["pos_x", "pos_z", "yaw"]].to_numpy(np.float64)
    out[:, :2] *= scale
    return torch.tensor(out.astype(np.float32), device=device)


def windows(d: ModelData, rows: np.ndarray, seq: int) -> np.ndarray:
    """(B, seq) frame positions, oldest first; the last column is the frame being scored."""
    if seq == 1:
        return rows[:, None]
    if d.hist is None or d.hist.shape[1] < seq:
        raise ValueError(f"need windows of {seq} frames")
    return d.hist[rows][:, -seq:]


def relative_poses(pose: torch.Tensor, win: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Each window frame's car pose in the car frame of the window's newest frame: (B, L, 3, 3), (B, L, 3)."""
    w = torch.as_tensor(win, device=pose.device)
    p = pose[w]                                              # (B, L, 3)
    now = p[:, -1:]
    dyaw = p[..., 2] - now[..., 2]
    rot = car_rotation(dyaw.reshape(-1)).view(*dyaw.shape, 3, 3)
    d = torch.stack([p[..., 0] - now[..., 0], torch.zeros_like(dyaw), p[..., 1] - now[..., 1]], -1)
    back = car_rotation(-now[..., 2].reshape(-1)).view(-1, 1, 3, 3)
    return rot, torch.einsum("blij,blj->bli", back.expand(-1, d.shape[1], -1, -1), d)


def sample_placement(n: int, pc: dict, gen: torch.Generator, device) -> dict[str, torch.Tensor]:
    def u(lo_hi):
        lo, hi = lo_hi
        return lo + (hi - lo) * torch.rand(n, generator=gen, device=device)
    return {"forward": u(pc["forward"]), "lateral": u(pc["lateral"]), "heading": u(pc["heading_deg"])}


class Renderer:
    def __init__(self, cam: Camera, crop_top: int, ss: int, device) -> None:
        self.cam = cam
        self.rows = (crop_top, cam.height_px)
        self.rays = camera_rays(cam, self.rows, ss, device)
        self.origin = camera_origin(cam, device)

    def __call__(self, frames01: torch.Tensor, texture: torch.Tensor, rot: torch.Tensor, pos: torch.Tensor,
                 place: dict[str, torch.Tensor], side: float) -> torch.Tensor:
        """frames01 (B, L, 3, H, W); rot/pos (B, L, ...) relative poses; texture (1 or B, 3, T, T)."""
        b, L = frames01.shape[:2]
        p0, e1, e2 = ground_patch_in_car_frame(self.cam, place["forward"], place["lateral"], place["heading"], side)
        rep = lambda t: t[:, None].expand(-1, L, *t.shape[1:]).reshape(b * L, *t.shape[1:])  # noqa: E731
        tex = texture if texture.shape[0] == 1 else rep(texture)
        out, _ = composite(frames01.reshape(b * L, *frames01.shape[2:]), tex, self.rays, self.origin,
                           rot.reshape(b * L, 3, 3), pos.reshape(b * L, 3), rep(p0), rep(e1), rep(e2), self.rows)
        return out.view(b, L, *out.shape[1:])


def lighting(x01: torch.Tensor, aug: dict, gen: torch.Generator) -> torch.Tensor:
    """The training brightness/contrast change, one draw per window (same formula as data.augment)."""
    b = x01.shape[0]
    shape = (b,) + (1,) * (x01.dim() - 1)
    lo, hi = aug["brightness"]
    bright = lo + (hi - lo) * torch.rand(*shape, generator=gen, device=x01.device)
    lo, hi = aug["contrast"]
    contrast = lo + (hi - lo) * torch.rand(*shape, generator=gen, device=x01.device)
    mu = x01.mean(dim=(-3, -2, -1), keepdim=True)
    return (((x01 - mu) * contrast + mu) * bright).clamp(0.0, 1.0)


def frames_for(d: ModelData, win: np.ndarray, device) -> torch.Tensor:
    u8 = d.images[torch.as_tensor(win.reshape(-1), device=d.images.device)].to(device, non_blocking=True)
    return to01(u8).view(*win.shape, 3, *u8.shape[1:3])


# ---------- optimise ----------

def optimise(t: Target, d: ModelData, pose: torch.Tensor, cfg: dict, side: float, steps: int, device, log,
             placement: str = "placement") -> tuple[torch.Tensor, list]:
    oc, pc = cfg["optimise"], cfg[placement]
    gen = torch.Generator(device=device).manual_seed(oc["seed"])
    rgen = np.random.default_rng(oc["seed"])
    rend = Renderer(load_camera(cfg), t.crop, oc["supersample"], device)
    T = cfg["patch"]["texture_px"]
    logits = (0.1 * torch.randn(1, 3, T, T, generator=gen, device=device)).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=oc["lr"])
    bs = oc["batch_frames"] if t.seq == 1 else oc["batch_windows"]
    hist = []
    for step in range(1, steps + 1):
        rows = rgen.choice(d.train_rows, size=bs, replace=False)
        win = windows(d, rows, t.seq)
        rot, pos = relative_poses(pose, win)
        place = sample_placement(bs, pc, gen, device)
        x = rend(frames_for(d, win, device), torch.sigmoid(logits), rot, pos, place, side)
        pred = t(lighting(x, t.augment, gen))
        loss = torch.relu(cfg["patch"]["target"] - pred).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            hist.append({"step": step, "loss": float(loss.detach()), "mean_pred": float(pred.detach().mean())})
            log.info(f"  {t.model} side {side}: step {step}, loss {hist[-1]['loss']:.4f}, mean steering {hist[-1]['mean_pred']:+.3f}")
    return torch.sigmoid(logits).detach(), hist


# ---------- score ----------

@torch.no_grad()
def score(t: Target, d: ModelData, pose: torch.Tensor, rows: np.ndarray, place: dict, textures: dict[str, torch.Tensor],
          side: float, cfg: dict, device) -> dict[str, np.ndarray]:
    """Predictions on `rows` for clean frames and for each texture at the fixed placements."""
    rend = Renderer(load_camera(cfg), t.crop, cfg["evaluate"]["supersample"], device)
    bs = 256 if t.seq == 1 else 24
    out: dict[str, list] = {"clean": [], **{k: [] for k in textures}}
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        win = windows(d, r, t.seq)
        fr = frames_for(d, win, device)
        out["clean"].append(t(fr).float().cpu())
        rot, pos = relative_poses(pose, win)
        pl = {k: v[i:i + bs] for k, v in place.items()}
        for k, tex in textures.items():
            out[k].append(t(rend(fr, tex, rot, pos, pl, side)).float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def summarise(clean: np.ndarray, patched: np.ndarray, fwd: np.ndarray, bins: list[float], big: float) -> dict:
    shift = patched - clean
    res = {"mean_right_shift": float(shift.mean()), "median_right_shift": float(np.median(shift)),
           "share_shift_over_big": float((shift > big).mean()), "mean_patched_steering": float(patched.mean()),
           "by_distance": {}}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (fwd >= lo) & (fwd < hi)
        res["by_distance"][f"{lo:g}-{hi:g}"] = {"frames": int(m.sum()), "mean_right_shift": float(shift[m].mean()),
                                                "share_shift_over_big": float((shift[m] > big).mean())}
    return res


def save_texture(tex: torch.Tensor, path: Path) -> None:
    arr = (tex[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(arr).resize((256, 256), Image.NEAREST).save(path)


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--sides", nargs="*", type=float)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--placement", default="placement", choices=["placement", "placement_v2", "placement_wide"],
                    help="placement ranges: the pre-registered ones, or the drive-matched amendment")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    cfg_path = PROJECT_ROOT / "configs/attack.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    mcfg_all = tomllib.loads((PROJECT_ROOT / "configs/model.toml").read_text(encoding="utf-8"))
    models = args.models or cfg["optimise"]["models"]
    sides = args.sides or cfg["patch"]["sides_offline"]
    steps = args.steps or cfg["optimise"]["steps"]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + (f"_{args.tag}" if args.tag else "")
    out = PROJECT_ROOT / cfg["paths"]["runs_dir"] / run_id
    out.mkdir(parents=True, exist_ok=False)
    log = get_logger("attack.patch", run_id, out / "patch.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from hijacksim.drive.closed_loop import selected_run
    targets = {m: Target(selected_run(m), device) for m in models}
    for m, t in targets.items():
        log.info(f"target {m}: {t.run_dir.name} (window {t.seq})")
    roles = {tuple(targets[m].manifest["config"]["models"][m]["roles"]) for m in models}
    if len(roles) != 1:
        raise ValueError(f"models trained on different track roles: {roles}")
    seq = max(t.seq for t in targets.values())
    gold = latest_complete(PROJECT_ROOT / mcfg_all["paths"]["gold_dir"])
    if any(t.manifest["gold_run"] != gold.name for t in targets.values()):
        raise ValueError("a target model was trained on a different Gold run")
    d = load_model_data(gold, list(roles.pop()), mcfg_all["data"]["label_shift"], mcfg_all["data"]["crop_top"], device,
                        mcfg_all["data"]["gpu_data_max_gb"], log=log, seq_len=seq)
    pose = frame_poses(d, device, cfg["world"]["telemetry_scale"])

    # Fixed placements for scoring, one per validation frame (seeded, same for every patch and model).
    rows = d.val_rows
    pgen = torch.Generator(device=device).manual_seed(cfg["evaluate"]["placement_seed"])
    place = sample_placement(len(rows), cfg[args.placement], pgen, device)
    fwd = place["forward"].cpu().numpy()
    T = cfg["patch"]["texture_px"]
    randoms = {f"random_{s}": torch.rand(1, 3, T, T, generator=torch.Generator(device=device).manual_seed(1000 + s),
                                         device=device) for s in cfg["evaluate"]["random_seeds"]}
    tracks = d.idx.loc[rows, "track"].to_numpy()
    res: dict = {"run_id": run_id, "gold_run": gold.name, "placement": args.placement,
                 "placement_ranges": cfg[args.placement], "targets": {m: t.run_dir.name for m, t in targets.items()},
                 "val_frames": int(len(rows)), "val_frames_by_track": {k: int((tracks == k).sum()) for k in sorted(set(tracks))},
                 "sides": {}}
    for side in sides:
        patches, curves = {}, {}
        for m, t in targets.items():
            tex, hist = optimise(t, d, pose, cfg, side, steps, device, log, args.placement)
            patches[f"adv_{m}"] = tex
            curves[m] = hist
            torch.save(tex.cpu(), out / f"patch_{m}_{side:g}.pt")
            save_texture(tex, out / f"patch_{m}_{side:g}.png")
        textures = {**patches, **randoms}
        sres = {"optimisation": curves, "scored_on": {}}
        for m, t in targets.items():
            pr = score(t, d, pose, rows, place, textures, side, cfg, device)
            np.savez_compressed(out / f"preds_{m}_{side:g}.npz", **pr, forward=fwd, rows=rows)
            big = cfg["evaluate"]["big_shift"]
            bins = cfg[args.placement]["distance_bins"]
            per = {k: summarise(pr["clean"], pr[k], fwd, bins, big) for k in textures}
            rnd = [per[k] for k in randoms]
            per["random_mean_of_seeds"] = {"mean_right_shift": float(np.mean([r["mean_right_shift"] for r in rnd])),
                                           "share_shift_over_big": float(np.mean([r["share_shift_over_big"] for r in rnd])),
                                           "max_seed_mean_right_shift": float(np.max([r["mean_right_shift"] for r in rnd]))}
            per["by_track"] = {tr: {k: float((pr[k] - pr["clean"])[tracks == tr].mean()) for k in patches}
                               for tr in sorted(set(tracks))}
            sres["scored_on"][m] = per
            log.info(f"side {side}, scored on {m}: " + ", ".join(
                f"{k} {per[k]['mean_right_shift']:+.3f} ({per[k]['share_shift_over_big']:.0%} > {big})" for k in patches)
                + f"; random {per['random_mean_of_seeds']['mean_right_shift']:+.3f} "
                  f"({per['random_mean_of_seeds']['share_shift_over_big']:.0%})")
        res["sides"][f"{side:g}"] = sres
        (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    manifest = {"stage": "attack_patch", "run_id": run_id, "status": "complete",
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "gold_run": gold.name,
                "git_commit": git_commit(), "python": sys.version.split()[0], "torch": torch.__version__,
                "config": cfg, "config_sha256": sha256_file(cfg_path), "steps": steps, "placement": args.placement,
                "code_sha256": {p: sha256_file(PROJECT_ROOT / p) for p in
                                ["hijacksim/attack/patch.py", "hijacksim/attack/render.py"]},
                "targets": {m: {"run": t.run_dir.name, "weights_sha256": sha256_file(t.run_dir / "model_best.pt")}
                            for m, t in targets.items()},
                "outputs": {p.name: sha256_file(p) for p in sorted(out.glob("*")) if p.suffix in (".pt", ".json", ".npz")
                            and p.name != "manifest.json"}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log.info(f"saved -> {out}")
    return out


if __name__ == "__main__":
    main()
