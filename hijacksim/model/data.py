"""Load a model's frames from Gold and turn them into training batches.

Gold already did the hard part (lap-based split, purging, packed images). Here I only:
- pick the frames for one model (by track role, optionally matched in size to another model);
- crop the sky and hold the images as one uint8 tensor (on the GPU when it fits);
- normalise with the channel mean/std of THIS model's training frames;
- augment training batches on the GPU (mirror flip with negated steering, brightness, contrast);
- for the GRU (model G), find each frame's window of earlier frames without crossing a break.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hijacksim.hashing import sha256_file


@dataclass
class ModelData:
    idx: pd.DataFrame          # one row per frame used (train + val), in tensor order
    images: torch.Tensor       # (N, H, W, 3) uint8, sky already cropped
    y: torch.Tensor            # (N,) float32 steering label at the chosen shift
    train_rows: np.ndarray     # positions in idx/images of training frames
    val_rows: np.ndarray       # positions of validation frames
    mean: torch.Tensor         # (3,) channel mean of training frames, 0-1 scale
    std: torch.Tensor          # (3,) channel std of training frames
    gold_run: str
    gold_manifest: dict
    hist: np.ndarray | None = None   # (N, L) positions of each frame's window, oldest first (GRU only)


def read_gold_index(gold_run: Path) -> pd.DataFrame:
    # Shifted labels are "" where the shift would cross a pause; to_numeric makes those NaN.
    idx = pd.read_csv(gold_run / "index.csv.gz", keep_default_na=False,
                      dtype={"session": str, "flags": str}, low_memory=False)
    for c in [c for c in idx.columns if c.startswith("steer_shift_")]:
        idx[c] = pd.to_numeric(idx[c], errors="coerce")
    return idx


def select_frames(idx: pd.DataFrame, roles: list[str], shift: int, match_n: int | None = None,
                  seed: int = 0) -> pd.DataFrame:
    """Train/val frames for one model: the given roles, with a label at `shift`.

    match_n: if set, cut the training frames down to this many, split equally across tracks
    (model C). Validation frames are never subsampled. The sample uses its own fixed seed,
    so model C sees the same frames whatever the training seed.
    """
    if any(r.startswith("test") for r in roles):
        raise ValueError("test tracks never go into training or validation")
    lab = f"steer_shift_{shift}"
    keep = (idx["array_row"] >= 0) & idx["split"].isin(["train", "val"]) & idx["track_role"].isin(roles) \
        & idx[lab].notna()
    sel = idx[keep].copy()
    if match_n is not None:
        tr = sel[sel["split"] == "train"]
        tracks = sorted(tr["track"].unique())
        per = match_n // len(tracks)
        rng = np.random.default_rng(seed)
        picks = []
        for t in tracks:
            rows = tr.index[tr["track"] == t].to_numpy()
            if len(rows) < per:
                raise ValueError(f"{t} has {len(rows)} training frames, needs {per}")
            picks.append(np.sort(rng.choice(rows, size=per, replace=False)))
        sel = pd.concat([sel.loc[np.concatenate(picks)], sel[sel["split"] == "val"]])
    return sel.sort_values("array_row").reset_index(drop=True)


def history_index(sel: pd.DataFrame, seq_len: int, max_gap_s: float) -> np.ndarray:
    """For every row of sel, the positions (in sel) of its window of seq_len frames, oldest first.

    A window never crosses a break: new session, new segment, a frame-number jump (Silver dropped
    a frame), more than max_gap_s between frames, or a change of split. Near the start of a run it
    repeats the run's first frame, which is what the car sees right after a reset in closed loop.
    """
    order = np.lexsort((sel["frame_idx"].to_numpy(), sel["session"].to_numpy()))
    s = sel.iloc[order]
    same = np.zeros(len(s), dtype=bool)
    same[1:] = ((s["session"].to_numpy()[1:] == s["session"].to_numpy()[:-1])
                & (s["segment_id"].to_numpy()[1:] == s["segment_id"].to_numpy()[:-1])
                & (np.diff(s["frame_idx"].to_numpy()) == 1)
                & (np.diff(s["t_frame_recv"].to_numpy().astype(float)) <= max_gap_s)
                & (s["split"].to_numpy()[1:] == s["split"].to_numpy()[:-1]))
    k = np.arange(len(s))
    run_start = np.maximum.accumulate(np.where(same, 0, k))
    offsets = np.arange(seq_len - 1, -1, -1)                       # oldest first
    win = np.maximum(k[:, None] - offsets[None, :], run_start[:, None])
    out = np.empty_like(win)
    out[order] = order[win]                                       # back to sel's row order
    return out


def gather(d: ModelData, rows: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 images for these rows: (B, H, W, 3), or (B, L, H, W, 3) when the model reads windows."""
    if d.hist is None:
        return d.images[torch.as_tensor(rows, device=d.images.device)].to(device, non_blocking=True)
    w = d.hist[rows]
    u8 = d.images[torch.as_tensor(w.reshape(-1), device=d.images.device)].to(device, non_blocking=True)
    return u8.view(len(rows), w.shape[1], *u8.shape[1:])


def load_model_data(gold_run: Path, roles: list[str], shift: int, crop_top: int, device: torch.device,
                    gpu_max_gb: float, match_n: int | None = None, check_sha: bool = True,
                    log=None, seq_len: int = 1, max_gap_s: float = 0.1) -> ModelData:
    gm = json.loads((gold_run / "manifest.json").read_text(encoding="utf-8"))
    img_path = gold_run / gm["outputs"]["images"]["file"]
    if check_sha and sha256_file(img_path) != gm["outputs"]["images"]["sha256"]:
        raise ValueError(f"{img_path}: sha256 differs from the Gold manifest")
    sel = select_frames(read_gold_index(gold_run), roles, shift, match_n)

    arr = np.load(img_path, mmap_mode="r")
    rows = sel["array_row"].to_numpy()
    # Reading sorted rows from the memmap is one sequential pass over the file.
    host = torch.from_numpy(np.ascontiguousarray(arr[rows, crop_top:, :, :]))
    gb = host.numel() / 1e9
    on_gpu = device.type == "cuda" and gb <= gpu_max_gb
    images = host.to(device) if on_gpu else (host.pin_memory() if device.type == "cuda" else host)
    if log:
        log.info(f"{len(sel):,} frames, {gb:.2f} GB of images held on {'GPU' if on_gpu else 'CPU'}")

    train_rows = np.flatnonzero(sel["split"].to_numpy() == "train")
    val_rows = np.flatnonzero(sel["split"].to_numpy() == "val")
    # Channel stats from training frames only, in chunks so I never make a float copy of everything.
    s = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    n = 0
    for i in range(0, len(train_rows), 4096):
        chunk = images[torch.as_tensor(train_rows[i:i + 4096], device=images.device)].double() / 255.0
        s += chunk.sum(dim=(0, 1, 2)).cpu()
        s2 += (chunk ** 2).sum(dim=(0, 1, 2)).cpu()
        n += chunk.shape[0] * chunk.shape[1] * chunk.shape[2]
    mean = s / n
    std = torch.sqrt(s2 / n - mean ** 2)
    y = torch.tensor(sel[f"steer_shift_{shift}"].to_numpy(dtype=np.float32))
    hist = history_index(sel, seq_len, max_gap_s) if seq_len > 1 else None
    if hist is not None and log:
        padded = float((hist[:, 0] == hist[:, 1]).mean())
        log.info(f"windows of {seq_len} frames; {padded:.1%} of frames have a padded (start-of-run) window")
    return ModelData(sel, images, y, train_rows, val_rows, mean.float(), std.float(), gold_run.name, gm, hist)


def to01(batch_u8: torch.Tensor) -> torch.Tensor:
    """(..., H, W, 3) uint8 -> (..., 3, H, W) float in 0-1. Works for single frames and windows."""
    return batch_u8.movedim(-1, -3).float() / 255.0


def to_input(batch_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """(B, H, W, 3) or (B, L, H, W, 3) uint8 -> (B, [L,] 3, H, W) float, normalised."""
    return normalise(to01(batch_u8), mean, std)


def augment(batch_u8: torch.Tensor, y: torch.Tensor, cfg: dict, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random flip (steering negated), brightness and contrast. Returns 0-1 floats and labels.

    Works on single frames (B,H,W,3) and on windows (B,L,H,W,3). A window gets one flip and one
    brightness/contrast draw for all its frames: lighting doesn't change within half a second.
    """
    return augment01(to01(batch_u8), y, cfg, gen)


def augment01(x: torch.Tensor, y: torch.Tensor, cfg: dict, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """augment() on frames already in 0-1 (used when a road patch is drawn in first, models R and D)."""
    dev = x.device
    b = x.shape[0]
    x = x.clone()
    y = y.clone()
    flip = torch.rand(b, generator=gen, device=dev) < cfg["flip_prob"]
    x[flip] = x[flip].flip(-1)
    y[flip] = -y[flip]
    shape = (b,) + (1,) * (x.dim() - 1)
    lo, hi = cfg["brightness"]
    bright = lo + (hi - lo) * torch.rand(*shape, generator=gen, device=dev)
    lo, hi = cfg["contrast"]
    contrast = lo + (hi - lo) * torch.rand(*shape, generator=gen, device=dev)
    mu = x.mean(dim=(-3, -2, -1), keepdim=True)   # per frame
    x = ((x - mu) * contrast + mu) * bright
    return x.clamp(0.0, 1.0), y


def normalise(x01: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Channel normalisation; the channel axis is third from the end for frames and windows alike."""
    return (x01 - mean.view(3, 1, 1).to(x01.device)) / std.view(3, 1, 1).to(x01.device)
