"""Hand-made lane features for the classical baseline: no learning from pixels.

I find the yellow centre line and the white edge line by colour (HSV thresholds picked by eye
on TRAINING frames only), then describe where they are in a few horizontal bands below the
horizon, plus a straight-line fit for each. A regressor then maps these numbers to steering.
Missing lines stay NaN (the gradient-boosting model handles that natively).
"""
from __future__ import annotations

import cv2
import numpy as np

# Picked on training frames of generated_track and mountain_track (2026-11-12).
YELLOW = {"h_min": 15, "h_max": 35, "s_min": 90, "v_min": 100}
WHITE = {"s_max": 40, "v_min": 185}
ROI_TOP = 48        # rows above this are mostly sky and trees (both tracks' horizon is ~40-55)
N_BANDS = 6         # 72 rows below ROI_TOP -> 6 bands of 12 rows
MIN_PIXELS = 3      # fewer pixels than this in a band = line not seen there


def masks(img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Yellow-line and white-line pixel masks for one uint8 RGB frame (H, W, 3)."""
    hsv = cv2.cvtColor(np.ascontiguousarray(img_rgb), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yel = (h >= YELLOW["h_min"]) & (h <= YELLOW["h_max"]) & (s >= YELLOW["s_min"]) & (v >= YELLOW["v_min"])
    wht = (s <= WHITE["s_max"]) & (v >= WHITE["v_min"])
    yel[:ROI_TOP] = False
    wht[:ROI_TOP] = False
    return yel, wht


def feature_names() -> list[str]:
    names = []
    for line in ("yellow", "white"):
        for b in range(N_BANDS):
            names += [f"{line}_b{b}_x", f"{line}_b{b}_frac"]
        names += [f"{line}_slope", f"{line}_x_bottom"]
    for b in range(N_BANDS):
        names.append(f"centre_b{b}_x")
    return names


def _line_features(mask: np.ndarray, width: int) -> list[float]:
    h = mask.shape[0]
    band_h = (h - ROI_TOP) // N_BANDS
    out = []
    for b in range(N_BANDS):
        top = ROI_TOP + b * band_h
        ys, xs = np.nonzero(mask[top:top + band_h])
        n = len(xs)
        # x is scaled to -1 (left edge) .. +1 (right edge) so features don't depend on resolution
        out += [(xs.mean() / (width - 1)) * 2 - 1 if n >= MIN_PIXELS else np.nan, n / (band_h * width)]
    ys, xs = np.nonzero(mask)
    if len(xs) >= 2 * MIN_PIXELS and np.ptp(ys) > 0:
        # x as a function of row: slope tells me which way the line leans, x_bottom where it meets the car
        slope, icpt = np.polyfit(ys, xs, 1)
        out += [slope, ((slope * (h - 1) + icpt) / (width - 1)) * 2 - 1]
    else:
        out += [np.nan, np.nan]
    return out


def lane_features(img_rgb: np.ndarray) -> np.ndarray:
    """Feature vector (float32) for one frame, in the order of feature_names()."""
    width = img_rgb.shape[1]
    yel, wht = masks(img_rgb)
    fy = _line_features(yel, width)
    fw = _line_features(wht, width)
    centre = [np.nanmean([fy[2 * b], fw[2 * b]]) if not (np.isnan(fy[2 * b]) and np.isnan(fw[2 * b])) else np.nan
              for b in range(N_BANDS)]
    return np.array(fy + fw + centre, dtype=np.float32)
