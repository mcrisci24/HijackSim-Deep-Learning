"""Tests for the hand-made lane features on synthetic frames."""
import numpy as np

from hijacksim.baseline.features import ROI_TOP, feature_names, lane_features, masks

YELLOW_RGB = (230, 200, 30)
WHITE_RGB = (245, 245, 245)
ROAD_RGB = (90, 90, 95)


def frame(yellow_col=None, white_col=None):
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:] = ROAD_RGB
    if yellow_col is not None:
        img[:, yellow_col:yellow_col + 3] = YELLOW_RGB
    if white_col is not None:
        img[:, white_col:white_col + 3] = WHITE_RGB
    return img


def test_masks_find_each_colour_and_ignore_the_sky_rows():
    yel, wht = masks(frame(40, 120))
    assert yel[ROI_TOP:, 40:43].all() and not yel[:ROI_TOP].any()
    assert wht[ROI_TOP:, 120:123].all() and not wht[:, :100].any()
    assert not yel[:, 120:123].any()


def test_features_have_the_right_length_and_positions():
    f = dict(zip(feature_names(), lane_features(frame(40, 120))))
    assert len(f) == len(feature_names())
    assert -1 < f["yellow_b0_x"] < 0 < f["white_b0_x"] < 1      # yellow left of centre, white right
    assert abs(f["yellow_slope"]) < 1e-6                        # vertical line
    assert np.isclose(f["centre_b0_x"], (f["yellow_b0_x"] + f["white_b0_x"]) / 2)


def test_missing_line_gives_nan_not_zero():
    f = dict(zip(feature_names(), lane_features(frame(yellow_col=40))))
    assert np.isnan(f["white_b0_x"]) and np.isnan(f["white_slope"])
    assert f["white_b0_frac"] == 0
    assert np.isclose(f["centre_b0_x"], f["yellow_b0_x"])     # centre falls back to the line it has
