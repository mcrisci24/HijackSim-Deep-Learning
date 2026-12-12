"""The frozen test sheet (configs/test_sheet.toml) must still describe exactly the files on disk."""
import tomllib

import pytest

from hijacksim import PROJECT_ROOT
from hijacksim.hashing import sha256_file

SHEET = tomllib.loads((PROJECT_ROOT / "configs/test_sheet.toml").read_text(encoding="utf-8"))


def _check(path, sha):
    if not path.exists():
        pytest.skip(f"{path.name} isn't on this machine (weights stay out of git)")
    assert sha256_file(path) == sha, f"{path} changed after the test sheet was frozen"


@pytest.mark.parametrize("model", list(SHEET["models"]["all_seeds"]))
def test_frozen_weights_unchanged(model):
    for item in SHEET["models"]["all_seeds"][model]:
        _check(PROJECT_ROOT / "runs/cnn" / item["run"] / "model_best.pt", item["sha256"])
    sel = SHEET["models"][model]
    assert sel["selected"] in [x["run"] for x in SHEET["models"]["all_seeds"][model]]


def test_frozen_baseline_and_patches_unchanged():
    _check(PROJECT_ROOT / "runs/baseline" / SHEET["baseline"]["run"] / "model.pkl", SHEET["baseline"]["sha256"])
    for m, sha in SHEET["attack"]["patch_sha256"].items():
        _check(PROJECT_ROOT / "runs/attack" / SHEET["attack"]["patch_run"] / f"patch_{m}_3.pt", sha)


def test_sheet_only_names_the_sealed_test_tracks():
    roles = tomllib.loads((PROJECT_ROOT / "configs/track_roles.toml").read_text(encoding="utf-8"))["roles"]
    assert all(roles[t].startswith("test") for t in SHEET["sheet"]["tracks"])
    assert set(SHEET["closed_loop"]["models"]) <= set(SHEET["models"]) - {"all_seeds"}


def test_test_run_speed_rule_and_tracks():
    from hijacksim.evaluate.test_run import test_drive_cfg
    human = {t: {"speed_median": 0.5} for t in SHEET["sheet"]["tracks"]}
    cfg = test_drive_cfg(SHEET, human)
    assert cfg["run"]["tracks"] == SHEET["sheet"]["tracks"]
    for t in SHEET["sheet"]["tracks"]:
        assert cfg["throttle"]["target_speed"][t] == 0.5
        assert cfg["throttle"]["base_throttle"][t] == 0.04 or cfg["throttle"]["base_throttle"][t] == 0.05


def test_test_run_refuses_with_uncommitted_code(monkeypatch):
    from hijacksim.evaluate import test_run
    monkeypatch.setattr(test_run, "git", lambda *a: " M hijacksim/x.py" if a[0] == "status" else "abc")
    with pytest.raises(SystemExit):
        test_run.check_freeze(SHEET, "offline", False)
