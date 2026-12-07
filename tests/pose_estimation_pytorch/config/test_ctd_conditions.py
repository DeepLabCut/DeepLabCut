#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Please see AUTHORS for contributors.
# https://github.com/DeepLabCut/DeepLabCut/blob/main/AUTHORS
#
# Licensed under GNU Lesser General Public License v3.0
#
"""Tests for resolving and building CTD conditions, and loading them for evaluation.

The conditions schema itself (``ConditionsConfig.build``) is tested in dlccore.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from deeplabcut.pose_estimation_pytorch import data as data_module
from deeplabcut.pose_estimation_pytorch.apis.ctd import load_conditions_for_evaluation
from deeplabcut.pose_estimation_pytorch.config import (
    ConditionsConfig,
    ConditionsFileConfig,
    ConditionsModelConfig,
    ConditionsShuffleConfig,
)
from deeplabcut.pose_estimation_pytorch.config.make_pose_config import _add_ctd_conditions, build_pose_config
from deeplabcut.pose_estimation_pytorch.data import ctd as ctd_module
from deeplabcut.pose_estimation_pytorch.task import Task


def _ctd_model_conditions_config() -> ConditionsModelConfig:
    return ConditionsModelConfig(
        config_path=Path("/bu/pytorch_config.yaml"),
        snapshot_path=Path("/bu/snapshot-best.pt"),
        scorer="DLC_resnet50",
    )


def _ctd_project(tmp_path: Path) -> dict:
    return {
        "multianimalproject": True,
        "project_path": str(tmp_path),
        "bodyparts": "MULTI!",
        "multianimalbodyparts": ["nose", "tail"],
        "uniquebodyparts": [],
        "individuals": ["mouse1", "mouse2"],
        "identity": False,
    }


def _ctd_loader(*, conditions) -> Mock:
    loader = Mock()
    loader.pose_task = Task.COND_TOP_DOWN
    loader.model_cfg = {"inference": {"conditions": conditions}}
    loader.image_root = Path("/images")
    return loader


class _FakeDLCLoader(data_module.DLCLoader):
    """Minimal DLCLoader stand-in so isinstance(..., DLCLoader) succeeds."""

    def __init__(self, conditions):
        self.pose_task = Task.COND_TOP_DOWN
        self.model_cfg = {"inference": {"conditions": conditions}}
        self.image_root = Path("/images")
        self.project_root = Path("/project")


# --- resolve_conditions_model_config --------------------------------------------------


def test_resolve_conditions_model_config_model_identity():
    ctd_conditions = _ctd_model_conditions_config()
    assert ctd_module.resolve_conditions_model_config(ctd_conditions) is ctd_conditions


def test_resolve_conditions_model_config_rejects_file_config():
    with pytest.raises(ValueError, match="evaluation only"):
        ctd_module.resolve_conditions_model_config(ConditionsFileConfig(filepath=Path("/preds.h5")))


def test_resolve_conditions_model_config_rejects_filepath_dict():
    with pytest.raises(ValueError, match="evaluation only"):
        ctd_module.resolve_conditions_model_config({"filepath": "/preds.h5"})


@pytest.mark.parametrize(
    "conditions",
    [
        pytest.param({"shuffle": 1}, id="dict"),
        pytest.param(ConditionsShuffleConfig(shuffle=1), id="typed"),
    ],
)
def test_resolve_conditions_model_config_shuffle_requires_config(conditions):
    with pytest.raises(ValueError, match="no project config"):
        ctd_module.resolve_conditions_model_config(conditions)


@pytest.mark.parametrize(
    "conditions",
    [
        pytest.param(
            ConditionsShuffleConfig(shuffle=7, snapshot_index=-1),
            id="typed",
        ),
        pytest.param(
            {"shuffle": 7, "snapshot_index": -1},
            id="dict",
        ),
    ],
)
def test_resolve_conditions_model_config_shuffle_with_config(conditions, monkeypatch):
    """Shuffle forms are resolved from the shuffle, with the project config injected."""
    mock_from_shuffle = Mock(return_value=_ctd_model_conditions_config())
    monkeypatch.setattr(ctd_module, "conditions_model_config_from_shuffle", mock_from_shuffle)

    ctd_module.resolve_conditions_model_config(
        conditions,
        config="/project/config.yaml",
    )

    mock_from_shuffle.assert_called_once_with(
        config=Path("/project/config.yaml"),
        shuffle=7,
        trainset_index=0,
        modelprefix="",
        snapshot=None,
        snapshot_index=-1,
    )


def test_resolve_conditions_model_config_uses_embedded_shuffle_config(monkeypatch):
    mock_from_shuffle = Mock(return_value=_ctd_model_conditions_config())
    monkeypatch.setattr(ctd_module, "conditions_model_config_from_shuffle", mock_from_shuffle)

    ctd_module.resolve_conditions_model_config(
        ConditionsShuffleConfig(shuffle=3, config=Path("/embedded/config.yaml")),
    )

    mock_from_shuffle.assert_called_once_with(
        config=Path("/embedded/config.yaml"),
        shuffle=3,
        trainset_index=0,
        modelprefix="",
        snapshot=None,
        snapshot_index=None,
    )


# --- _add_ctd_conditions / build_pose_config ------------------------


@pytest.mark.parametrize(
    "ctd_conditions, expected",
    [
        pytest.param(5, {"shuffle": 5}, id="int"),
        pytest.param((1, -1), {"shuffle": 1, "snapshot_index": -1}, id="tuple-index"),
        pytest.param(
            (2, "snapshot-best-150.pt"),
            {"shuffle": 2, "snapshot": "snapshot-best-150.pt"},
            id="tuple-name",
        ),
    ],
)
def test_add_ctd_conditions_shuffle_forms(ctd_conditions, expected):
    model_cfg: dict = {"inference": {}}
    _add_ctd_conditions(model_cfg, ctd_conditions)
    assert model_cfg["inference"]["conditions"] == expected
    built = ConditionsConfig.build(model_cfg["inference"]["conditions"])
    assert isinstance(built, ConditionsShuffleConfig)


def test_add_ctd_conditions_file_path(tmp_path: Path):
    preds = tmp_path / "bu_predictions.h5"
    preds.write_bytes(b"")

    model_cfg: dict = {"inference": {}}
    _add_ctd_conditions(model_cfg, preds)
    assert model_cfg["inference"]["conditions"] == str(preds.resolve())

    built = ConditionsConfig.build(model_cfg["inference"]["conditions"])
    assert isinstance(built, ConditionsFileConfig)
    assert built.filepath == preds.resolve()


def test_build_pose_config_ctd_with_shuffle(tmp_path: Path):
    pose_cfg = build_pose_config(
        _ctd_project(tmp_path),
        tmp_path / "pytorch_config.yaml",
        top_down=False,
        net_type="ctd_coam_w32",
        ctd_conditions=(1, -1),
    )
    assert isinstance(pose_cfg.inference.conditions, ConditionsShuffleConfig)
    assert pose_cfg.inference.conditions.shuffle == 1
    assert pose_cfg.inference.conditions.snapshot_index == -1


def test_build_pose_config_ctd_with_file(tmp_path: Path):
    preds = tmp_path / "conditions.h5"
    preds.write_bytes(b"")
    pose_cfg = build_pose_config(
        _ctd_project(tmp_path),
        tmp_path / "pytorch_config.yaml",
        top_down=False,
        net_type="ctd_coam_w32",
        ctd_conditions=preds,
    )
    assert isinstance(pose_cfg.inference.conditions, ConditionsFileConfig)
    assert pose_cfg.inference.conditions.filepath == preds.resolve()


# --- load_conditions_for_evaluation -------------------------------------------


def test_load_conditions_for_evaluation_from_file():
    loader = _ctd_loader(conditions="/preds.h5")  # YAML-like raw path string

    with patch("deeplabcut.pose_estimation_pytorch.apis.ctd.CondFromFile") as mock_cond:
        load_conditions_for_evaluation(loader, ["img.png"])

    mock_cond.assert_called_once_with(filepath=Path("/preds.h5"))
    mock_cond.return_value.load_conditions.assert_called_once_with(["img.png"], path_prefix=loader.image_root)


def test_load_conditions_for_evaluation_from_shuffle():
    loader = _ctd_loader(
        conditions={
            "shuffle": 4,
            "config": "/project/config.yaml",
            "snapshot": "snapshot-100.pt",
        }
    )

    with patch("deeplabcut.pose_estimation_pytorch.apis.ctd.CondFromFile") as mock_cond:
        load_conditions_for_evaluation(loader, ["img.png"])

    mock_cond.assert_called_once_with(
        config=Path("/project/config.yaml"),
        shuffle=4,
        trainset_index=0,
        modelprefix="",
        snapshot="snapshot-100.pt",
        snapshot_index=None,
    )


def test_load_conditions_for_evaluation_injects_dlcloader_project_config():
    loader = _FakeDLCLoader(conditions={"shuffle": 4})

    with patch("deeplabcut.pose_estimation_pytorch.apis.ctd.CondFromFile") as mock_cond:
        load_conditions_for_evaluation(loader, ["img.png"])

    mock_cond.assert_called_once_with(
        config=Path("/project/config.yaml"),
        shuffle=4,
        trainset_index=0,
        modelprefix="",
        snapshot=None,
        snapshot_index=None,
    )


def test_load_conditions_for_evaluation_rejects_model():
    with pytest.raises(ValueError, match="Evaluation accepts file paths or shuffle refs"):
        load_conditions_for_evaluation(
            _ctd_loader(conditions=_ctd_model_conditions_config()),
            ["img.png"],
        )


def test_load_conditions_for_evaluation_rejects_none():
    with pytest.raises(ValueError, match="Got None"):
        load_conditions_for_evaluation(_ctd_loader(conditions=None), ["img.png"])


def test_load_conditions_for_evaluation_rejects_non_ctd():
    loader = _ctd_loader(conditions={"shuffle": 1})
    loader.pose_task = Task.BOTTOM_UP
    with pytest.raises(ValueError, match="only be loaded for CTD"):
        load_conditions_for_evaluation(loader, ["img.png"])
