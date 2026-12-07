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
"""A loader refuses to load or save a pose config whose augmentations cannot be built.

dlccore's schema accepts any augmentation settings, since building them needs
albumentations; the loader checks them when it is created, before training or
inference starts, and before it writes the config.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from deeplabcut.core.config import read_config_as_dict
from deeplabcut.pose_estimation_pytorch.config import DataTransformationConfig
from deeplabcut.pose_estimation_pytorch.config.make_pose_config import build_pose_config
from deeplabcut.pose_estimation_pytorch.data.base import Loader
from deeplabcut.pose_estimation_pytorch.data.transforms import build_transforms

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "config" / "fixtures"

# Valid for the schema, but albumentations cannot build a rotation from a string.
UNBUILDABLE = {"affine": {"rotation": "not a number"}}


class _MinimalLoader(Loader):
    def load_data(self, mode: str = "train") -> dict:
        return {}

    def get_dataset_parameters(self):
        return None


def _pose_config(tmp_path: Path, *, top_down: bool = False):
    project = read_config_as_dict(FIXTURES_DIR / "multianimal_project_v0.yaml")
    project["project_path"] = str(tmp_path)
    project["uniquebodyparts"] = []
    return build_pose_config(project, tmp_path / "pytorch_config.yaml", top_down=top_down, net_type="resnet_50")


def test_a_loader_accepts_buildable_augmentations(tmp_path: Path):
    loader = _MinimalLoader(tmp_path, tmp_path, _pose_config(tmp_path, top_down=True))
    assert loader.model_cfg.detector is not None


@pytest.mark.parametrize("split", ["train", "inference"])
def test_a_loader_refuses_unbuildable_augmentations(split: str, tmp_path: Path):
    pose_config = _pose_config(tmp_path)
    pose_config_dict = pose_config.to_dict()
    pose_config_dict["data"][split] = UNBUILDABLE

    with pytest.raises(ValueError, match="Could not build transforms"):
        _MinimalLoader(tmp_path, tmp_path, pose_config_dict)


def test_a_loader_refuses_unbuildable_detector_augmentations(tmp_path: Path):
    pose_config_dict = _pose_config(tmp_path, top_down=True).to_dict()
    pose_config_dict["detector"]["data"]["train"] = UNBUILDABLE

    with pytest.raises(ValueError, match="Could not build transforms"):
        _MinimalLoader(tmp_path, tmp_path, pose_config_dict)


@pytest.mark.parametrize("augmentations", [UNBUILDABLE, DataTransformationConfig(**UNBUILDABLE)], ids=["dict", "typed"])
def test_building_unbuildable_augmentations_raises_a_value_error(augmentations):
    """Code that builds transforms without a loader gets the loader's error."""
    with pytest.raises(ValueError, match="Could not build transforms") as error:
        build_transforms(augmentations)
    assert isinstance(error.value.__cause__, TypeError)


def test_saving_writes_a_config_with_buildable_augmentations(tmp_path: Path):
    loader = _MinimalLoader(tmp_path, tmp_path, _pose_config(tmp_path))
    loader.save_model_cfg()
    assert read_config_as_dict(loader.model_config_path)["data"] == loader.model_cfg.to_dict(normalize=True)["data"]


def test_saving_refuses_unbuildable_augmentations_and_writes_nothing(tmp_path: Path):
    """The schema accepts a bad value set inside an augmentation; saving does not."""
    loader = _MinimalLoader(tmp_path, tmp_path, _pose_config(tmp_path))
    loader.model_cfg.data.train.affine = UNBUILDABLE["affine"]

    with pytest.raises(ValueError, match="Could not build transforms"):
        loader.save_model_cfg()
    assert not loader.model_config_path.exists()


def test_updating_with_unbuildable_augmentations_refuses_to_save(tmp_path: Path):
    loader = _MinimalLoader(tmp_path, tmp_path, _pose_config(tmp_path))
    loader.save_model_cfg()
    saved = loader.model_config_path.read_text()

    with pytest.raises(ValueError, match="Could not build transforms"):
        loader.update_model_cfg({"data.train.affine": UNBUILDABLE["affine"]})
    assert loader.model_config_path.read_text() == saved


def test_an_unbuildable_augmentation_is_accepted_by_the_schema(tmp_path: Path):
    """The check moved out of the schema: assigning to a loaded config does not raise."""
    pose_config = _pose_config(tmp_path)
    pose_config.data.train = UNBUILDABLE
    assert pose_config.data.train.affine == UNBUILDABLE["affine"]
