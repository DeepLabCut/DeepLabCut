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
from types import SimpleNamespace

import pytest

from deeplabcut.core.config import ProjectConfig
from deeplabcut.pose_estimation_pytorch.modelzoo import memory_replay


class _DatasetSelected(Exception):
    """Raised by the stand-in datasets, with the name of the selected class."""


@pytest.mark.parametrize(
    "multianimal, expected",
    [(False, "SingleDLCPoseDataset"), (True, "MaDLCPoseDataset")],
)
def test_prepare_memory_replay_selects_dataset_from_project_type(tmp_path, monkeypatch, multianimal, expected):
    config = tmp_path / "config.yaml"
    ProjectConfig(
        Task="test",
        scorer="scorer",
        date="2026-01-01",
        project_path=tmp_path,
        multianimalproject=multianimal,
    ).to_yaml(config)

    def stand_in(name):
        def select(*args, **kwargs):
            raise _DatasetSelected(name)

        return select

    for name in ("SingleDLCPoseDataset", "MaDLCPoseDataset"):
        monkeypatch.setattr(memory_replay, name, stand_in(name))

    with pytest.raises(_DatasetSelected, match=expected):
        memory_replay.prepare_memory_replay(
            config,
            loader=SimpleNamespace(project_path=tmp_path, shuffle=1),
            superanimal_name="superanimal_quadruped",
            model_snapshot_path="",
            detector_snapshot_path="",
            device="cpu",
        )
