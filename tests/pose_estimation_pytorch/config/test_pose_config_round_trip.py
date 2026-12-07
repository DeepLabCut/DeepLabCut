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
"""Every model DeepLabCut offers builds a pose config that dlccore's schema keeps.

The schema of ``pytorch_config.yaml`` lives in dlccore, the model templates here: when
a template gains a field the schema lacks, or a value the schema changes on the way
through, a config built here would not read back as written. dlccore's own tests
cannot see the templates, so this guard is on DeepLabCut's side.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from deeplabcut.core.config import read_config_as_dict
from deeplabcut.pose_estimation_pytorch.config import NetType, PoseConfig
from deeplabcut.pose_estimation_pytorch.config.make_pose_config import build_pose_config
from deeplabcut.pose_estimation_pytorch.config.utils import available_net_type_aliases

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

# Multi-animal, without unique bodyparts: every model offered builds for it.
PROJECT = read_config_as_dict(FIXTURES_DIR / "multianimal_project_v0.yaml")
PROJECT["uniquebodyparts"] = []


@pytest.mark.parametrize("alias", available_net_type_aliases())
def test_a_built_pose_config_reads_back_as_written(alias: str, tmp_path: Path) -> None:
    net_type, top_down = NetType.from_alias(alias)
    project = copy.deepcopy(PROJECT)
    project["project_path"] = str(tmp_path)

    pose_config = build_pose_config(
        project,
        tmp_path / "pytorch_config.yaml",
        top_down=top_down,
        net_type=net_type.value,
        ctd_conditions=1 if alias.startswith("ctd_") else None,
    )
    pose_config.to_yaml(tmp_path / "written.yaml", overwrite=True)

    assert PoseConfig.from_yaml(tmp_path / "written.yaml").to_dict() == pose_config.to_dict()
