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
"""The builder names released as methods (3.0.1 to 3.0.3) keep working, with a warning.

The pose config classes live in dlccore without these methods; DeepLabCut attaches
deprecated shims that call the functions which replaced them.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from unittest.mock import Mock

import pytest
from dlccore.config.pose import WeightInitialization

from deeplabcut.core.deprecation import DLCDeprecationWarning
from deeplabcut.pose_estimation_pytorch.config import (
    ConditionsModelConfig,
    DetectorConfig,
    NetType,
    PAFParameters,
    PoseConfig,
    PoseMetadata,
    _deprecated,
)
from deeplabcut.pose_estimation_pytorch.config.utils import (
    available_net_type_aliases,
    is_backbone,
    net_type_alias,
)

MAKE_POSE_CONFIG = "deeplabcut.pose_estimation_pytorch.config.make_pose_config"
CONFIG_UTILS = "deeplabcut.pose_estimation_pytorch.config.utils"
MODELZOO_CONFIG = "deeplabcut.pose_estimation_pytorch.modelzoo.config"
MODELZOO_UTILS = "deeplabcut.pose_estimation_pytorch.modelzoo.utils"
CTD = "deeplabcut.pose_estimation_pytorch.data.ctd"

# (released name, call through the shim, module and function it calls, expected call)
SHIMS = [
    pytest.param(
        "PoseConfig.build",
        lambda: PoseConfig.build("project", "pytorch_config.yaml", top_down=True),
        MAKE_POSE_CONFIG,
        "build_pose_config",
        (("project", "pytorch_config.yaml"), {"top_down": True}),
        id="PoseConfig.build",
    ),
    pytest.param(
        "PoseConfig.build_for_superanimal_inference",
        lambda: PoseConfig.build_for_superanimal_inference("superanimal_quadruped", model_name="hrnet_w32"),
        MODELZOO_CONFIG,
        "build_superanimal_inference_pose_config",
        (("superanimal_quadruped",), {"model_name": "hrnet_w32"}),
        id="PoseConfig.build_for_superanimal_inference",
    ),
    pytest.param(
        "PoseConfig.build_for_superanimal_finetune",
        lambda: PoseConfig.build_for_superanimal_finetune(
            "project", model_name="hrnet_w32", detector_name=None, pose_config_path="p.yaml", weight_init="w"
        ),
        MODELZOO_CONFIG,
        "build_superanimal_finetune_pose_config",
        (
            ("project",),
            {"model_name": "hrnet_w32", "detector_name": None, "pose_config_path": "p.yaml", "weight_init": "w"},
        ),
        id="PoseConfig.build_for_superanimal_finetune",
    ),
    pytest.param(
        "DetectorConfig.build",
        lambda: DetectorConfig.build(3, "ssdlite"),
        MAKE_POSE_CONFIG,
        "build_detector_config",
        ((3, "ssdlite"), {}),
        id="DetectorConfig.build",
    ),
    pytest.param(
        "PAFParameters.build",
        lambda: PAFParameters.build("project", bodyparts=["nose"]),
        MAKE_POSE_CONFIG,
        "build_paf_parameters",
        (("project",), {"bodyparts": ["nose"]}),
        id="PAFParameters.build",
    ),
    pytest.param(
        "PoseMetadata.build_for_superanimal",
        lambda: PoseMetadata.build_for_superanimal("superanimal_quadruped", "hrnet_w32", 2),
        MODELZOO_CONFIG,
        "build_superanimal_pose_metadata",
        (("superanimal_quadruped", "hrnet_w32", 2), {}),
        id="PoseMetadata.build_for_superanimal",
    ),
    pytest.param(
        "WeightInitialization.build",
        lambda: WeightInitialization.build({"project": 1}, "superanimal_quadruped"),
        "deeplabcut.modelzoo",
        "build_weight_init",
        (({"project": 1}, "superanimal_quadruped"), {}),
        id="WeightInitialization.build",
    ),
    pytest.param(
        "WeightInitialization.from_dict_legacy",
        lambda: WeightInitialization.from_dict_legacy({"dataset": "superanimal_quadruped"}),
        MODELZOO_UTILS,
        "weight_init_from_legacy_dict",
        (({"dataset": "superanimal_quadruped"},), {}),
        id="WeightInitialization.from_dict_legacy",
    ),
    pytest.param(
        "NetType.is_backbone",
        lambda: NetType.RESNET_50.is_backbone,
        CONFIG_UTILS,
        "is_backbone",
        ((NetType.RESNET_50,), {}),
        id="NetType.is_backbone",
    ),
    pytest.param(
        "NetType.alias",
        lambda: NetType.RESNET_50.alias(top_down=True),
        CONFIG_UTILS,
        "net_type_alias",
        ((NetType.RESNET_50,), {"top_down": True}),
        id="NetType.alias",
    ),
    pytest.param(
        "NetType.available_aliases",
        lambda: NetType.available_aliases(),
        CONFIG_UTILS,
        "available_net_type_aliases",
        ((), {}),
        id="NetType.available_aliases",
    ),
    pytest.param(
        "ConditionsModelConfig.from_shuffle",
        lambda: ConditionsModelConfig.from_shuffle("config.yaml", 2, trainset_index=1),
        CTD,
        "conditions_model_config_from_shuffle",
        (("config.yaml", 2), {"trainset_index": 1}),
        id="ConditionsModelConfig.from_shuffle",
    ),
    pytest.param(
        "ConditionsModelConfig.resolve_from_conditions",
        lambda: ConditionsModelConfig.resolve_from_conditions({"shuffle": 1}, config="config.yaml"),
        CTD,
        "resolve_conditions_model_config",
        (({"shuffle": 1},), {"config": "config.yaml"}),
        id="ConditionsModelConfig.resolve_from_conditions",
    ),
]


@pytest.mark.parametrize("name, call, module, function, expected_call", SHIMS)
def test_a_released_name_warns_and_calls_its_function(name, call, module, function, expected_call, monkeypatch):
    replacement = Mock(return_value=object())
    monkeypatch.setattr(importlib.import_module(module), function, replacement)

    with pytest.warns(DLCDeprecationWarning, match=rf"{name} is deprecated.*{module}\.{function}"):
        result = call()

    assert result is replacement.return_value
    args, kwargs = expected_call
    replacement.assert_called_once_with(*args, **kwargs)


def test_a_shim_never_replaces_a_dlccore_attribute():
    with pytest.raises(RuntimeError, match="exists in dlccore"):
        _deprecated._attach(PoseMetadata, "build", classmethod(lambda cls: None))


def test_net_type_helpers_match_the_released_methods():
    backbones = [net_type for net_type in NetType if is_backbone(net_type)]
    assert NetType.RESNET_50 in backbones
    assert NetType.DEKR_W32 not in backbones

    assert net_type_alias(NetType.RESNET_50, top_down=True) == "top_down_resnet_50"
    assert net_type_alias(NetType.DEKR_W32, top_down=True) == "dekr_w32"

    expected = sorted([n.value for n in NetType] + [f"top_down_{n.value}" for n in backbones])
    assert available_net_type_aliases() == expected
    with pytest.warns(DLCDeprecationWarning):
        assert NetType.available_aliases() == expected


def test_the_released_weight_init_path_has_the_shims_in_a_fresh_interpreter():
    """``deeplabcut.core.weight_init`` alone reaches the shims, and no shim fires on import."""
    code = (
        "from deeplabcut.core.weight_init import WeightInitialization\n"
        "import dlccore.config.pose\n"
        "assert WeightInitialization is dlccore.config.pose.WeightInitialization\n"
        "assert hasattr(WeightInitialization, 'build')\n"
        "assert hasattr(WeightInitialization, 'from_dict_legacy')\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "error::dlccore.deprecation.DLCDeprecationWarning", "-c", code],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
