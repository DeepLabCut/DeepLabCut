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
"""Released builder names, kept on dlccore's config classes as deprecated shims.

The ``pytorch_config.yaml`` schema moved to ``dlccore.config.pose``, without the
methods that build a config from DeepLabCut's model templates or the model zoo: those
are functions in DeepLabCut now. DeepLabCut 3.0.1 to 3.0.3 released them as methods,
so this module attaches thin methods with the released names to dlccore's classes.
Each warns with ``DLCDeprecationWarning`` and calls the function.

Shims only add names a class lacks; attaching one over an attribute dlccore defines
raises, so a shim can never change dlccore's behaviour. The functions are imported
when a shim is called, so importing this module stays cheap and free of cycles.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dlccore.config.pose import (
    ConditionsModelConfig,
    DetectorConfig,
    NetType,
    PAFParameters,
    PoseConfig,
    PoseMetadata,
    WeightInitialization,
)

from deeplabcut.core.deprecation import deprecated

_MAKE_POSE_CONFIG = "deeplabcut.pose_estimation_pytorch.config.make_pose_config"
_CONFIG_UTILS = "deeplabcut.pose_estimation_pytorch.config.utils"
_MODELZOO_CONFIG = "deeplabcut.pose_estimation_pytorch.modelzoo.config"
_MODELZOO_UTILS = "deeplabcut.pose_estimation_pytorch.modelzoo.utils"
_CTD = "deeplabcut.pose_estimation_pytorch.data.ctd"


def _attach(cls: type, name: str, shim: Any) -> None:
    if hasattr(cls, name):
        raise RuntimeError(f"{cls.__qualname__}.{name} exists in dlccore; a deprecated shim must not replace it.")
    setattr(cls, name, shim)


def _shim(cls: type, name: str, replacement: str) -> Callable[[Callable], Callable]:
    """Decorates a function as the deprecated ``cls.name``, warning to use ``replacement``."""
    return deprecated(replacement=replacement, name=f"{cls.__qualname__}.{name}")


# --- PoseConfig, DetectorConfig, PAFParameters ------------------------------------


@_shim(PoseConfig, "build", f"{_MAKE_POSE_CONFIG}.build_pose_config")
def _pose_config_build(cls, project_config, pose_config_path, **kwargs):
    from deeplabcut.pose_estimation_pytorch.config.make_pose_config import build_pose_config

    return build_pose_config(project_config, pose_config_path, **kwargs)


@_shim(PoseConfig, "build_for_superanimal_inference", f"{_MODELZOO_CONFIG}.build_superanimal_inference_pose_config")
def _pose_config_build_for_superanimal_inference(cls, super_animal, **kwargs):
    from deeplabcut.pose_estimation_pytorch.modelzoo.config import build_superanimal_inference_pose_config

    return build_superanimal_inference_pose_config(super_animal, **kwargs)


@_shim(PoseConfig, "build_for_superanimal_finetune", f"{_MODELZOO_CONFIG}.build_superanimal_finetune_pose_config")
def _pose_config_build_for_superanimal_finetune(cls, project_config, **kwargs):
    from deeplabcut.pose_estimation_pytorch.modelzoo.config import build_superanimal_finetune_pose_config

    return build_superanimal_finetune_pose_config(project_config, **kwargs)


@_shim(DetectorConfig, "build", f"{_MAKE_POSE_CONFIG}.build_detector_config")
def _detector_config_build(cls, num_individuals, detector_type=None):
    from deeplabcut.pose_estimation_pytorch.config.make_pose_config import build_detector_config

    return build_detector_config(num_individuals, detector_type)


@_shim(PAFParameters, "build", f"{_MAKE_POSE_CONFIG}.build_paf_parameters")
def _paf_parameters_build(cls, project_config, **kwargs):
    from deeplabcut.pose_estimation_pytorch.config.make_pose_config import build_paf_parameters

    return build_paf_parameters(project_config, **kwargs)


@_shim(PoseMetadata, "build_for_superanimal", f"{_MODELZOO_CONFIG}.build_superanimal_pose_metadata")
def _pose_metadata_build_for_superanimal(cls, super_animal, model_name, max_individuals):
    from deeplabcut.pose_estimation_pytorch.modelzoo.config import build_superanimal_pose_metadata

    return build_superanimal_pose_metadata(super_animal, model_name, max_individuals)


# --- WeightInitialization ---------------------------------------------------------


@_shim(WeightInitialization, "build", "deeplabcut.modelzoo.build_weight_init")
def _weight_init_build(*args, **kwargs):
    from deeplabcut.modelzoo import build_weight_init

    return build_weight_init(*args, **kwargs)


@_shim(WeightInitialization, "from_dict_legacy", f"{_MODELZOO_UTILS}.weight_init_from_legacy_dict")
def _weight_init_from_dict_legacy(cls, data):
    from deeplabcut.pose_estimation_pytorch.modelzoo.utils import weight_init_from_legacy_dict

    return weight_init_from_legacy_dict(data)


# --- NetType ----------------------------------------------------------------------


@_shim(NetType, "is_backbone", f"{_CONFIG_UTILS}.is_backbone")
def _net_type_is_backbone(self):
    from deeplabcut.pose_estimation_pytorch.config.utils import is_backbone

    return is_backbone(self)


@_shim(NetType, "alias", f"{_CONFIG_UTILS}.net_type_alias")
def _net_type_alias(self, *, top_down=False):
    from deeplabcut.pose_estimation_pytorch.config.utils import net_type_alias

    return net_type_alias(self, top_down=top_down)


@_shim(NetType, "available_aliases", f"{_CONFIG_UTILS}.available_net_type_aliases")
def _net_type_available_aliases(cls):
    from deeplabcut.pose_estimation_pytorch.config.utils import available_net_type_aliases

    return available_net_type_aliases()


# --- ConditionsModelConfig --------------------------------------------------------


@_shim(ConditionsModelConfig, "from_shuffle", f"{_CTD}.conditions_model_config_from_shuffle")
def _conditions_model_config_from_shuffle(cls, config, shuffle, **kwargs):
    from deeplabcut.pose_estimation_pytorch.data.ctd import conditions_model_config_from_shuffle

    return conditions_model_config_from_shuffle(config, shuffle, **kwargs)


@_shim(ConditionsModelConfig, "resolve_from_conditions", f"{_CTD}.resolve_conditions_model_config")
def _conditions_model_config_resolve_from_conditions(cls, conditions, config=None):
    from deeplabcut.pose_estimation_pytorch.data.ctd import resolve_conditions_model_config

    return resolve_conditions_model_config(conditions, config=config)


_attach(PoseConfig, "build", classmethod(_pose_config_build))
_attach(PoseConfig, "build_for_superanimal_inference", classmethod(_pose_config_build_for_superanimal_inference))
_attach(PoseConfig, "build_for_superanimal_finetune", classmethod(_pose_config_build_for_superanimal_finetune))
_attach(DetectorConfig, "build", classmethod(_detector_config_build))
_attach(PAFParameters, "build", classmethod(_paf_parameters_build))
_attach(PoseMetadata, "build_for_superanimal", classmethod(_pose_metadata_build_for_superanimal))
_attach(WeightInitialization, "build", staticmethod(_weight_init_build))
_attach(WeightInitialization, "from_dict_legacy", classmethod(_weight_init_from_dict_legacy))
_attach(NetType, "is_backbone", property(_net_type_is_backbone))
_attach(NetType, "alias", _net_type_alias)
_attach(NetType, "available_aliases", classmethod(_net_type_available_aliases))
_attach(ConditionsModelConfig, "from_shuffle", classmethod(_conditions_model_config_from_shuffle))
_attach(ConditionsModelConfig, "resolve_from_conditions", classmethod(_conditions_model_config_resolve_from_conditions))
