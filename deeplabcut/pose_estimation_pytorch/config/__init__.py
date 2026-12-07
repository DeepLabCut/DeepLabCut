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
import sys

from dlccore.config.pose import (
    ctd_conditions,
    data,
    enums,
    inference,
    logger,
    metadata,
    model,
    paf_parameters,
    pose,
    runner,
    training,
)

# The pytorch_config.yaml schema lives in dlccore. Alias the moved modules under their
# old paths, so imports and patches of e.g.
# `deeplabcut.pose_estimation_pytorch.config.pose` reach dlccore directly.
sys.modules.update(
    {
        f"{__name__}.ctd_conditions": ctd_conditions,
        f"{__name__}.data": data,
        f"{__name__}.enums": enums,
        f"{__name__}.inference": inference,
        f"{__name__}.logger": logger,
        f"{__name__}.metadata": metadata,
        f"{__name__}.model": model,
        f"{__name__}.paf_parameters": paf_parameters,
        f"{__name__}.pose": pose,
        f"{__name__}.runner": runner,
        f"{__name__}.training": training,
    }
)

# Released builder names, attached to dlccore's classes as deprecated shims
import deeplabcut.pose_estimation_pytorch.config._deprecated  # noqa: E402, F401

# For backwards compatibility
from deeplabcut.core.config import (
    pretty_print,
    read_config_as_dict,
    write_config,
)
from deeplabcut.pose_estimation_pytorch.config.ctd_conditions import (
    ConditionsConfig,
    ConditionsFileConfig,
    ConditionsModelConfig,
    ConditionsShuffleConfig,
)
from deeplabcut.pose_estimation_pytorch.config.data import (
    COCOLoaderConfig,
    DataConfig,
    DataLoaderType,
    DataTransformationConfig,
    DLCLoaderConfig,
    GenSamplingConfig,
)
from deeplabcut.pose_estimation_pytorch.config.enums import (
    DatasetType,
    DetectorType,
    MethodType,
    NetType,
)
from deeplabcut.pose_estimation_pytorch.config.inference import (
    AutocastConfig,
    CompileConfig,
    EvaluationConfig,
    InferenceConfig,
    MultithreadingConfig,
)
from deeplabcut.pose_estimation_pytorch.config.logger import (
    CSVLoggerConfig,
    LoggerConfig,
    LoggerType,
    WandbLoggerConfig,
)
from deeplabcut.pose_estimation_pytorch.config.make_pose_config import (
    # add_detector,
    # add_identity_head,
    # add_metadata,
    # add_unique_bodypart_head,
    # create_backbone_with_heatmap_model,
    # create_backbone_with_paf_model,
    build_detector_config,
    build_paf_parameters,
    build_pose_config,
    make_basic_project_config,
    make_pytorch_pose_config,
    make_pytorch_test_config,
)
from deeplabcut.pose_estimation_pytorch.config.metadata import PoseMetadata
from deeplabcut.pose_estimation_pytorch.config.model import (
    DetectorModelConfig,
    ModelConfig,
)
from deeplabcut.pose_estimation_pytorch.config.paf_parameters import PAFParameters
from deeplabcut.pose_estimation_pytorch.config.pose import (
    DetectorConfig,
    PoseConfig,
    TestConfig,
)
from deeplabcut.pose_estimation_pytorch.config.runner import (
    OptimizerConfig,
    RunnerConfig,
    SchedulerConfig,
    SnapshotCheckpointConfig,
)
from deeplabcut.pose_estimation_pytorch.config.training import TrainSettingsConfig
from deeplabcut.pose_estimation_pytorch.config.utils import (
    available_detectors,
    available_models,
    available_net_type_aliases,
    get_config_folder_path,
    is_backbone,
    is_model_cond_top_down,
    is_model_top_down,
    load_backbones,
    load_base_config,
    load_detectors,
    net_type_alias,
    replace_default_values,
    update_config,
    update_config_by_dotpath,
)

__all__ = [
    # Backwards compatibility (core config I/O)
    "pretty_print",
    "read_config_as_dict",
    "write_config",
    # Config creation API
    # "add_detector",
    # "add_identity_head",
    # "add_metadata",
    # "add_unique_bodypart_head",
    # "create_backbone_with_heatmap_model",
    # "create_backbone_with_paf_model",
    "build_detector_config",
    "build_paf_parameters",
    "build_pose_config",
    "make_basic_project_config",  # deprecated
    "make_pytorch_pose_config",  # deprecated
    "make_pytorch_test_config",  # deprecated
    # Config utilities
    "available_detectors",
    "available_models",
    "available_net_type_aliases",
    "get_config_folder_path",
    "is_backbone",
    "net_type_alias",
    "is_model_cond_top_down",
    "is_model_top_down",
    "load_backbones",
    "load_base_config",
    "load_detectors",
    "replace_default_values",
    "update_config",
    "update_config_by_dotpath",
    # Data config
    "COCOLoaderConfig",
    "DataConfig",
    "DataLoaderType",
    "DataTransformationConfig",
    "DLCLoaderConfig",
    "GenSamplingConfig",
    # CTD conditions config
    "ConditionsConfig",
    "ConditionsFileConfig",
    "ConditionsModelConfig",
    "ConditionsShuffleConfig",
    # Inference config
    "AutocastConfig",
    "CompileConfig",
    "EvaluationConfig",
    "InferenceConfig",
    "MultithreadingConfig",
    # Logger config
    "CSVLoggerConfig",
    "LoggerConfig",
    "LoggerType",
    "WandbLoggerConfig",
    # Model config
    "DetectorModelConfig",
    "ModelConfig",
    # Pose config
    "DetectorType",
    "DatasetType",
    "DetectorConfig",
    "MethodType",
    "NetType",
    "PoseConfig",
    "PoseMetadata",
    "TestConfig",
    # Runner config
    "OptimizerConfig",
    "RunnerConfig",
    "SchedulerConfig",
    "SnapshotCheckpointConfig",
    # Training config
    "TrainSettingsConfig",
    # PAF parameters
    "PAFParameters",
]
