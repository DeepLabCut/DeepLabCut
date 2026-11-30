import sys

from dlccore.config import base_config, project_config, validation, versioning
from dlccore.config.base_config import DLCBaseConfig, DLCVersionedConfig
from dlccore.config.project_config import ProjectConfig

from deeplabcut.core.config.utils import (
    create_config_template,
    create_config_template_3d,
    edit_config,
    ensure_plain_config,
    get_yaml_dumper,
    get_yaml_loader,
    normalize_for_serialization,
    pretty_print,
    read_config,
    read_config_as_dict,
    resolve_alias,
    resolve_aliases_in_dict,
    write_config,
    write_config_3d,
    write_config_3d_template,
    write_project_config,
)

# Alias the moved modules under their old paths.
# Using sys.modules.update means patches and imports like
#  `from deeplabcut.core.config.versioning import ...` reach dlccore directly.
sys.modules.update(
    {
        "deeplabcut.core.config.base_config": base_config,
        "deeplabcut.core.config.project_config": project_config,
        "deeplabcut.core.config.validation": validation,
        "deeplabcut.core.config.versioning": versioning,
    }
)

__all__ = [
    "DLCBaseConfig",
    "DLCVersionedConfig",
    "ProjectConfig",
    "create_config_template",
    "create_config_template_3d",
    "edit_config",
    "pretty_print",
    "read_config",
    "read_config_as_dict",
    "resolve_alias",
    "resolve_aliases_in_dict",
    "write_config",
    "write_config_3d",
    "write_config_3d_template",
    "write_project_config",
    "get_yaml_loader",
    "get_yaml_dumper",
    "versioning",
    "validation",
    "normalize_for_serialization",
    "ensure_plain_config",
]
