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

from dlccore.config.pose import weight_init

# WeightInitialization lives in dlccore. Alias the moved module under its old path, so
# imports and patches of `deeplabcut.core.weight_init` reach dlccore directly.
sys.modules[f"{__name__}.weight_init"] = weight_init
