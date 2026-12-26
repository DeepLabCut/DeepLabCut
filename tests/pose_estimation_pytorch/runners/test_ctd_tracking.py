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
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from deeplabcut.pose_estimation_pytorch.runners.inference import CTDInferenceRunner

KEYPOINTS = np.array([[-8.0, -8.0], [8.0, -8.0], [0.0, 10.0]])
CENTERS = np.array([60.0, 200.0, 340.0])


def _poses(centers, visible):
    """Poses of shape (n, 3, 3), with score 0 for the individuals that are not visible."""
    poses = np.zeros((len(centers), len(KEYPOINTS), 3))
    poses[..., :2] = KEYPOINTS + np.asarray(centers)[:, None, None]
    poses[..., 2] = np.where(visible, 0.9, 0.0)[:, None]
    return poses


@pytest.mark.parametrize("lost", [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)])
def test_ctd_tracking_keeps_identities_when_animals_are_lost(lost):
    """Each remaining animal stays on its own row while others are lost."""
    runner = CTDInferenceRunner(torch.nn.Identity(), bu_runner=Mock(), ctd_tracking=True)
    visible = ~np.isin(np.arange(3), lost)
    kept = np.flatnonzero(visible)

    runner._ctd_tracking_postprocess({"bodyparts": _poses(CENTERS, [True] * 3)}, (400, 400))
    runner._ctd_tracking_postprocess({"bodyparts": _poses(CENTERS, visible)}, (400, 400))

    for _ in range(3):
        # The model returns the poses in the order of its conditions, padded to 3 animals
        conditions = runner._prev_pose
        centers = np.append(np.nanmean(conditions[..., 0], axis=1), np.zeros(3 - len(conditions)))
        predictions = {"bodyparts": _poses(centers, np.arange(3) < len(conditions))}
        runner._ctd_tracking_postprocess(predictions, (400, 400))

        np.testing.assert_allclose(predictions["bodyparts"][kept, :, 0].mean(axis=1), CENTERS[kept])
        assert (predictions["bodyparts"][list(lost), :, 2] == 0).all()
