#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Please see AUTHORS for contributors.
# https://github.com/DeepLabCut/DeepLabCut/blob/master/AUTHORS
#
# Licensed under GNU Lesser General Public License v3.0
#
import pickle

import numpy as np
import pytest

from deeplabcut.utils.make_labeled_video import _get_default_conf_to_alpha


def test_default_conf_to_alpha_disabled():
    assert _get_default_conf_to_alpha(False, 0.6) is None


@pytest.mark.parametrize(
    "pcutoff, confidence, expected",
    [
        (0.6, [0.0, 0.6, 0.8, 1.0], [0.0, 0.0, 0.5, 1.0]),
        (0.0, [0.0, 0.25, 1.0], [0.0, 0.25, 1.0]),
    ],
)
def test_default_conf_to_alpha_survives_pickling(pcutoff, confidence, expected):
    # create_labeled_video sends the function to worker processes
    conf_to_alpha = _get_default_conf_to_alpha(True, pcutoff)
    restored = pickle.loads(pickle.dumps(conf_to_alpha))
    for fn in (conf_to_alpha, restored):
        np.testing.assert_allclose(fn(np.array(confidence)), expected)
