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
import numpy as np
import pandas as pd

from deeplabcut.core.config import ProjectConfig
from deeplabcut.post_processing import analyze_skeleton


def _bodypart(x, y):
    return pd.DataFrame({"x": x, "y": y, "likelihood": np.ones(len(x))})


def test_analyzebone_missing_coordinates_give_nan_length():
    """Frames with a missing body part get a NaN length; the others are unchanged."""
    bp1 = _bodypart([0.0, np.nan, 0.0, 1.0], [0.0, np.nan, 0.0, 1.0])
    bp2 = _bodypart([3.0, 3.0, np.nan, 1.0], [4.0, 4.0, np.nan, 2.0])

    bone = analyze_skeleton.analyzebone(bp1, bp2)

    np.testing.assert_allclose(bone["length"], [5.0, np.nan, np.nan, 1.0])
    np.testing.assert_array_equal(bone["orientation"].isna(), [False, True, True, False])


def test_analyzeskeleton_with_individual_missing_from_some_frames(tmp_path, monkeypatch):
    """Tracked individuals are NaN in the frames where they are not detected."""
    config = tmp_path / "config.yaml"
    ProjectConfig(
        Task="test",
        scorer="scorer",
        date="2026-01-01",
        project_path=tmp_path,
        multianimalproject=True,
        individuals=["animal1", "animal2"],
        multianimalbodyparts=["nose", "tail"],
        bodyparts="MULTI!",
        skeleton=[["nose", "tail"]],
        default_track_method="ellipse",
    ).to_yaml(config)

    columns = pd.MultiIndex.from_product(
        [["scorer"], ["animal1", "animal2"], ["nose", "tail"], ["x", "y", "likelihood"]],
        names=["scorer", "individuals", "bodyparts", "coords"],
    )
    tracks = pd.DataFrame(np.tile([0.0, 0.0, 1.0, 3.0, 4.0, 1.0], (3, 2)), columns=columns)
    tracks.loc[1, ("scorer", "animal2")] = np.nan

    video = tmp_path / "video.mp4"
    video.touch()
    monkeypatch.setattr(
        analyze_skeleton.auxiliaryfunctions, "get_scorer_name", lambda *args, **kwargs: ("scorer", "scorer")
    )
    monkeypatch.setattr(
        analyze_skeleton.auxiliaryfunctions,
        "load_analyzed_data",
        lambda *args, **kwargs: (tracks, str(tmp_path / "video_el.h5"), "scorer", "_el"),
    )

    (skeleton,) = analyze_skeleton.analyzeskeleton(config, [video], return_data=True).values()

    np.testing.assert_allclose(skeleton["animal1_nose_tail"]["length"], [5.0, 5.0, 5.0])
    np.testing.assert_allclose(skeleton["animal2_nose_tail"]["length"], [5.0, np.nan, 5.0])
    pd.testing.assert_frame_equal(pd.read_hdf(tmp_path / "video_el_skeleton.h5"), skeleton)
