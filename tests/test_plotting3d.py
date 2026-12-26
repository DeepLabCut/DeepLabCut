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
import pickle

import cv2
import matplotlib
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from deeplabcut.core.config import read_config_as_dict, write_config
from deeplabcut.create_project.new_3d import create_new_project_3d
from deeplabcut.pose_estimation_3d.plotting3D import create_labeled_video_3d
from deeplabcut.utils.auxiliaryfunctions_3d import get_camerawise_videos

matplotlib.use("Agg", force=True)  # no window is needed

N_FRAMES = 3
BODYPARTS = ["a", "b", "c", "d"]
CAMERAS = ["camera-1", "camera-2"]


@pytest.fixture
def triangulated_project(tmp_path):
    """3D project with two short videos, their 2D predictions and the triangulated file."""
    config = create_new_project_3d("plot", "tester", num_cameras=2, working_directory=str(tmp_path))
    cfg = read_config_as_dict(config)
    cfg.update(skeleton=[["a", "b"], ["c", "d"]], scorername_3d="DLC_3D")
    write_config(config, cfg)

    videos = tmp_path / "videos"
    videos.mkdir()
    rng = np.random.default_rng(0)
    for camera in CAMERAS:
        writer = cv2.VideoWriter(str(videos / f"rat_{camera}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for _ in range(N_FRAMES):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        writer.release()
        columns = pd.MultiIndex.from_product(
            [["DLC2d"], BODYPARTS, ["x", "y", "likelihood"]], names=["scorer", "bodyparts", "coords"]
        )
        predictions = pd.DataFrame(np.ones((N_FRAMES, len(columns))), columns=columns)
        predictions.to_hdf(videos / f"rat_{camera}DLC2d_filtered.h5", key="df_with_missing")

    columns = pd.MultiIndex.from_product(
        [["DLC_3D"], BODYPARTS, ["x", "y", "z"]], names=["scorer", "bodyparts", "coords"]
    )
    pd.DataFrame(rng.random((N_FRAMES, len(columns))), columns=columns).to_hdf(
        videos / "rat_DLC_3D.h5", key="df_with_missing"
    )
    with (videos / "rat_DLC_3D_meta.pickle").open("wb") as f:
        pickle.dump({"scorer_name": dict.fromkeys(CAMERAS, "DLC2d"), "stereo_matrix": {}}, f)
    return config, videos


@pytest.mark.parametrize("videotype", ["", ".avi"])
def test_get_camerawise_videos_ignores_prediction_files(triangulated_project, videotype):
    """The ``.h5`` files next to the videos also contain the camera names."""
    _, videos = triangulated_project

    pairs = get_camerawise_videos(str(videos), CAMERAS, videotype)

    assert pairs == [[str(videos / f"rat_{camera}.avi") for camera in CAMERAS]]


@pytest.mark.skipif(not animation.writers.is_available("ffmpeg"), reason="ffmpeg is not installed")
@pytest.mark.parametrize("kwargs", [{}, {"videotype": ".avi"}], ids=["default", "videotype"])
def test_create_labeled_video_3d(triangulated_project, kwargs):
    """The documented call, without ``videotype``, writes the video."""
    config, videos = triangulated_project

    create_labeled_video_3d(config, [str(videos)], figsize=(6, 2), dpi=40, **kwargs)
    plt.close("all")

    capture = cv2.VideoCapture(str(videos / "rat_DLC_3D.mp4"))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == N_FRAMES
    capture.release()
