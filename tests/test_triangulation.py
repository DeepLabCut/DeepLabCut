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
import cv2
import numpy as np
import pandas as pd
import pytest

from deeplabcut.pose_estimation_3d import triangulation
from deeplabcut.utils import auxiliaryfunctions_3d


@pytest.fixture(scope="session")
def stereo_params():
    params = dict()
    for i in range(1, 3):
        params[f"cameraMatrix{i}"] = np.random.rand(3, 3)
        params[f"distCoeffs{i}"] = np.random.rand(1, 5)
        params[f"P{i}"] = np.random.rand(3, 4)
        params[f"R{i}"] = np.eye(3)
    return params


def test_undistort_points(stereo_params):
    points = np.random.rand(100, 20 * 3)
    points_undistorted = triangulation._undistort_points(
        points,
        stereo_params["cameraMatrix1"],
        stereo_params["distCoeffs1"],
        stereo_params["P1"],
        stereo_params["R1"],
    )
    # Test that shape was preserved after vectorization
    assert np.shape(points_undistorted) == np.shape(points)


@pytest.mark.parametrize(
    "n_view_pairs, is_multi",
    [(i, flag) for i in range(1, 7, 2) for flag in (False, True)],
)
def test_undistort_views(n_view_pairs, is_multi, stereo_params):
    df = pd.read_hdf("tests/data/montblanc_tracks.h5")
    if not is_multi:
        df = df.xs("bird1", level="individuals", axis=1)

    view_pairs = [(df, df) for _ in range(n_view_pairs)]
    cam_params = {f"camera-1-camera-{i}": stereo_params for i in range(2, n_view_pairs + 2)}
    dfs = triangulation._undistort_views(view_pairs, cam_params)
    assert len(dfs) == n_view_pairs
    assert all(len(pair) == 2 for pair in dfs)
    assert len(dfs[0][0].columns.levels) == (4 if is_multi else 3)


def _synthetic_stereo_params(angle):
    """Stereo parameters of a synthetic rig, with the keys saved by `calibrate_cameras`.

    Both cameras look at the point (0, 0, 1000) mm of camera 1; camera 2 is rotated by
    `angle` degrees around the vertical axis through that point.
    """
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    dist = np.zeros((1, 5))
    R, _ = cv2.Rodrigues(np.array([0.0, -np.deg2rad(angle), 0.0]))
    tx, ty, tz = -R @ (np.array([0, 0, 1000.0]) - 1000.0 * R.T @ [0, 0, 1.0])
    T = np.array([[tx], [ty], [tz]])
    T_cross = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
    F = np.linalg.inv(K).T @ T_cross @ R @ np.linalg.inv(K)  # x2^T F x1 = 0, as cv2.stereoCalibrate
    R1, R2, P1, P2, *_ = cv2.stereoRectify(K, dist, K, dist, (1280, 720), R, T, alpha=0)
    return dict(
        cameraMatrix1=K, cameraMatrix2=K, distCoeffs1=dist, distCoeffs2=dist,
        R=R, T=T, F=F, R1=R1, R2=R2, P1=P1, P2=P2,
    )  # fmt: skip


def _synthetic_two_animal_views(stereo_params, seed=43, n_frames=20, n_bodyparts=5):
    """Projects two synthetic animals into both cameras of a synthetic rig.

    Camera 2 lists the animals in reverse order, so the correct matching is {0: 1, 1: 0}.
    """
    rng = np.random.default_rng(seed)
    center1 = rng.uniform([-300, -150, 800], [300, 150, 1200])
    center2 = center1 + rng.uniform([-150, -60, -150], [150, 60, 150])
    walk = rng.normal(0, 5, (n_frames, 2, 3)).cumsum(axis=0)
    body = rng.normal(0, 30, (2, n_bodyparts, 3))
    points_3d = np.stack([center1, center2])[None, :, None] + walk[:, :, None] + body[None]
    columns = pd.MultiIndex.from_product(
        [["scorer"], ["animal1", "animal2"], [f"bp{i}" for i in range(n_bodyparts)], ["x", "y", "likelihood"]],
        names=["scorer", "individuals", "bodyparts", "coords"],
    )
    dfs = []
    for rvec, tvec in [(np.zeros(3), np.zeros(3)), (cv2.Rodrigues(stereo_params["R"])[0], stereo_params["T"])]:
        xy, _ = cv2.projectPoints(
            points_3d.reshape(-1, 3), rvec, tvec, stereo_params["cameraMatrix1"], stereo_params["distCoeffs1"]
        )
        xy = xy.reshape(n_frames, 2, n_bodyparts, 2)
        if dfs:
            xy = xy[:, ::-1]
        data = np.concatenate([xy, np.ones((n_frames, 2, n_bodyparts, 1))], axis=-1)
        dfs.append(pd.DataFrame(data.reshape(n_frames, -1), columns=columns))
    return dfs


@pytest.mark.parametrize("angle", [45, 60, 90])
def test_cross_view_match_rectified_points(angle):
    stereo_params = _synthetic_stereo_params(angle)
    df1, df2 = _synthetic_two_animal_views(stereo_params)
    # Rectify the points as `triangulate` does before matching individuals
    df1_rect, df2_rect = triangulation._undistort_views([(df1, df2)], {"camera-1-camera-2": stereo_params})[0]
    F = auxiliaryfunctions_3d._rectified_fundamental_matrix(stereo_params)

    costs, voting = auxiliaryfunctions_3d.cross_view_match_dataframes(df1_rect, df2_rect, F)
    assert voting == {0: 1, 1: 0}
    assert max(costs[0, 1], costs[1, 0]) < 1e-3 * min(costs[0, 0], costs[1, 1])


def test_cross_view_match_follows_opencv_convention():
    stereo_params = _synthetic_stereo_params(60)
    df1, df2 = _synthetic_two_animal_views(stereo_params)

    costs, voting = auxiliaryfunctions_3d.cross_view_match_dataframes(df1, df2, stereo_params["F"])
    assert voting == {0: 1, 1: 0}
    assert max(costs[0, 1], costs[1, 0]) < 1e-6 * min(costs[0, 0], costs[1, 1])
