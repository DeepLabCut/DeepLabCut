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
import cv2
import numpy as np
import pandas as pd

from deeplabcut.create_project.new_3d import create_new_project_3d
from deeplabcut.pose_estimation_3d.camera_calibration import calibrate_cameras

ROWS, COLS, SQUARE = 8, 6, 60  # inner corners, and pixels per square of the synthetic board
CAMERA_MATRIX = np.array([[800.0, 0, 320], [0, 800, 240], [0, 0, 1]])


def _checkerboard():
    """Checkerboard with ROWS x COLS inner corners and a white margin of one square."""
    squares = np.indices((ROWS + 1, COLS + 1)).sum(axis=0) % 2 * 255
    board = np.pad(squares, 1, constant_values=255).astype(np.uint8)
    return np.kron(board, np.ones((SQUARE, SQUARE), dtype=np.uint8))


def _render(board, rotation, translation):
    homography = CAMERA_MATRIX @ np.column_stack([rotation[:, 0] / SQUARE, rotation[:, 1] / SQUARE, translation])
    return cv2.warpPerspective(board, homography, (640, 480), flags=cv2.INTER_AREA, borderValue=128)


def test_calibrate_cameras_recovers_stereo_geometry(tmp_path):
    """Synthetic stereo pair with a known baseline, in units of one checkerboard square."""
    config = create_new_project_3d("calib", "tester", num_cameras=2, working_directory=str(tmp_path))
    (project,) = tmp_path.glob("calib-*")

    rng = np.random.default_rng(0)
    board = _checkerboard()
    center = np.array([(COLS + 3) / 2, (ROWS + 3) / 2, 0])
    relative_rotation, _ = cv2.Rodrigues(np.array([0.0, 0.1, 0.0]))
    baseline = np.array([-3.0, 0.0, 0.0])
    for i in range(1, 9):
        rotation, _ = cv2.Rodrigues(rng.uniform(-0.4, 0.4, 3))
        translation = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), 30.0]) - rotation @ center
        views = {
            "camera-1": (rotation, translation),
            "camera-2": (relative_rotation @ rotation, relative_rotation @ translation + baseline),
        }
        for camera, view in views.items():
            cv2.imwrite(str(project / "calibration_images" / f"{camera}-{i:02d}.jpg"), _render(board, *view))

    calibrate_cameras(config, cbrow=ROWS, cbcol=COLS, calibrate=True)

    stereo = pd.read_pickle(project / "camera_matrix" / "stereo_params.pickle")["camera-1-camera-2"]
    np.testing.assert_allclose(np.linalg.norm(stereo["T"]), 3.0, rtol=0.05)
