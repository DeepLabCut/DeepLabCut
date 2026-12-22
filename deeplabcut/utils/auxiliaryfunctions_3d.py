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
"""
DeepLabCut2.0 Toolbox (deeplabcut.org)
© A. & M. Mathis Labs
https://github.com/DeepLabCut/DeepLabCut
Please see AUTHORS for contributors.

https://github.com/DeepLabCut/DeepLabCut/blob/master/AUTHORS
Licensed under GNU Lesser General Public License v3.0
"""

import os
import pickle
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def Foldernames3Dproject(cfg_3d):
    """Definitions of subfolders in 3D projects."""

    img_path = str(Path(cfg_3d["project_path"]) / "calibration_images")
    path_corners = str(Path(cfg_3d["project_path"]) / "corners")
    path_camera_matrix = str(Path(cfg_3d["project_path"]) / "camera_matrix")
    path_undistort = str(Path(cfg_3d["project_path"]) / "undistortion")
    path_removed_images = str(Path(cfg_3d["project_path"]) / "removed_calibration_images")

    return (
        img_path,
        path_corners,
        path_camera_matrix,
        path_undistort,
        path_removed_images,
    )


def create_empty_df(dataframe, scorer, flag):
    # Creates an empty dataFrame of same shape as df_side_view
    # flag = 2d or 3d

    df = dataframe
    bodyparts = df.columns.get_level_values("bodyparts").unique()
    a = np.full((df.shape[0], 3), np.nan)
    dataFrame = None
    for bodypart in bodyparts:
        if flag == "2d":
            pdindex = pd.MultiIndex.from_product(
                [[scorer], [bodypart], ["x", "y", "likelihood"]],
                names=["scorer", "bodyparts", "coords"],
            )
        elif flag == "3d":
            pdindex = pd.MultiIndex.from_product(
                [[scorer], [bodypart], ["x", "y", "z"]],
                names=["scorer", "bodyparts", "coords"],
            )
        frame = pd.DataFrame(a, columns=pdindex, index=range(df.shape[0]))
        dataFrame = pd.concat([frame, dataFrame], axis=1)
    return (dataFrame, scorer, bodyparts)


def compute_triangulation_calibration_images(
    stereo_matrix, projectedPoints1, projectedPoints2, path_undistort, cfg_3d, plot=True
):
    """Performs triangulation of the calibration images."""
    triangulate = []
    P1 = stereo_matrix["P1"]
    P2 = stereo_matrix["P2"]
    cmap = cfg_3d["colormap"]
    colormap = plt.get_cmap(cmap)
    markerSize = cfg_3d["dotsize"]
    markerType = cfg_3d["markerType"]

    for i in range(projectedPoints1.shape[0]):
        X_l = triangulatePoints(P1, P2, projectedPoints1[i], projectedPoints2[i])
        triangulate.append(X_l)
    triangulate = np.asanyarray(triangulate)

    # Plotting
    if plot:
        col = colormap(np.linspace(0, 1, triangulate.shape[0]))
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

        for i in range(triangulate.shape[0]):
            xs = triangulate[i, 0, :]
            ys = triangulate[i, 1, :]
            zs = triangulate[i, 2, :]
            ax.scatter(xs, ys, zs, c=col[i], marker=markerType, s=markerSize)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
        plt.savefig(Path(path_undistort) / "checkerboard_3d.png")
    return triangulate


def triangulatePoints(P1, P2, x1, x2):
    X = cv2.triangulatePoints(P1[:3], P2[:3], x1, x2)
    return X / X[3]


# TODO: @deruyter92 2026-05-20: the function signature could be updated to match
# other API (i.e. videotype: str -> video_extensions: str | Sequence[str] | None)
# see `collect_video_paths` for reference.
def get_camerawise_videos(path, cam_names, videotype):
    """This function returns the list of videos corresponding to the camera names
    specified in the cam_names. e.g. if cam_names = ['camera-1','camera-2']

    then it will return [['somename-camera-1-othername.avi', 'somename-
    camera-2-othername.avi']]
    """
    from pathlib import Path

    vid = []

    # Find videos only specific to the cam names
    videos = [list(Path(path).glob("*" + cam_names[i] + "*" + videotype)) for i in range(len(cam_names))]
    videos = [str(y) for x in videos for y in x]

    # Exclude the labeled video files
    if "." in videotype:
        file_to_exclude = str("labeled" + videotype)
    else:
        file_to_exclude = str("labeled." + videotype)
    videos = [v for v in videos if Path(v).is_file() and file_to_exclude not in v]
    video_list = []
    cam = cam_names[0]  # camera1
    vid.append([str(name) for name in Path(path).glob("*" + cam + "*" + videotype)])  # all videos with cam
    # print("here is what I found",vid)
    for k in range(len(vid[0])):
        if cam in str(Path(vid[0][k]).stem):
            ending = Path(vid[0][k]).suffix
            pref = str(Path(vid[0][k]).stem).split(cam)[0]
            suf = str(Path(vid[0][k]).stem).split(cam)[1]
            if pref == "":
                if suf == "":
                    print("Strange naming convention on your part. Respect.")
                else:
                    putativecam2name = str(Path(path) / (cam_names[1] + suf + ending))
            else:
                if suf == "":
                    putativecam2name = str(Path(path) / (pref + cam_names[1] + ending))
                else:
                    putativecam2name = str(Path(path) / (pref + cam_names[1] + suf + ending))
            # print([str(Path(path) / (pref+cam+suf+ending)), putativecam2name])
            if Path(putativecam2name).is_file():
                # found a pair!!!
                video_list.append([str(Path(path) / (pref + cam + suf + ending)), putativecam2name])
    return video_list


def Get_list_of_triangulated_and_videoFiles(filepath, videotype, scorer_3d, cam_names, videofolder):
    """Returns the list of triangulated h5 and the corresponding video files."""
    prefix = []
    suffix = []
    file_list = []
    string_to_search = scorer_3d + ".h5"

    # Checks if filepath is a directory
    if [Path(i).is_dir() for i in filepath] == [True]:
        """Analyzes all the videos in the directory."""
        print("Analyzing all the videos in the directory")
        videofolder = filepath[0]
        cwd = Path.cwd()
        os.chdir(videofolder)
        triangulated_file_list = [fn.name for fn in Path(videofolder).iterdir() if (string_to_search in fn.name)]
        video_list = get_camerawise_videos(videofolder, cam_names, videotype)
        os.chdir(cwd)
        triangulated_folder = videofolder
    else:
        triangulated_file_list = [str(Path(fn).name) for fn in filepath if (string_to_search in fn)]
        triangulated_folder = [str(Path(fn).parents[0]) for fn in filepath if (string_to_search in fn)]
        triangulated_folder = triangulated_folder[0]

        if videofolder is None:
            videofolder = str(Path(filepath[0]).parents[0])
        video_list = get_camerawise_videos(videofolder, cam_names, videotype)

    # Get the filename of the triangulated file excluding the scorer name and remove any '-' or _ from it
    filename = [i.split(string_to_search)[0] for i in triangulated_file_list]
    for i in range(len(filename)):
        if filename[i][-1] == "_" or filename[i][-1] == "-":
            filename[i] = filename[i][:-1]
        if filename[i][0] == "_" or filename[i][0] == "-":
            filename[i] = filename[i][1:]

    # Get the suffix and prefix of the video filenames so that they can be
    # used for matching the triangulated file names.
    for i in range(len(video_list)):
        pre = [
            str(Path(video_list[i][0]).stem).split(cam_names[0])[0],
            str(Path(video_list[i][1]).stem).split(cam_names[1])[0],
        ]
        suf = [
            str(Path(video_list[i][0]).stem).split(cam_names[0])[-1],
            str(Path(video_list[i][1]).stem).split(cam_names[1])[-1],
        ]
        for i in range(len(cam_names)):
            if pre[i] == "":
                pass
            elif pre[i][-1] == "_" or pre[i][-1] == "-":
                pre[i] = pre[i][:-1]
            if suf[i] == "":
                pass
            elif suf[i][0] == "_" or suf[i][0] == "-":
                suf[i] = suf[i][1:]
        suffix.append(suf)
        prefix.append(pre)

    # Match the suffix and prefix with the triangulated file name and return
    # the list with triangulated file and corresponding video files.
    for k in range(len(filename)):
        for j in range(len(prefix)):
            if (prefix[j][0] in filename[k] and prefix[j][1] in filename[k]) and (
                suffix[j][0] in filename[k] and suffix[j][1] in filename[k]
            ):
                triangulated_file = [
                    str(p) for p in Path(triangulated_folder).glob("*" + filename[k] + "*" + string_to_search)
                ]
                vfiles = get_camerawise_videos(videofolder, cam_names, videotype)
                vfiles = [z for z in vfiles if prefix[j][0] in z[0] and suffix[j][0] in z[1]][0]
                file_list.append(triangulated_file + vfiles)

    return file_list


def SaveMetadata3d(metadatafilename, metadata):
    with Path(metadatafilename).open("wb") as f:
        pickle.dump(metadata, f, pickle.HIGHEST_PROTOCOL)


def LoadMetadata3d(metadatafilename):
    with Path(metadatafilename).open("rb") as f:
        metadata = pickle.load(f)
        return metadata


def _reconstruct_tracks_as_tracklets(df):
    """
    Parameters:
    -----------
    df: DataFrame
        loaded from an .h5 tracks file (obtained from `stitch_tracklets()`)
    """
    from deeplabcut.refine_training_dataset.stitch import Tracklet

    tracklets = []
    for _, group in df.T.groupby("individuals"):
        group = group.T
        temp = group.dropna(how="all")
        inds = temp.index.to_numpy()
        track = Tracklet(temp.to_numpy().reshape((len(temp), -1, 3)), inds)
        track = track.interpolate(max_gap=len(group))
        tracklets.append(track)
    return tracklets


def _associate_paired_view_tracks(tracklets1, tracklets2, F):
    """Computes the optimal matching between tracks in two cameras using the
    x2^T F x1 = 0 epipolar constraint equation.

    Parameters:
    -----------
    tracklets1/2: Tracklet() object (defined in stitch.py)
    F: numpy.ndarray
        Fundamental matrix between cam1 and cam2, following the OpenCV convention
        x2^T F x1 = 0, where x1 is a point in camera 1 and x2 its match in camera 2.
    """
    from scipy.optimize import linear_sum_assignment

    # Initialize costs matrix
    costs = np.zeros([len(tracklets1), len(tracklets2)])

    for i, t1 in enumerate(tracklets1):
        for j, t2 in enumerate(tracklets2):
            # get common bodypart detections in track pair
            _t1 = t1.xy[np.isin(t1.inds, t2.inds)]
            _t2 = t2.xy[np.isin(t2.inds, t1.inds)]

            # add 3rd dim to the points
            _t1 = np.c_[_t1, np.ones((*_t1.shape[:2], 1))]
            _t2 = np.c_[_t2, np.ones((*_t2.shape[:2], 1))]

            try:
                # cost for any point in time of t1 being the same
                # any point in time of t2
                cost = np.abs(np.nansum(np.matmul(_t2, F) * _t1, axis=2))

                # Get average cost of the entire track
                cost = cost.mean()
            except Exception:
                # typically when dim 2 differs, with uniquebodyparts
                cost = 100000.0

            costs[i, j] = cost

    match_inds = linear_sum_assignment(np.abs(costs))
    voting = dict(zip(*match_inds, strict=False))

    return costs, voting


def _rectified_fundamental_matrix(stereo_params):
    """Returns the fundamental matrix for points rectified with the stereo parameters.

    ``cv2.stereoCalibrate`` returns a fundamental matrix ``F`` for undistorted points in
    the original image coordinates. Points passed through ``cv2.undistortPoints`` with
    ``R=R{i}`` and ``P=P{i}`` are mapped by ``H{i} = P{i}[:, :3] @ R{i} @ inv(cameraMatrix{i})``,
    so the epipolar constraint for rectified points uses ``inv(H2).T @ F @ inv(H1)``.

    Args:
        stereo_params: Stereo parameters of a camera pair, as saved by
            ``calibrate_cameras`` (``cameraMatrix1/2``, ``R1/2``, ``P1/2`` and ``F``).

    Returns:
        The 3x3 fundamental matrix for rectified points, such that x2^T F x1 = 0.
    """
    h1 = stereo_params["P1"][:, :3] @ stereo_params["R1"] @ np.linalg.inv(stereo_params["cameraMatrix1"])
    h2 = stereo_params["P2"][:, :3] @ stereo_params["R2"] @ np.linalg.inv(stereo_params["cameraMatrix2"])
    return np.linalg.inv(h2).T @ stereo_params["F"] @ np.linalg.inv(h1)


def cross_view_match_dataframes(df1, df2, F):
    """Computes the costs and matched voting for tracks between a camera pair.

    df: Data read from .h5 track file
    F: fundamental matrix from OpenCV
    """
    tracks1 = _reconstruct_tracks_as_tracklets(df1)
    tracks2 = _reconstruct_tracks_as_tracklets(df2)
    costs, voting = _associate_paired_view_tracks(tracks1, tracks2, F)

    return costs, voting
