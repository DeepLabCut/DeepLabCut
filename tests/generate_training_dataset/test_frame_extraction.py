import os
from pathlib import Path

import numpy as np
import pytest
from skimage import io

from deeplabcut.generate_training_dataset.frame_extraction import (
    _filter_config_videos,
    _intervals_to_index,
    _load_intervals,
    _match_intervals,
    extract_frames,
)
from deeplabcut.utils import auxfun_videos, auxiliaryfunctions, frameselectiontools


def test_extract_frames_accepts_path_videos_list(tmp_path, monkeypatch):
    video = tmp_path / "videos" / "video.mp4"
    video.parent.mkdir()
    video.touch()

    cfg = {
        "video_sets": {
            str(video): {"crop": "0, 100, 0, 100"},
        },
        "numframes2pick": 1,
        "start": 0.0,
        "stop": 1.0,
    }

    monkeypatch.setattr(
        auxiliaryfunctions,
        "read_config",
        lambda _: cfg,
    )

    processed = []

    class FakeVideoWriter:
        def __init__(self, path):
            processed.append(path)

        def __len__(self):
            return 10

        def set_to_frame(self, index):
            pass

        def read_frame(self, crop=True):
            return np.zeros((100, 100, 3), dtype=np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(
        auxfun_videos,
        "VideoWriter",
        FakeVideoWriter,
    )

    # Isolate path filtering from frame-selection behavior.
    monkeypatch.setattr(
        frameselectiontools,
        "UniformFramescv2",
        lambda *args, **kwargs: [0],
    )

    # Avoid writing an actual PNG.
    monkeypatch.setattr(io, "imsave", lambda *args, **kwargs: None)

    result = extract_frames(
        tmp_path / "config.yaml",
        mode="automatic",
        algo="uniform",
        videos_list=[video],
        userfeedback=False,
    )

    assert processed == [str(video)]
    assert result == [False]


class TestFilterConfigVideos:
    def test_filter_config_videos_matches_path_to_string(self):
        configured = [r"C:\project\videos\video.mp4"]
        selected = [Path(r"C:\project\videos\video.mp4")]

        result = _filter_config_videos(configured, selected)

        assert result == configured
        assert isinstance(result[0], str)

    def test_filter_config_videos_matches_path_config_key(self):
        configured = [Path(r"C:\project\videos\video.mp4")]
        selected = [Path(r"C:\project\videos\video.mp4")]

        result = _filter_config_videos(configured, selected)

        assert result == configured
        assert isinstance(result[0], Path)

    def test_filter_config_videos_preserves_original_config_key(self):
        configured = [r"C:\project\videos\video.mp4"]
        selected = [Path(r"C:\project\videos\video.mp4")]

        result = _filter_config_videos(configured, selected)

        assert result[0] is configured[0]

    def test_filter_config_videos_returns_all_when_selection_is_none(self):
        configured = ["video-a.mp4", "video-b.mp4"]

        assert _filter_config_videos(configured, None) == configured

    def test_filter_config_videos_raises_for_nonmatching_selection(self):
        configured = ["video-a.mp4"]
        selected = [Path("video-b.mp4")]

        with pytest.raises(ValueError):
            _filter_config_videos(configured, selected)

    @pytest.mark.skipif(os.name != "nt", reason="Windows path semantics")
    def test_filter_config_videos_is_case_insensitive_on_windows(self):
        configured = [r"C:\Project\Videos\VIDEO.MP4"]
        selected = [Path(r"c:\project\videos\video.mp4")]

        assert _filter_config_videos(configured, selected) == configured

    def test_filter_config_videos_matches_string_to_path(self):
        configured = [Path(r"C:\project\videos\video.mp4")]
        selected = [r"C:\project\videos\video.mp4"]

        result = _filter_config_videos(configured, selected)

        assert result == configured
        assert isinstance(result[0], Path)

    def test_filter_config_videos_raises_for_empty_selection(self):
        with pytest.raises(ValueError, match="None of the selected videos matched"):
            _filter_config_videos(["video-a.mp4"], [])


def test_extract_frames_match_reads_3d_config(valid_project, tmp_path):
    """Regression test for #3585: mode="match" must read the 3D config without 2D validation."""
    from deeplabcut.create_project.new_3d import create_new_project_3d

    config_3d = create_new_project_3d("trial", "tester", num_cameras=2, working_directory=str(tmp_path / "3d"))

    extract_frames(str(valid_project / "config.yaml"), mode="match", config3d=config_3d, userfeedback=False)


def test_intervals_to_index_converts_merges_and_clips():
    # 10 fps, 100 frames: (1.0, 1.5) -> 10..14, overlapping (1.2, 2.0) -> 12..19, (9.5, 20) clipped to 95..99
    index = _intervals_to_index([(1.0, 1.5), (1.2, 2.0), (9.5, 20.0)], fps=10, nframes=100)
    np.testing.assert_array_equal(index, np.r_[10:20, 95:100])

    np.testing.assert_array_equal(_intervals_to_index([(0, 5)], fps=30, nframes=100, unit="frames"), np.arange(5))
    np.testing.assert_array_equal(_intervals_to_index([(0, 500)], fps=10, nframes=100, unit="milliseconds"), np.arange(5))
    np.testing.assert_array_equal(_intervals_to_index([(0, 1)], fps=10, nframes=100, step=3), [0, 3, 6, 9])


@pytest.mark.parametrize("ranges", [[(2.0, 1.0)], [(20.0, 30.0)]])
def test_intervals_to_index_rejects_invalid(ranges):
    with pytest.raises(ValueError):
        _intervals_to_index(ranges, fps=10, nframes=100)


def test_load_and_match_intervals(tmp_path):
    csv = tmp_path / "trials.csv"
    csv.write_text("video,start,end\nvideo1.mp4,12.0,45.5\nvideo1.mp4,80.0,112.3\nvideo2,5.2,40.0\n")
    intervals = _load_intervals(csv)

    assert _match_intervals("/data/video1.mp4", intervals) == [(12.0, 45.5), (80.0, 112.3)]
    assert _match_intervals("/data/video2.avi", intervals) == [(5.2, 40.0)]
    assert _match_intervals("/data/video3.mp4", intervals) is None
    assert _match_intervals("/data/v.mp4", _load_intervals({"/data/v.mp4": [(0, 1)]})) == [(0, 1)]


@pytest.mark.parametrize("algo", ["uniform", "kmeans"])
def test_selectors_stay_inside_index(algo):
    class FakeCap:
        fps = 10

        def __len__(self):
            return 100

        def get_n_frames(self, robust=False):
            return 100

        def set_to_frame(self, i):
            self.i = i

        def read_frame(self, crop=False):
            return np.full((8, 8, 3), self.i % 255, dtype=np.uint8)

        @property
        def dimensions(self):
            return 8, 8

    index = np.r_[0:10, 50:60]
    if algo == "uniform":
        picked = frameselectiontools.UniformFramescv2(FakeCap(), 5, 0, 1, Index=index)
    else:
        picked = frameselectiontools.KmeansbasedFrameselectioncv2(FakeCap(), 5, 0, 1, Index=index, resizewidth=8)
    assert len(picked) == 5
    assert set(picked) <= set(index.tolist())
