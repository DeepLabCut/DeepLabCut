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

"""Restrict frame extraction to time intervals per video."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

IntervalUnit = Literal["seconds", "milliseconds", "frames"]
INTERVAL_UNITS: tuple[str, ...] = get_args(IntervalUnit)


def check_interval_unit(unit: str) -> None:
    """Raise a ValueError if ``unit`` is not one of ``INTERVAL_UNITS``."""
    if unit not in INTERVAL_UNITS:
        raise ValueError(f"Unknown intervals_unit {unit!r}, expected one of {INTERVAL_UNITS}.")


def load_intervals(
    intervals: str | Path | pd.DataFrame | dict[str | Path, list[tuple[float, float]]],
) -> dict[str, list[tuple[float, float]]]:
    """Read and validate intervals from a CSV path, a DataFrame or a dict.

    The CSV and DataFrame need columns ``video``, ``start`` and ``end``; the
    dict maps videos to lists of ``(start, end)`` tuples.

    Raises:
        ValueError: If there are no intervals, columns are missing, a video
            name is missing, a bound is not a finite number, or an interval
            has ``end <= start``.
    """
    import numpy as np
    import pandas as pd

    if isinstance(intervals, dict):
        rows = []
        for video, ranges in intervals.items():
            for interval in ranges:
                try:
                    start, end = interval
                except (TypeError, ValueError):
                    raise ValueError(f"Intervals for {video!r} must be (start, end) pairs, got {interval!r}.") from None
                rows.append((str(video), start, end))
        df = pd.DataFrame(rows, columns=["video", "start", "end"])
    elif isinstance(intervals, pd.DataFrame):
        df = intervals
    else:
        df = pd.read_csv(intervals)

    missing = {"video", "start", "end"} - set(df.columns)
    if missing:
        raise ValueError(f"Intervals are missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("No intervals given.")
    no_name = df["video"].isna() | (df["video"].astype(str).str.strip() == "")
    if no_name.any():
        raise ValueError(f"Intervals with a missing video name:\n{df[no_name]}")

    bounds = df[["start", "end"]].apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(bounds).all(axis=1) | (bounds["end"] <= bounds["start"])
    if invalid.any():
        raise ValueError(f"Invalid intervals (bound not a finite number, or end <= start):\n{df[invalid]}")

    bounds["video"] = df["video"].astype(str)
    return {video: list(zip(g["start"], g["end"], strict=True)) for video, g in bounds.groupby("video", sort=False)}


def assign_intervals(
    configured_videos: Iterable[str | Path],
    selected_videos: Iterable[str | Path],
    intervals: dict[str, list[tuple[float, float]]],
) -> dict[str | Path, list[tuple[float, float]]]:
    """Map configured video keys to their intervals.

    A key matches a video by full path, otherwise by file name, otherwise (if
    the key has no extension) by stem. Warns about keys that match no
    configured video and about selected videos without intervals.

    Raises:
        ValueError: If a key matches several videos, or several keys match
            the same video.
    """
    configured_videos = list(configured_videos)
    assigned, unmatched = {}, []
    for key, ranges in intervals.items():
        path = Path(key)
        matches = [v for v in configured_videos if Path(v) == path]
        if not matches:
            matches = [
                v
                for v in configured_videos
                if Path(v).name == path.name or (not path.suffix and Path(v).stem == path.name)
            ]
        if len(matches) > 1:
            raise ValueError(f"Intervals for {key!r} match several videos, use the full path: {matches}")
        if not matches:
            unmatched.append(key)
        elif matches[0] in assigned:
            raise ValueError(f"Several interval entries match the same video: {matches[0]}")
        else:
            assigned[matches[0]] = ranges

    if unmatched:
        warnings.warn(f"Intervals given for videos not in the project, ignored: {unmatched}", stacklevel=3)
    unlisted = [str(v) for v in selected_videos if v not in assigned]
    if unlisted:
        warnings.warn(
            f"No intervals given for these videos, using the config's start/stop instead: {unlisted}",
            stacklevel=3,
        )
    return assigned


def intervals_to_index(
    ranges: Iterable[tuple[float, float]],
    fps: float,
    nframes: int,
    unit: IntervalUnit = "seconds",
    step: int = 1,
    video: str | Path = "",
) -> np.ndarray:
    """Convert intervals to sorted unique frame indices, clipped to the video.

    Frame ``i`` is at time ``i / fps``; it is included if ``start <= i / fps < end``.
    Warns when an interval is clipped or lies entirely outside the video.
    """
    import numpy as np

    check_interval_unit(unit)
    scale = {"seconds": fps, "milliseconds": fps / 1000, "frames": 1}[unit]
    index = []
    for start, end in ranges:
        # Round first so float noise (e.g. 0.1 * 30 = 3.0000000000000004) does not shift a frame.
        first, last = (int(np.ceil(round(t * scale, 6))) for t in (start, end))
        if first < 0 or last > nframes:
            warnings.warn(
                f"Interval ({start}, {end}) {unit} extends outside {video} ({nframes} frames), clipping it.",
                stacklevel=2,
            )
        index.append(np.arange(max(0, first), min(nframes, last), step))
    return np.unique(np.concatenate(index)) if index else np.array([], dtype=int)
