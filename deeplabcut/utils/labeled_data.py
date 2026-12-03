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
"""Labeled-data files read and written as dlccore's ``LabeledData`` model.

TEMP - This would go away once we merge dlccore's full IO stack

Functions that operate on labels use the model directly. Code that still needs DeepLabCut's wide DataFrame takes it
from ``to_wide_df()``, and turns an edited table back into the model with ``LabeledData.from_wide_df`` before writing,
so no table is written around the model.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from dlccore.io.labeled_data import LabeledData

H5_KEY = "df_with_missing"


def read_labeled_data(path: str | Path) -> LabeledData:
    """Read a labels H5 file as dlccore's model.

    Frames are path parts (``labeled-data``, video, image), also for files stored with the older flat path index, so
    ``conversioncode.guarantee_multiindex_rows`` is not needed.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the table is not labeled data the model can read; the message names the problem.
    """
    return LabeledData.from_wide_df(pd.read_hdf(path))


def write_labeled_data(labels: LabeledData, h5_path: str | Path, csv_path: str | Path | None = None) -> None:
    """Write labels as DeepLabCut's H5 file, under the ``df_with_missing`` key, and optionally its CSV.

    Args:
        labels: The labels to write.
        h5_path: The H5 file; replaced if it exists.
        csv_path: The human-readable CSV to write beside it, if any.
    """
    df = labels.to_wide_df()
    df.to_hdf(h5_path, key=H5_KEY, mode="w")
    if csv_path is not None:
        df.to_csv(csv_path)
