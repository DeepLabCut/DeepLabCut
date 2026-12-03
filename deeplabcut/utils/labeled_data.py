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
"""Labeled-data tables read and written through dlccore's labeled-data model.

TEMP - This would go away once we merge dlccore's full IO stack

Callers keep working on DeepLabCut's wide DataFrame; only reads and writes pass through the model, so every table read
is checked and in one form, and no edited table is written around the model.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from dlccore.io.labeled_data import LabeledData

H5_KEY = "df_with_missing"


def read_labeled_data_h5(path: str | Path) -> pd.DataFrame:
    """Read a labels H5 file as a wide DataFrame, through dlccore's model.

    Replaces ``pd.read_hdf`` followed by ``conversioncode.guarantee_multiindex_rows``: rows are always path parts
    (``labeled-data``, video, image), also for files stored with the older flat path index.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the table is not labeled data the model can read; the message names the problem.
    """
    return LabeledData.from_wide_df(pd.read_hdf(path)).to_wide_df()


def write_labeled_data(df: pd.DataFrame, h5_path: str | Path, csv_path: str | Path | None = None) -> pd.DataFrame:
    """Write labels edited as a wide DataFrame, after converting them through dlccore's model.

    Args:
        df: The labels, in any wide form DeepLabCut reads.
        h5_path: The H5 file to write, under the ``df_with_missing`` key; replaced if it exists.
        csv_path: The human-readable CSV to write beside it, if any.

    Returns:
        The table written.

    Raises:
        ValueError: If ``df`` is not labeled data the model can hold; nothing is written.
    """
    checked = LabeledData.from_wide_df(df).to_wide_df()
    checked.to_hdf(h5_path, key=H5_KEY, mode="w")
    if csv_path is not None:
        checked.to_csv(csv_path)
    return checked
