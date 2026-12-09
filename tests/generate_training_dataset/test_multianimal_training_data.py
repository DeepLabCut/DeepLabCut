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
"""``format_multianimal_training_data``: labels to the joints stored in a multi-animal shuffle's pickle."""

import numpy as np
import pandas as pd
import pytest
from dlccore.io.labeled_data import LabeledData

import deeplabcut.generate_training_dataset.multiple_individuals_trainingsetmanipulation as module
from deeplabcut.generate_training_dataset.multiple_individuals_trainingsetmanipulation import (
    format_multianimal_training_data,
)

IMAGE_SHAPE = (3, 100, 200)  # channels, height, width
SCORER = "me"
FRAMES = [("labeled-data", "session", "img000.png"), ("labeled-data", "session", "img001.png")]


@pytest.fixture(autouse=True)
def fake_image_shape(monkeypatch):
    monkeypatch.setattr(module, "read_image_shape_fast", lambda _: IMAGE_SHAPE)


def multianimal_labels(individuals, bodyparts, unique_bodyparts, rows, frames=FRAMES) -> LabeledData:
    columns = [(SCORER, i, b, c) for i in individuals for b in bodyparts for c in "xy"]
    columns += [(SCORER, "single", b, c) for b in unique_bodyparts for c in "xy"]
    df = pd.DataFrame(
        np.asarray(rows, dtype=float),
        index=pd.MultiIndex.from_tuples(frames),
        columns=pd.MultiIndex.from_tuples(columns, names=["scorer", "individuals", "bodyparts", "coords"]),
    )
    return LabeledData.from_wide_df(df)


def joints_of(entry) -> dict[int, list[list[float]]]:
    return {individual: rows.tolist() for individual, rows in entry["joints"].items()}


def test_individuals_then_unique_bodyparts_with_joint_ids_after_the_bodyparts():
    labels = multianimal_labels(
        ["m1", "m2"],
        ["nose", "tail"],
        ["led"],
        [[10, 11, 12, 13, 20, 21, 22, 23, 30, 31], [np.nan] * 10],
    )

    data = format_multianimal_training_data(labels, [0], "/project")

    assert len(data) == 1
    assert joints_of(data[0]) == {
        0: [[0, 10, 11], [1, 12, 13]],
        1: [[0, 20, 21], [1, 22, 23]],
        2: [[2, 30, 31]],  # unique bodyparts: one more entry, joint ids after the bodyparts
    }
    assert data[0]["image"] == FRAMES[0]
    np.testing.assert_array_equal(data[0]["size"], IMAGE_SHAPE)


def test_an_individual_whose_name_contains_single_is_an_individual():
    """Regression: individuals were told from unique bodyparts by ``str.contains("single")``."""
    labels = multianimal_labels(
        ["single_mouse", "m2"],
        ["nose", "tail"],
        [],
        [[10, 11, 12, 13, 20, 21, 22, 23], [np.nan] * 8],
    )

    data = format_multianimal_training_data(labels, [0], "/project")

    assert joints_of(data[0]) == {0: [[0, 10, 11], [1, 12, 13]], 1: [[0, 20, 21], [1, 22, 23]]}


def test_single_animal_labels_are_one_individual():
    df = pd.DataFrame(
        [[10.0, 11.0, 12.0, 13.0]],
        index=pd.MultiIndex.from_tuples(FRAMES[:1]),
        columns=pd.MultiIndex.from_product(
            [[SCORER], ["nose", "tail"], ["x", "y"]], names=["scorer", "bodyparts", "coords"]
        ),
    )

    data = format_multianimal_training_data(LabeledData.from_wide_df(df), [0], "/project")

    assert joints_of(data[0]) == {0: [[0, 10, 11], [1, 12, 13]]}


def test_missing_and_outside_keypoints_are_dropped_and_frames_left_empty_are_skipped():
    labels = multianimal_labels(
        ["m1", "m2"],
        ["nose", "tail"],
        [],
        [
            [10, 11, np.nan, np.nan, 250, 21, 22, -1],  # m1 tail missing; m2 nose x > width, tail y < 0
            [np.nan] * 8,
        ],
    )

    data = format_multianimal_training_data(labels, [0, 1], "/project")

    assert len(data) == 1
    assert joints_of(data[0]) == {0: [[0, 10, 11]]}


def test_coordinates_are_rounded():
    labels = multianimal_labels(["m1"], ["nose"], [], [[10.126, 11.124], [np.nan, np.nan]])

    data = format_multianimal_training_data(labels, [0], "/project", n_decimals=2)

    np.testing.assert_allclose(data[0]["joints"][0], [[0, 10.13, 11.12]], rtol=0, atol=1e-5)


def test_a_flat_path_index_gives_path_parts_as_a_plain_tuple():
    """The image is stored in the pickle, so it stays a tuple of str whatever the stored row index."""
    df = pd.DataFrame(
        [[10.0, 11.0]],
        index=["labeled-data/session/img000.png"],
        columns=pd.MultiIndex.from_tuples(
            [(SCORER, "m1", "nose", "x"), (SCORER, "m1", "nose", "y")],
            names=["scorer", "individuals", "bodyparts", "coords"],
        ),
    )

    data = format_multianimal_training_data(LabeledData.from_wide_df(df), [0], "/project")

    assert data[0]["image"] == FRAMES[0]
    assert type(data[0]["image"]) is tuple
    assert all(type(part) is str for part in data[0]["image"])
