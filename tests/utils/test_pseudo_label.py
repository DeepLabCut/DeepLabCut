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
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from deeplabcut.core.config import ProjectConfig
from deeplabcut.utils import pseudo_label


class _StopAfterMaterialize(Exception):
    """Raised in place of loading the SuperAnimal model."""


@pytest.mark.parametrize("multianimal", [False, True])
def test_keypoint_matching_reads_project_annotations(tmp_path, monkeypatch, multianimal):
    """Annotations are converted to COCO for single- and multi-animal projects."""
    bodyparts = ["nose", "tail"]
    individuals = ["animal1", "animal2"] if multianimal else []
    names = {"multianimalbodyparts": bodyparts, "bodyparts": "MULTI!"} if multianimal else {"bodyparts": bodyparts}
    if multianimal:
        names["individuals"] = individuals
    ProjectConfig(
        Task="test",
        scorer="scorer",
        date="2026-01-01",
        project_path=tmp_path,
        multianimalproject=multianimal,
        video_sets={str(tmp_path / "videos" / "video.mp4"): {"crop": "0, 64, 0, 64"}},
        **names,
    ).to_yaml(tmp_path / "config.yaml")

    levels = [["scorer"], individuals, bodyparts, ["x", "y"]]
    level_names = ["scorer", "individuals", "bodyparts", "coords"]
    if not multianimal:
        del levels[1], level_names[1]
    columns = pd.MultiIndex.from_product(levels, names=level_names)
    image_names = [f"img{i}.png" for i in range(4)]
    index = pd.MultiIndex.from_product([["labeled-data"], ["video"], image_names])
    coords = np.tile([10.0, 12.0, 30.0, 34.0], (len(index), max(1, len(individuals))))

    image_folder = tmp_path / "labeled-data" / "video"
    image_folder.mkdir(parents=True)
    pd.DataFrame(coords, index=index, columns=columns).to_hdf(
        image_folder / "CollectedData_scorer.h5", key="df_with_missing"
    )
    for name in image_names:
        Image.new("RGB", (64, 64)).save(image_folder / name)

    requested = {}

    def load_super_animal_config(**kwargs):
        requested.update(kwargs)
        raise _StopAfterMaterialize

    monkeypatch.setattr(pseudo_label.modelzoo, "load_super_animal_config", load_super_animal_config)
    with pytest.raises(_StopAfterMaterialize):
        pseudo_label.keypoint_matching(
            tmp_path / "config.yaml", "superanimal_quadruped", "hrnet_w32", "detector", copy_images=True
        )

    n_animals = 2 if multianimal else 1
    assert requested["max_individuals"] == n_animals
    annotations = []
    for path in (tmp_path / "memory_replay" / "annotations").glob("*.json"):
        annotations += json.loads(path.read_text())["annotations"]
    assert len(annotations) == n_animals * len(image_names)
    for annotation in annotations:
        keypoints = np.reshape(annotation["keypoints"], (len(bodyparts), 3))
        np.testing.assert_allclose(keypoints[:, :2], [[10, 12], [30, 34]])
