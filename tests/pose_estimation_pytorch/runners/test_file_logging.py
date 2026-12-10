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
"""Tests the training file logging: it adds to the root logger's configuration and restores it."""

import logging

import pytest

from deeplabcut.pose_estimation_pytorch.modelzoo import train_from_coco
from deeplabcut.pose_estimation_pytorch.runners.logger import destroy_file_logging, setup_file_logging


@pytest.fixture
def root():
    """The root logger at WARNING, without console handler, restored after the test."""
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    root.handlers = [h for h in root.handlers if type(h) is not logging.StreamHandler]
    root.setLevel(logging.WARNING)
    yield root
    destroy_file_logging()
    root.handlers = saved_handlers
    root.setLevel(saved_level)


def _console_handlers(logger):
    return [h for h in logger.handlers if type(h) is logging.StreamHandler]


def test_setup_keeps_existing_handlers_and_destroy_restores_them(root, tmp_path):
    before = root.handlers[:]

    setup_file_logging(tmp_path / "train.txt")
    logging.getLogger("deeplabcut.test").info("epoch 1")

    assert set(before) <= set(root.handlers)
    assert root.level == logging.INFO
    assert "epoch 1" in (tmp_path / "train.txt").read_text()

    destroy_file_logging()

    assert root.handlers == before
    assert root.level == logging.WARNING


def test_setup_adds_a_console_handler_only_if_there_is_none(root, tmp_path):
    setup_file_logging(tmp_path / "train.txt")
    assert len(_console_handlers(root)) == 1
    destroy_file_logging()

    root.addHandler(logging.StreamHandler())
    setup_file_logging(tmp_path / "train.txt")
    assert len(_console_handlers(root)) == 1


def test_setup_does_not_raise_a_lower_root_level(root, tmp_path):
    root.setLevel(logging.DEBUG)

    setup_file_logging(tmp_path / "train.txt")

    assert root.level == logging.DEBUG


def test_setup_twice_replaces_the_previous_handlers(root, tmp_path):
    before = root.handlers[:]

    setup_file_logging(tmp_path / "a.txt")
    setup_file_logging(tmp_path / "b.txt")
    logging.getLogger("deeplabcut.test").info("only in b")

    assert len([h for h in root.handlers if isinstance(h, logging.FileHandler) and h not in before]) == 1
    assert "only in b" not in (tmp_path / "a.txt").read_text()
    destroy_file_logging()
    assert root.handlers == before


def test_adaptation_train_restores_logging_when_it_fails(root, tmp_path, monkeypatch):
    before = root.handlers[:]

    def fail(**kwargs):
        raise RuntimeError("bad annotations")

    monkeypatch.setattr(train_from_coco, "COCOLoader", fail)

    with pytest.raises(RuntimeError, match="bad annotations"):
        train_from_coco.adaptation_train(
            project_root=tmp_path,
            model_folder=tmp_path,
            train_file="train.json",
            test_file="test.json",
            model_config_path=tmp_path / "pytorch_config.yaml",
            device="cpu",
        )

    assert root.handlers == before
    assert root.level == logging.WARNING
