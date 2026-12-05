"""Filters on the screen-based sampling path of ChunkDataset (#165)."""

import pytest
from omegaconf import OmegaConf

from experanto.datasets import ChunkDataset
from experanto.intervals import TimeInterval

from .create_session import write_session


def reject_all():
    """A filter factory whose filter keeps no time at all."""
    return lambda device_: []


def accept_all():
    """A filter factory whose filter keeps the whole recording."""
    return lambda device_: [TimeInterval(device_.start_time, device_.end_time)]


def _config(filters=None):
    breathing = {
        "sampling_rate": 10,
        "chunk_size": 5,
        "offset": 0,
        "transforms": {},
        "interpolation": {},
    }
    if filters is not None:
        breathing["filters"] = filters
    return OmegaConf.create(
        {
            "screen": {
                "sampling_rate": 2,
                "chunk_size": 1,
                "offset": 0,
                "transforms": {},
                "interpolation": {},
                "valid_condition": {"tier": "train"},
                "include_blanks": False,
                "sample_stride": 1,
            },
            "breathing": breathing,
        }
    )


@pytest.fixture
def root(tmp_path):
    write_session(tmp_path / "session")
    return str(tmp_path / "session")


def _filter(name):
    return {"only": {"__target__": f"{__name__}.{name}"}}


def test_filters_that_keep_nothing_give_no_samples(root):
    # Before #165 was fixed, an empty filter result was treated like no
    # filter, and every training trial was sampled.
    dataset = ChunkDataset(root, modality_config=_config(_filter("reject_all")))
    assert len(dataset) == 0


def test_filters_that_keep_everything_match_no_filter(root):
    unfiltered = ChunkDataset(root, modality_config=_config())
    filtered = ChunkDataset(root, modality_config=_config(_filter("accept_all")))
    assert len(unfiltered) > 0
    assert len(filtered) == len(unfiltered)


def test_an_empty_filter_list_means_no_filter(root):
    unfiltered = ChunkDataset(root, modality_config=_config())
    empty = ChunkDataset(root, modality_config=_config({}))
    assert len(empty) == len(unfiltered)
