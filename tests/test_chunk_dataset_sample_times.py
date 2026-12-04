import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

from experanto.datasets import ChunkDataset
from experanto.sampling import Equidistant, Events, Interval, RecordingTime

from .create_session import write_session


def _config(**extra):
    cfg = {
        "breathing": {
            "sampling_rate": 10,
            "chunk_size": 5,
            "offset": 0,
            "transforms": {},
            "interpolation": {},
        },
        "breathing_events": {
            "sampling_rate": 10,
            "chunk_size": 1,
            "offset": 0,
            "transforms": {},
            "interpolation": {"interpolation_window": 0.3},
        },
    }
    cfg.update(extra)
    return OmegaConf.create(cfg)


@pytest.fixture
def root(tmp_path):
    write_session(tmp_path / "session")
    return str(tmp_path / "session")


def test_source_gives_item_start_times_without_a_screen(root):
    onsets = Events("breathing_events", "first_prex")
    source = onsets.where(Interval("trials", "engagement"))
    dataset = ChunkDataset(root, modality_config=_config(), sample_times=source)

    np.testing.assert_array_equal(dataset._valid_screen_times, [2.2, 8.4, 12.1])
    assert len(dataset) == 3
    # `trials` is loaded for sampling only and is not part of the items.
    assert "trials" not in dataset.device_names
    item = dataset[1]
    assert set(item) == {"breathing", "breathing_events", "timestamps"}
    assert item["breathing"].shape == (5, 2)
    np.testing.assert_allclose(
        item["timestamps"]["breathing"].numpy(), 8.4 + np.arange(5) * 0.1, atol=1e-5
    )


def test_array_is_used_as_it_is(root):
    times = np.array([1.0, 3.0, 4.5])
    dataset = ChunkDataset(root, modality_config=_config(), sample_times=times)
    np.testing.assert_array_equal(dataset._valid_screen_times, times)
    assert len(dataset) == 3


def test_times_must_be_sorted(root):
    with pytest.raises(ValueError, match="sorted"):
        ChunkDataset(root, modality_config=_config(), sample_times=np.array([3.0, 1.0]))


def test_every_chunk_must_lie_in_the_recorded_range(root):
    # The 5-sample breathing chunk starting at 19.8 s runs past 20 s.
    with pytest.raises(ValueError, match="1 of 2 sample times.*'breathing'.*19.8"):
        ChunkDataset(
            root, modality_config=_config(), sample_times=np.array([1.0, 19.8])
        )
    # An offset moves the chunk.
    cfg = _config()
    cfg.breathing.offset = -1.5
    with pytest.raises(ValueError, match="'breathing'"):
        ChunkDataset(root, modality_config=cfg, sample_times=np.array([1.0]))


def test_event_count_window_past_the_recording_warns(root):
    # The centered 0.3 s count window of breathing_events at 0.1 s starts
    # 0.05 s before the recording. The item keeps its shape, so the dataset
    # warns that the count covers only the recorded part.
    with pytest.warns(
        UserWarning,
        match=r"count window of 'breathing_events'.*window=\(-0.15, 0.25\)",
    ):
        dataset = ChunkDataset(
            root, modality_config=_config(), sample_times=np.array([0.1])
        )
    assert dataset[0]["breathing_events"].shape == (1, 2)
    cfg = _config()
    cfg.breathing_events.interpolation.interpolation_align = "left"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*count window.*")
        dataset = ChunkDataset(root, modality_config=cfg, sample_times=np.array([0.1]))
    assert len(dataset) == 1


def test_rounding_does_not_drop_a_sample_at_the_device_start(root):
    # A device start with more decimals than interpolate_precision=5 keeps
    # its first sample: the time is moved up by one rounding step.
    meta_path = Path(root) / "breathing" / "meta.yml"
    meta = yaml.safe_load(meta_path.read_text())
    meta["start_time"] = 1.123454
    meta_path.write_text(yaml.safe_dump(meta))
    times = np.array([1.123454, 3.0])
    dataset = ChunkDataset(root, modality_config=_config(), sample_times=times)
    np.testing.assert_array_equal(dataset._valid_screen_times, [1.12346, 3.0])
    assert dataset[0]["breathing"].shape == (5, 2)
    np.testing.assert_array_equal(times, [1.123454, 3.0])  # input unchanged


def test_filters_conflict_with_sample_times(root):
    cfg = _config()
    cfg.breathing.filters = {"nan_filter": {"__target__": "x"}}
    with pytest.raises(ValueError, match="breathing.filters"):
        ChunkDataset(root, modality_config=cfg, sample_times=np.array([1.0]))


def test_screen_selection_keys_conflict_with_sample_times(root):
    screen = {
        "sampling_rate": 2,
        "chunk_size": 1,
        "offset": 0,
        "transforms": {},
        "interpolation": {},
        "valid_condition": {"tier": "train"},
        "include_blanks": True,
        "sample_stride": 2,
    }
    with pytest.raises(ValueError) as error:
        ChunkDataset(
            root,
            modality_config=_config(screen=screen),
            sample_times=np.array([1.0]),
        )
    for key in ("valid_condition", "include_blanks", "sample_stride"):
        assert f"screen.{key}" in str(error.value)

    # Unset values are allowed.
    screen.update(valid_condition={}, include_blanks=False, sample_stride=None)
    source = Equidistant(rate=2).where(
        Interval("screen", {"modality": "image", "tier": "train"}), window=(0, 0.5)
    )
    dataset = ChunkDataset(
        root, modality_config=_config(screen=screen), sample_times=source
    )
    assert len(dataset) == 24  # 12 + 12 training flips
    assert dataset[0]["screen"].shape[1] == 1  # one frame per item


def test_struct_config_with_sampling_only_devices(root):
    cfg = _config()
    OmegaConf.set_struct(cfg, True)
    source = Events("breathing_events", "first_prex").where(
        Interval("trials", "engagement")
    )
    dataset = ChunkDataset(root, modality_config=cfg, sample_times=source)
    assert len(dataset) == 3


def test_recording_time_keeps_long_chunks_inside_the_session(root):
    cfg = _config()
    cfg.breathing.chunk_size = 30  # 3 s at 10 Hz
    with pytest.raises(ValueError, match="RecordingTime"):
        ChunkDataset(root, modality_config=cfg, sample_times=Equidistant(rate=10))
    source = Equidistant(rate=10).where(RecordingTime(), window=(0, 3.0))
    dataset = ChunkDataset(root, modality_config=cfg, sample_times=source)
    assert dataset[len(dataset) - 1]["breathing"].shape == (30, 2)


def test_chunk_check_matches_a_window_of_the_same_length(root):
    # 5 samples at 10 Hz cover [t, t + 0.5). The recording ends at 20 s.
    cfg = _config()
    ChunkDataset(root, modality_config=cfg, sample_times=np.array([19.5]))
    with pytest.raises(ValueError, match="19.55"):
        ChunkDataset(root, modality_config=cfg, sample_times=np.array([19.55]))
