import numpy as np
import pytest

from experanto.experiment import Experiment
from experanto.filters.common_filters import nan_filter
from experanto.intervals import (
    MissingIntervals,
    TimeInterval,
    complement_intervals,
    intersect_intervals,
    merge_intervals,
    overlapping_rows,
    times_in_intervals,
)
from experanto.sampling import (
    Custom,
    Equidistant,
    Events,
    Interval,
    NanFree,
    RecordingTime,
)

from .create_session import (
    EVENT_CHANNELS,
    TRIALS_ALL,
    TRIALS_ENGAGEMENT,
    write_session,
)

# Array helpers


def test_merge_intervals_joins_touching_and_overlapping_rows():
    rows = [[12.5, 13.0], [12.0, 12.5], [14.0, 15.0], [14.5, 14.8], [16.0, 16.0]]
    np.testing.assert_array_equal(merge_intervals(rows), [[12.0, 13.0], [14.0, 15.0]])


def test_intersect_intervals_keeps_row_boundaries():
    a = [[0.0, 1.0], [1.0, 2.0]]
    b = [[0.5, 1.5]]
    np.testing.assert_array_equal(intersect_intervals(a, b), [[0.5, 1.0], [1.0, 1.5]])


def test_intersect_intervals_with_overlapping_rows_finds_every_pair():
    a = [[0.0, 10.0]]
    b = [[1.0, 9.0], [2.0, 3.0], [4.0, 5.0]]  # rows of b overlap each other
    np.testing.assert_array_equal(
        intersect_intervals(a, b), [[1.0, 9.0], [2.0, 3.0], [4.0, 5.0]]
    )
    np.testing.assert_array_equal(
        intersect_intervals(b, [[2.5, 4.5]]), [[2.5, 4.5], [2.5, 3.0], [4.0, 4.5]]
    )


def test_intersect_intervals_drops_empty_intersections():
    assert intersect_intervals([[0.0, 1.0]], [[1.0, 2.0]]).shape == (0, 2)


def test_complement_intervals_within_range():
    np.testing.assert_array_equal(
        complement_intervals([[1.0, 2.0], [1.5, 3.0], [5.0, 6.0]], 0.0, 5.5),
        [[0.0, 1.0], [3.0, 5.0]],
    )
    np.testing.assert_array_equal(complement_intervals([], 0.0, 1.0), [[0.0, 1.0]])


def test_overlapping_rows_keeps_whole_rows_and_counts_points():
    trials = [[0.0, 2.0], [2.0, 4.0], [5.0, 7.0]]
    pulses = [[3.0, 3.0], [6.9, 7.5]]
    np.testing.assert_array_equal(
        overlapping_rows(trials, pulses), [[2.0, 4.0], [5.0, 7.0]]
    )
    # A point at a row's end is outside the half-open row.
    assert overlapping_rows([[0.0, 2.0]], [[2.0, 2.0]]).shape == (0, 2)


def test_times_in_intervals_merge_example_from_issue():
    rows = [[10.0, 10.6], [10.6, 11.2]]
    times = np.array([10.0, 10.3, 10.9])
    np.testing.assert_array_equal(
        times_in_intervals(times, rows, window=(0, 0.5)), [True, True, False]
    )
    np.testing.assert_array_equal(
        times_in_intervals(times, rows, window=(0, 0.5), merge=False),
        [True, False, False],
    )


def test_times_in_intervals_without_window_is_half_open():
    rows = [[1.0, 2.0]]
    np.testing.assert_array_equal(
        times_in_intervals(np.array([0.9, 1.0, 1.5, 2.0]), rows),
        [False, True, True, False],
    )


def test_times_in_intervals_merge_false_uses_any_containing_row():
    # The long row contains the window although a later, shorter row starts
    # closer to it.
    rows = [[0.0, 10.0], [4.0, 5.0]]
    assert times_in_intervals(np.array([4.5]), rows, window=(0, 2.0), merge=False)[0]


# Filters and sources on a synthetic session


@pytest.fixture
def experiment(tmp_path):
    config = write_session(tmp_path / "session")
    return Experiment(str(tmp_path / "session"), config)


@pytest.fixture
def experiment_without_opto(tmp_path):
    config = write_session(tmp_path / "no_opto", with_opto=False)
    return Experiment(str(tmp_path / "no_opto"), config)


def test_interval_on_time_interval_device(experiment):
    np.testing.assert_array_equal(
        Interval("trials", "engagement").intervals(experiment), TRIALS_ENGAGEMENT
    )
    np.testing.assert_array_equal(
        experiment.devices["trials"].intervals("engagement"), TRIALS_ENGAGEMENT
    )


def test_interval_on_screen_matches_trial_metadata(experiment):
    train = Interval("screen", {"modality": "image", "tier": "train"}).intervals(
        experiment
    )
    assert len(train) == 24
    np.testing.assert_array_equal(train[:2], [[0.0, 0.5], [0.5, 1.0]])
    np.testing.assert_array_equal(train[12], [9.0, 9.5])
    blanks = Interval("screen", {"modality": "blank"}).intervals(experiment)
    np.testing.assert_array_equal(
        blanks, [[8.0, 8.5], [8.5, 9.0], [15.0, 15.5], [15.5, 16.0]]
    )
    # Blank trials have no tier, so they match no condition on it.
    assert Interval("screen", {"tier": "blank"}).intervals(experiment).shape == (0, 2)


def test_screen_field_that_no_trial_has_raises_or_warns(experiment):
    with pytest.raises(MissingIntervals, match="field 'tierr'"):
        Interval("screen", {"tierr": "train"}).intervals(experiment)
    with pytest.warns(UserWarning, match="field 'tierr'"):
        rows = Interval("screen", {"tierr": "train"}, missing="empty").intervals(
            experiment
        )
    assert rows.shape == (0, 2)


def test_interval_rejects_devices_without_intervals(experiment):
    with pytest.raises(TypeError, match="provides no intervals"):
        Interval("breathing").intervals(experiment)


def test_interval_takes_only_device_names(experiment):
    with pytest.raises(TypeError, match="device name"):
        Interval(experiment.devices["trials"], "engagement")


def test_missing_device_raises_or_is_empty(experiment_without_opto):
    with pytest.raises(KeyError, match="opto"):
        Interval("opto", "pulse").intervals(experiment_without_opto)
    empty = Interval("opto", "pulse", missing="empty")
    assert empty.intervals(experiment_without_opto).shape == (0, 2)
    np.testing.assert_array_equal(
        (~empty).intervals(experiment_without_opto), [[0.0, 20.0]]
    )


def test_missing_label_raises_or_warns(experiment):
    with pytest.raises(MissingIntervals, match="no label 'stim'"):
        Interval("opto", "stim").intervals(experiment)
    # The device exists, so a missing label may be a typo: warn.
    with pytest.warns(UserWarning, match="no label 'stim'"):
        rows = Interval("opto", "stim", missing="empty").intervals(experiment)
    assert rows.shape == (0, 2)


def test_missing_device_is_silent(experiment_without_opto, recwarn):
    Interval("opto", "pulse", missing="empty").intervals(experiment_without_opto)
    assert not [w for w in recwarn if "opto" in str(w.message)]


def test_screen_query_types(experiment):
    from omegaconf import OmegaConf

    expected = Interval("screen", {"modality": "image", "tier": "train"})
    expected = expected.intervals(experiment)
    as_config = Interval(
        "screen", OmegaConf.create({"modality": "image", "tier": "train"})
    )
    as_callable = Interval(
        "screen", lambda m: m.get("modality") == "image" and m.get("tier") == "train"
    )
    np.testing.assert_array_equal(as_config.intervals(experiment), expected)
    np.testing.assert_array_equal(as_callable.intervals(experiment), expected)
    assert len(Interval("screen").intervals(experiment)) == 40
    # A field named like a filter argument is just a dict key.
    with pytest.warns(UserWarning, match="field 'missing'"):
        rows = Interval("screen", {"missing": "x"}, missing="empty").intervals(
            experiment
        )
    assert rows.shape == (0, 2)
    with pytest.raises(TypeError, match="screen query"):
        Interval("screen", "train").intervals(experiment)


def test_time_interval_query_is_a_label(experiment):
    with pytest.raises(TypeError, match="label"):
        Interval("trials", {"label": "engagement"}).intervals(experiment)
    with pytest.raises(TypeError, match="label"):
        Interval("trials").intervals(experiment)


def test_interval_takes_one_query():
    with pytest.raises(TypeError):
        Interval("screen", tier="train")
    with pytest.raises(TypeError):
        Interval("screen", {"tier": "train"}, "extra")


def test_events_source(experiment):
    np.testing.assert_array_equal(
        Events("breathing_events", "first_prex")(experiment),
        EVENT_CHANNELS["first_prex"],
    )
    np.testing.assert_array_equal(
        Events("breathing_events", 0)(experiment), EVENT_CHANNELS["inh"]
    )
    with pytest.raises(KeyError):
        Events("breathing_events", "exhale")(experiment)
    with pytest.warns(UserWarning, match="exhale"):
        assert (
            len(Events("breathing_events", "exhale", missing="empty")(experiment)) == 0
        )
    assert len(Events("licks", "lick", missing="empty")(experiment)) == 0


def test_engaged_onsets_without_stimulated_trials(experiment, experiment_without_opto):
    onsets = Events("breathing_events", "first_prex")
    engaged = Interval("trials", "engagement")
    np.testing.assert_array_equal(onsets.where(engaged)(experiment), [2.2, 8.4, 12.1])

    stimulated = Interval("trials", "all").overlapping(
        Interval("opto", "pulse", missing="empty")
    )
    np.testing.assert_array_equal(stimulated.intervals(experiment), [[8.0, 10.0]])
    source = onsets.where(engaged & ~stimulated)
    np.testing.assert_array_equal(source(experiment), [2.2, 12.1])
    # The same source in a session without opto keeps every engaged onset.
    np.testing.assert_array_equal(source(experiment_without_opto), [2.2, 8.4, 12.1])


def test_chained_where_equals_and(experiment):
    source = Equidistant(rate=10)
    f = Interval("trials", "all")
    g = ~Interval("screen", {"tier": "test"})
    np.testing.assert_array_equal(
        source.where(f).where(g)(experiment), source.where(f & g)(experiment)
    )


def test_or_keeps_rows(experiment):
    rows = (Interval("trials", "engagement") | Interval("trials", "all")).intervals(
        experiment
    )
    assert len(rows) == len(TRIALS_ENGAGEMENT) + len(TRIALS_ALL)
    assert np.all(np.diff(rows[:, 0]) >= 0)


def test_equidistant_range_stride_and_margin(experiment):
    # Devices end at 20 s, except the screen at 19.5 s.
    times = Equidistant(rate=2)(experiment)
    np.testing.assert_allclose(times, np.arange(0.5, 19.0, 0.5))
    np.testing.assert_allclose(Equidistant(rate=2, stride=2)(experiment), times[::2])
    np.testing.assert_allclose(
        Equidistant(rate=2, margin=0)(experiment), np.arange(0.0, 19.5, 0.5)
    )
    with pytest.raises(ValueError, match="leaves no time"):
        Equidistant(rate=2, margin=10)(experiment)


def test_recording_time_devices_and_mode(experiment):
    # Every device runs from 0 to 20 s, except the screen, which ends at 19.5 s.
    def rows(**kwargs):
        return RecordingTime(**kwargs).intervals(experiment)

    np.testing.assert_array_equal(rows(mode="union"), [[0.0, 20.0]])
    np.testing.assert_array_equal(rows(devices=["breathing"]), [[0.0, 20.0]])
    np.testing.assert_array_equal(rows(devices="screen"), [[0.0, 19.5]])
    both = ["breathing", "screen"]
    np.testing.assert_array_equal(rows(devices=both), [[0.0, 19.5]])
    np.testing.assert_array_equal(rows(devices=both, mode="union"), [[0.0, 20.0]])

    assert RecordingTime(devices=both).devices() == {"breathing", "screen"}
    assert repr(RecordingTime()) == "RecordingTime()"
    assert (
        repr(RecordingTime(devices=both, mode="union"))
        == "RecordingTime(devices=['breathing', 'screen'], mode='union')"
    )

    with pytest.raises(KeyError, match="no device 'camera'"):
        RecordingTime(devices=["camera"]).intervals(experiment)
    with pytest.raises(ValueError, match="mode must be one of"):
        RecordingTime(mode="max")
    with pytest.raises(ValueError, match="at least one device"):
        RecordingTime(devices=[])
    with pytest.raises(TypeError, match="device names"):
        RecordingTime(devices=[1])


def test_equidistant_within(experiment):
    union = Equidistant(rate=2, within=RecordingTime(mode="union"))
    np.testing.assert_allclose(union(experiment), np.arange(0.5, 19.5, 0.5))
    breathing = Equidistant(rate=2, within=RecordingTime(devices=["breathing"]))
    np.testing.assert_allclose(breathing(experiment), np.arange(0.5, 19.5, 0.5))
    assert breathing.devices() == {"breathing"}
    assert Equidistant(rate=2).devices() == set()
    assert repr(breathing) == (
        "Equidistant(rate=2, stride=1, margin=0.5, "
        "within=RecordingTime(devices=['breathing']))"
    )
    with pytest.raises(TypeError, match="within must be a RecordingTime"):
        Equidistant(rate=2, within=Interval("trials", "all"))


def test_static_and_dynamic_screen_samples(experiment):
    every_flip = Equidistant(rate=2)
    train_images = Interval("screen", {"modality": "image", "tier": "train"})
    # One image per chunk: a 0.5 s chunk fits only at a flip.
    static = every_flip.where(train_images, window=(0, 0.5), merge=False)
    np.testing.assert_allclose(
        static(experiment),
        np.concatenate([np.arange(0.5, 6.0, 0.5), np.arange(9.0, 15.0, 0.5)]),
    )
    # Chunks of 1 s across flips, never into test images or blanks.
    dynamic = every_flip.where(train_images, window=(0, 1.0))
    np.testing.assert_allclose(
        dynamic(experiment),
        np.concatenate([np.arange(0.5, 5.5, 0.5), np.arange(9.0, 14.5, 0.5)]),
    )
    assert (
        len(every_flip.where(train_images, window=(0, 1.0), merge=False)(experiment))
        == 0
    )


def test_nan_free_and_custom(experiment):
    # One NaN sample at 10.0 s, excluded with a vicinity of 0.05 s.
    rows = NanFree("breathing", vicinity=0.05).intervals(experiment)
    np.testing.assert_allclose(rows, [[0.0, 9.95], [10.05, 20.0]])
    np.testing.assert_array_equal(
        Custom(nan_filter(vicinity=0.05), device="breathing").intervals(experiment),
        rows,
    )
    custom = Custom(lambda exp: [TimeInterval(1.0, 2.0)])
    np.testing.assert_array_equal(custom.intervals(experiment), [[1.0, 2.0]])

    times = Equidistant(rate=10).where(NanFree("breathing"), window=(0, 0.2))(
        experiment
    )
    assert not np.any((times + 0.2 > 9.95) & (times < 10.05))
    assert np.any(np.isclose(times, 9.7))


def test_sources_are_descriptions(experiment):
    source = Events("no_such_device", "x").where(Interval("no_such_device", "y"))
    with pytest.raises(KeyError):
        source(experiment)
    assert "where" in repr(source)


def test_devices_lists_every_device_read():
    source = Events("breathing_events", "first_prex").where(
        Interval("trials", "engagement")
        & ~Interval("trials", "all").overlapping(Interval("opto", "pulse"))
        & NanFree("breathing")
    )
    assert source.devices() == {"breathing_events", "trials", "opto", "breathing"}
    assert Equidistant(rate=1).where(Custom(lambda e: [])).devices() == set()


def test_recording_time_keeps_chunks_inside_the_recording(experiment):
    # Every device starts at 0 s; the screen ends first, at 19.5 s.
    np.testing.assert_array_equal(RecordingTime().intervals(experiment), [[0.0, 19.5]])
    assert RecordingTime().devices() == set()
    times = Equidistant(rate=2).where(RecordingTime(), window=(0, 3.0))(experiment)
    np.testing.assert_allclose(times, np.arange(0.5, 17.0, 0.5))
    # A chunk from 1.5 s before to 3 s after each inhalation: the one at
    # 1.0 s would start before the recording.
    onsets = Events("breathing_events", "inh").where(
        RecordingTime(), window=(-1.5, 3.0)
    )
    np.testing.assert_array_equal(onsets(experiment), [2.5, 3.0, 6.0, 9.5, 13.0, 15.0])
