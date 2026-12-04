import numpy as np
import pytest
from omegaconf import OmegaConf

from experanto.datasets import ChunkDataset
from experanto.experiment import Experiment
from experanto.sampling import Events, Interval, from_config

from .create_session import write_session
from .test_chunk_dataset_sample_times import _config

CONFIG_YAML = """
source:
  _target_: experanto.sampling.Events
  device: breathing_events
  channel: first_prex
filters:
  engagement: {_target_: experanto.sampling.Interval, device: trials, query: engagement}
  trials: {_target_: experanto.sampling.Interval, device: trials, query: all}
  opto: {_target_: experanto.sampling.Interval, device: opto, query: pulse, missing: empty}
where: "engagement & ~trials.overlapping(opto)"
window: null
sessions:
  other_session:
    where: engagement
"""


@pytest.fixture
def root(tmp_path):
    write_session(tmp_path / "session")
    return tmp_path / "session"


def _all_devices():
    names = ["trials", "opto", "screen", "breathing_events", "breathing"]
    return {name: {"interpolation": {}} for name in names}


def test_yaml_config_builds_the_same_source_as_python(root):
    experiment = Experiment(str(root), _all_devices())
    config = OmegaConf.create(CONFIG_YAML)
    stimulated = Interval("trials", "all").overlapping(
        Interval("opto", "pulse", missing="empty")
    )
    python = Events("breathing_events", "first_prex").where(
        Interval("trials", "engagement") & ~stimulated
    )
    np.testing.assert_array_equal(from_config(config)(experiment), [2.2, 12.1])
    np.testing.assert_array_equal(from_config(config)(experiment), python(experiment))


def test_session_overrides(root):
    experiment = Experiment(str(root), _all_devices())
    config = OmegaConf.create(CONFIG_YAML)
    np.testing.assert_array_equal(
        from_config(config, session="other_session")(experiment), [2.2, 8.4, 12.1]
    )
    # Unknown sessions use the shared config.
    np.testing.assert_array_equal(
        from_config(config, session="unknown")(experiment), [2.2, 12.1]
    )


def test_filters_without_where_are_intersected(root):
    experiment = Experiment(str(root), _all_devices())
    config = OmegaConf.to_container(OmegaConf.create(CONFIG_YAML))
    del config["where"], config["sessions"], config["filters"]["opto"]
    # engagement & all
    np.testing.assert_array_equal(from_config(config)(experiment), [2.2, 8.4, 12.1])


@pytest.mark.parametrize(
    "where, message",
    [
        ("engagement and trials", "not allowed"),
        ("__import__('os')", "not allowed"),
        ("engagement.intervals(trials)", "not allowed"),
        ("engagement & licks", "unknown filter 'licks'"),
        ("engagement &", "cannot parse"),
        ("engagement.extend(1.0)", "takes two numbers"),
        ("engagement.extend(x, 1.0)", "takes two numbers"),
        ("engagement.extend(1.0, -1.0)", "takes two numbers"),
        ("engagement.extend(True, 1.0)", "takes two numbers"),
        ("engagement.extend(after=1.0, before=1.0)", "takes two numbers"),
    ],
)
def test_where_accepts_only_filter_expressions(where, message):
    config = OmegaConf.to_container(OmegaConf.create(CONFIG_YAML))
    config["where"] = where
    with pytest.raises(ValueError, match=message):
        from_config(config)


def test_where_accepts_extend(root):
    experiment = Experiment(str(root), _all_devices())
    config = OmegaConf.to_container(OmegaConf.create(CONFIG_YAML))
    del config["sessions"]
    # Exclude onsets within 1 s of any trial except the engagement trials:
    # trials [5, 7) extended to [4, 8) excludes the onset at 5.3.
    config["where"] = "~(trials & ~engagement).extend(1.0, 1.0)"
    python = Events("breathing_events", "first_prex").where(
        ~(Interval("trials", "all") & ~Interval("trials", "engagement")).extend(
            1.0, 1.0
        )
    )
    np.testing.assert_array_equal(from_config(config)(experiment), python(experiment))
    np.testing.assert_array_equal(
        from_config(config)(experiment), [2.2, 8.4, 12.1, 19.9]
    )
    config["where"] = "~trials.extend(before=0.5, after=0.0)"
    np.testing.assert_array_equal(
        from_config(config)(experiment),
        Events("breathing_events", "first_prex").where(
            ~Interval("trials", "all").extend(0.5, 0.0)
        )(experiment),
    )


def test_config_errors():
    with pytest.raises(ValueError, match="Unknown sampling config keys"):
        from_config({"source": {}, "filter": {}})
    with pytest.raises(ValueError, match="needs a 'source'"):
        from_config({"filters": {}})
    with pytest.raises(TypeError, match="must build a SampleTimeSource"):
        from_config(
            {"source": {"_target_": "experanto.sampling.Interval", "device": "x"}}
        )
    with pytest.raises(ValueError, match="cannot import"):
        from_config({"source": {"_target_": "experanto.sampling.NoSuchSource"}})


def test_chunk_dataset_takes_a_config_and_applies_session_overrides(root):
    config = OmegaConf.create(CONFIG_YAML)
    dataset = ChunkDataset(str(root), modality_config=_config(), sample_times=config)
    np.testing.assert_array_equal(dataset._valid_screen_times, [2.2, 12.1])

    # Overrides are looked up by the session's folder name.
    config.sessions = {root.name: {"where": "engagement"}}
    dataset = ChunkDataset(str(root), modality_config=_config(), sample_times=config)
    np.testing.assert_array_equal(dataset._valid_screen_times, [2.2, 8.4, 12.1])


def test_dataset_config_entry_reaches_chunk_dataset(root):
    dataset_config = OmegaConf.create(
        {"modality_config": _config(), "sample_times": OmegaConf.create(CONFIG_YAML)}
    )
    dataset = ChunkDataset(str(root), **dataset_config)
    assert len(dataset) == 2
