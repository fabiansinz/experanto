"""Write a small synthetic session with the devices the sampling tests need."""

import json
from pathlib import Path

import numpy as np
import yaml

from .create_sequence_data import _generate_sequence_data

DURATION = 20.0

# Trials of the `trials` device, all [start, end) in seconds.
TRIALS_ALL = [[2.0, 4.0], [5.0, 7.0], [8.0, 10.0], [12.0, 14.0]]
TRIALS_ENGAGEMENT = [[2.0, 4.0], [8.0, 10.0], [12.0, 14.0]]
# One opto pulse stored as a single sample, inside the third trial.
OPTO_PULSE = [[9.0, 9.0]]

# Screen: one frame per trial, a flip every 0.5 s from 0 to 19.5 s.
SCREEN_FLIP = 0.5
# Image trials from 0 s to 6 s are train, 6 s to 8 s test, then a blank, then
# train images again, a blank and test images up to the end.
SCREEN_TRIALS = (
    [("image", "train")] * 12
    + [("image", "test")] * 4
    + [("blank", None)] * 2
    + [("image", "train")] * 12
    + [("blank", None)] * 2
    + [("image", "test")] * 8
)

# Breathing is sampled at 10 Hz from 0 s; one NaN at 10.0 s.
NAN_SAMPLE = 100

EVENT_CHANNELS = {
    "inh": [1.0, 2.5, 3.0, 6.0, 9.5, 13.0, 15.0],
    "first_prex": [2.2, 5.3, 8.4, 12.1, 19.9],
}


def _write_yaml(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(data, f)


def write_time_interval_device(folder: Path, labels: dict) -> None:
    folder.mkdir(parents=True)
    meta = {
        "modality": "time_interval",
        "start_time": 0.0,
        "end_time": DURATION,
        "labels": {label: f"{label}.npy" for label in labels},
    }
    _write_yaml(folder / "meta.yml", meta)
    for label, rows in labels.items():
        np.save(
            folder / f"{label}.npy", np.array(rows, dtype=np.float64).reshape(-1, 2)
        )


def write_screen_device(folder: Path) -> None:
    (folder / "data").mkdir(parents=True)
    timestamps = np.arange(len(SCREEN_TRIALS)) * SCREEN_FLIP
    np.save(folder / "timestamps.npy", timestamps)
    combined = {}
    for i, (modality, tier) in enumerate(SCREEN_TRIALS):
        meta = {"modality": modality, "first_frame_idx": i, "image_size": [4, 4]}
        if tier is not None:
            meta["tier"] = tier
        if modality == "blank":
            meta["interleave_value"] = 0.0
        else:
            np.save(folder / "data" / f"{i:05d}.npy", np.zeros((4, 4), np.float32))
        combined[f"{i:05d}"] = meta
    with open(folder / "combined_meta.json", "w") as f:
        json.dump(combined, f)
    _write_yaml(folder / "meta.yml", {"modality": "screen"})


def write_events_device(folder: Path) -> None:
    folder.mkdir(parents=True)
    names = list(EVENT_CHANNELS)
    flat = np.concatenate([EVENT_CHANNELS[n] for n in names]).astype(np.float64)
    offsets = np.cumsum([0] + [len(EVENT_CHANNELS[n]) for n in names]).tolist()
    np.save(folder / "events.npy", flat)
    meta = {
        "modality": "events",
        "n_signals": len(names),
        "channel_offsets": offsets,
        "channel_names": names,
        "start_time": 0.0,
        "end_time": DURATION,
    }
    _write_yaml(folder / "meta.yml", meta)


def write_session(root: Path, with_opto: bool = True) -> dict:
    """Write the session and return a modality config that loads every device."""
    root = Path(root)
    write_time_interval_device(
        root / "trials", {"all": TRIALS_ALL, "engagement": TRIALS_ENGAGEMENT}
    )
    if with_opto:
        write_time_interval_device(root / "opto", {"pulse": OPTO_PULSE})
    write_screen_device(root / "screen")
    write_events_device(root / "breathing_events")
    _generate_sequence_data(
        root / "breathing", n_signals=2, t_end=DURATION, sampling_rate=10.0
    )
    data = np.load(root / "breathing" / "data.npy")
    data[NAN_SAMPLE, 0] = np.nan
    np.save(root / "breathing" / "data.npy", data)
    names = ["trials", "screen", "breathing_events", "breathing"]
    if with_opto:
        names.append("opto")
    return {name: {"interpolation": {}} for name in names}
