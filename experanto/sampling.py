"""Sample time sources and filters.

A :class:`SampleTimeSource` proposes candidate sample times for a session, and a
:class:`Filter` says which time intervals of a session are valid. Both are
descriptions: constructing one stores its arguments and reads no data. They
name devices by folder name, so one source works for every session of a
multi-session dataset. Calling a source on an
:class:`~experanto.experiment.Experiment` returns the times:

>>> onsets = Events("breathing_events", "first_prex")
>>> engagement = Interval("trials", "engagement")
>>> source = onsets.where(engagement)
>>> times = source(experiment)  # doctest: +SKIP

Filters compose with ``&`` (both), ``|`` (either), ``~`` (not) and
:meth:`Filter.overlapping` (whole rows that overlap another filter). They
return rows of half-open ``[start, end)`` intervals and never merge rows.
Merging happens only in :meth:`SampleTimeSource.where` with ``merge=True``,
or with :func:`~experanto.intervals.merge_intervals`.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from .intervals import (
    IntervalSource,
    MissingIntervals,
    as_interval_array,
    complement_intervals,
    intersect_intervals,
    overlapping_rows,
    times_in_intervals,
)

if TYPE_CHECKING:
    from .experiment import Experiment

__all__ = [
    "Filter",
    "Interval",
    "NanFree",
    "Custom",
    "RecordingTime",
    "SampleTimeSource",
    "Equidistant",
    "Events",
]

_MISSING_OPTIONS = ("error", "empty")


def _check_missing(missing: str) -> str:
    if missing not in _MISSING_OPTIONS:
        raise ValueError(f"missing must be one of {_MISSING_OPTIONS}, got {missing!r}.")
    return missing


def _get_device(experiment: Experiment, device: str, missing: str):
    """Return the device, or None if it is absent and ``missing="empty"``."""
    if device in experiment.devices:
        return experiment.devices[device]
    if missing == "empty":
        return None
    raise KeyError(
        f"Session {experiment.root_folder} has no device '{device}'. "
        f"Devices: {list(experiment.devices)}. Pass missing='empty' to treat "
        "it as having no intervals."
    )


def _empty() -> np.ndarray:
    return np.empty((0, 2), dtype=np.float64)


def _recorded_range(experiment: Experiment) -> tuple[float, float]:
    """Latest start and earliest end over all loaded devices."""
    ranges = [experiment.get_valid_range(name) for name in experiment.devices]
    return max(r[0] for r in ranges), min(r[1] for r in ranges)


# Filters


class Filter(ABC):
    """Base class of filters.

    A filter is evaluated on an experiment with :meth:`intervals` and returns
    a float array of shape ``(n, 2)`` of half-open ``[start, end)`` intervals
    in seconds, sorted by start. Rows are never merged, so each row keeps the
    meaning it had in the input, for example one row per trial.
    """

    @abstractmethod
    def intervals(self, experiment: Experiment) -> np.ndarray:
        """Return the valid intervals of this session."""

    def devices(self) -> set[str]:
        """Return the names of the devices this filter reads."""
        device = getattr(self, "device", None)
        return {device} if device is not None else set()

    def __and__(self, other: Filter) -> Filter:
        return _And(self, _as_filter(other))

    def __or__(self, other: Filter) -> Filter:
        return _Or(self, _as_filter(other))

    def __invert__(self) -> Filter:
        return _Not(self)

    def overlapping(self, other: Filter) -> Filter:
        """Keep the rows of this filter that overlap a row of ``other``.

        Rows are kept whole. A zero-length row of ``other`` (a single time
        point, such as an optogenetic pulse stored as one sample) counts when
        it lies inside a row.
        """
        return _Overlapping(self, _as_filter(other))


def _as_filter(value: Any) -> Filter:
    if not isinstance(value, Filter):
        raise TypeError(f"Expected a Filter, got {type(value).__name__}.")
    return value


class Interval(Filter):
    """The intervals a device provides.

    Parameters
    ----------
    device : str
        Folder name of a device whose interpolator is an
        :class:`~experanto.intervals.IntervalSource`.
    query : optional
        Passed to the device's ``intervals`` method, which decides what it
        means: a ``time_interval`` device takes a label, and a screen takes a
        dict of trial metadata fields that must all match, or a callable that
        receives a trial's metadata and returns whether to keep it. A device
        raises ``TypeError`` for a query type it does not accept.
    missing : {"error", "empty"}, default="error"
        What to do when the session has no such device or the device has no
        such label or field. ``"empty"`` treats them as having no intervals. A
        missing device is expected (a session without opto has no ``opto``
        folder) and passes silently. A device that exists but lacks the label
        or field gives a warning, since a misspelled name looks the same: with
        ``missing="empty"``, ``Interval("opto", "plse")`` selects nothing in
        every session, and the warning is the only sign of the typo.

    Examples
    --------
    >>> Interval("trials", "engagement")  # a time_interval label
    Interval('trials', 'engagement')
    >>> Interval("screen", {"modality": "image", "tier": "train"})  # screen trials
    Interval('screen', {'modality': 'image', 'tier': 'train'})
    """

    def __init__(self, device: str, query: Any = None, *, missing: str = "error"):
        if not isinstance(device, str):
            raise TypeError(
                "Interval takes a device name, so that it reads the intervals of "
                f"the experiment it is evaluated on; got {type(device).__name__}."
            )
        self.device = device
        self.query = query
        self.missing = _check_missing(missing)

    def intervals(self, experiment: Experiment) -> np.ndarray:
        device = _get_device(experiment, self.device, self.missing)
        if device is None:
            return _empty()
        if not isinstance(device, IntervalSource):
            raise TypeError(
                f"'{self.device}' ({type(device).__name__}) provides no intervals."
            )
        try:
            rows = device.intervals(self.query)
        except MissingIntervals as e:
            if self.missing == "empty":
                warnings.warn(
                    f"Session {experiment.root_folder}: {e.args[0] if e.args else e} "
                    f"{self!r} is treated as having no intervals; check the "
                    "spelling if this is unexpected.",
                    UserWarning,
                    stacklevel=2,
                )
                return _empty()
            raise
        return as_interval_array(rows)

    def __repr__(self) -> str:
        parts = [repr(self.device)]
        if self.query is not None:
            parts.append(repr(self.query))
        if self.missing != "error":
            parts.append(f"missing={self.missing!r}")
        return f"Interval({', '.join(parts)})"


class NanFree(Filter):
    """The stretches of a sequence device without NaN, as today's ``nan_filter``.

    Parameters
    ----------
    device : str
        Folder name of a sequence device.
    vicinity : float, default=0.05
        Half-width in seconds of the stretch excluded around each NaN sample.
    missing : {"error", "empty"}, default="error"
        What to do when the session has no such device.
    """

    def __init__(self, device: str, vicinity: float = 0.05, missing: str = "error"):
        self.device = device
        self.vicinity = vicinity
        self.missing = _check_missing(missing)

    def intervals(self, experiment: Experiment) -> np.ndarray:
        from .filters.common_filters import nan_filter

        device = _get_device(experiment, self.device, self.missing)
        if device is None:
            return _empty()
        return as_interval_array(nan_filter(vicinity=self.vicinity)(device_=device))

    def __repr__(self) -> str:
        return f"NanFree({self.device!r}, vicinity={self.vicinity!r})"


class Custom(Filter):
    """Intervals from any function.

    Parameters
    ----------
    fn : callable
        Without ``device``, called as ``fn(experiment)``. With ``device``,
        called as ``fn(device_=experiment.devices[device])``, which is how
        today's ``filters`` entries are called. It returns an array of shape
        ``(n, 2)`` or a list of :class:`~experanto.intervals.TimeInterval`.
    device : str, optional
        Folder name of the device passed to ``fn``.
    missing : {"error", "empty"}, default="error"
        What to do when the session has no such device.

    Examples
    --------
    >>> from experanto.filters.common_filters import nan_filter
    >>> Custom(nan_filter(vicinity=0.1), device="treadmill")  # doctest: +ELLIPSIS
    Custom(...)
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        device: str | None = None,
        missing: str = "error",
    ) -> None:
        if not callable(fn):
            raise TypeError(f"fn must be callable, got {type(fn).__name__}.")
        self.fn = fn
        self.device = device
        self.missing = _check_missing(missing)

    def intervals(self, experiment: Experiment) -> np.ndarray:
        if self.device is None:
            return as_interval_array(self.fn(experiment))
        device = _get_device(experiment, self.device, self.missing)
        if device is None:
            return _empty()
        return as_interval_array(self.fn(device_=device))

    def __repr__(self) -> str:
        name = getattr(self.fn, "__qualname__", repr(self.fn))
        device = f", device={self.device!r}" if self.device is not None else ""
        return f"Custom({name}{device})"


class RecordingTime(Filter):
    """The time range in which every loaded device recorded.

    One row, from the latest start time to the earliest end time over all
    loaded devices, the range :class:`Equidistant` samples from. With a
    window, it keeps only start times whose whole chunk lies in the
    recording:

    >>> Equidistant(rate=30).where(RecordingTime(), window=(0, 2.0))  # doctest: +ELLIPSIS
    Equidistant(...).where(RecordingTime(), ...)
    """

    def intervals(self, experiment: Experiment) -> np.ndarray:
        start, end = _recorded_range(experiment)
        if start >= end:
            return _empty()
        return np.array([[start, end]], dtype=np.float64)

    def __repr__(self) -> str:
        return "RecordingTime()"


class _And(Filter):
    def __init__(self, left: Filter, right: Filter) -> None:
        self.left, self.right = left, right

    def devices(self) -> set[str]:
        return self.left.devices() | self.right.devices()

    def intervals(self, experiment: Experiment) -> np.ndarray:
        return intersect_intervals(
            self.left.intervals(experiment), self.right.intervals(experiment)
        )

    def __repr__(self) -> str:
        return f"({self.left!r} & {self.right!r})"


class _Or(Filter):
    def __init__(self, left: Filter, right: Filter) -> None:
        self.left, self.right = left, right

    def devices(self) -> set[str]:
        return self.left.devices() | self.right.devices()

    def intervals(self, experiment: Experiment) -> np.ndarray:
        return as_interval_array(
            np.concatenate(
                [self.left.intervals(experiment), self.right.intervals(experiment)]
            )
        )

    def __repr__(self) -> str:
        return f"({self.left!r} | {self.right!r})"


class _Not(Filter):
    """The gaps of the merged intervals within the experiment's time range,
    ``[experiment.start_time, experiment.end_time)``."""

    def __init__(self, inner: Filter) -> None:
        self.inner = inner

    def devices(self) -> set[str]:
        return self.inner.devices()

    def intervals(self, experiment: Experiment) -> np.ndarray:
        return complement_intervals(
            self.inner.intervals(experiment),
            float(experiment.start_time),
            float(experiment.end_time),
        )

    def __repr__(self) -> str:
        return f"~{self.inner!r}"


class _Overlapping(Filter):
    def __init__(self, rows: Filter, other: Filter) -> None:
        self.rows, self.other = rows, other

    def devices(self) -> set[str]:
        return self.rows.devices() | self.other.devices()

    def intervals(self, experiment: Experiment) -> np.ndarray:
        return overlapping_rows(
            self.rows.intervals(experiment), self.other.intervals(experiment)
        )

    def __repr__(self) -> str:
        return f"{self.rows!r}.overlapping({self.other!r})"


# Sample time sources


class SampleTimeSource(ABC):
    """Base class of sample time sources.

    Calling a source on an experiment returns a sorted 1-D float array of
    candidate times in seconds.
    """

    @abstractmethod
    def __call__(self, experiment: Experiment) -> np.ndarray:
        """Return the candidate times of this session."""

    def devices(self) -> set[str]:
        """Return the names of the devices this source and its filters read.

        :class:`Equidistant` reads the time range of every loaded device and
        names none.
        """
        device = getattr(self, "device", None)
        return {device} if device is not None else set()

    def where(
        self,
        filter: Filter,
        window: tuple[float, float] | None = None,
        merge: bool = True,
    ) -> SampleTimeSource:
        """Return a source that keeps only the candidates the filter allows.

        Parameters
        ----------
        filter : Filter
            The valid intervals.
        window : tuple of float, optional
            ``(before, after)`` in seconds. If given, a candidate ``t`` is kept
            only when the whole window ``[t + before, t + after)`` lies in the
            valid intervals. Without it, ``t`` itself must lie in them.
        merge : bool, default=True
            With a window, whether the filter's rows are merged first, so a
            window may span consecutive rows (for example consecutive training
            trials). With ``merge=False`` the window must lie inside a single
            row. Without a window it makes no difference.

        Returns
        -------
        SampleTimeSource
            A new source. Nothing is evaluated until it is called.
            ``source.where(f).where(g)`` keeps the same times as
            ``source.where(f & g)``.
        """
        return _Filtered(self, _as_filter(filter), window=window, merge=merge)


class Equidistant(SampleTimeSource):
    """Times spaced ``1 / rate`` apart over the range every device recorded.

    The range runs from the latest start time to the earliest end time over
    all loaded devices, shrunk by ``margin`` seconds at each end, as
    :class:`~experanto.datasets.ChunkDataset` computes it today.

    Parameters
    ----------
    rate : float
        Rate in Hz.
    stride : int, default=1
        Keep every ``stride``-th time.
    margin : float, default=0.5
        Seconds removed at each end of the range.
    """

    def __init__(self, rate: float, stride: int = 1, margin: float = 0.5) -> None:
        if rate <= 0:
            raise ValueError(f"rate must be positive, got {rate}.")
        if int(stride) != stride or stride < 1:
            raise ValueError(f"stride must be a positive integer, got {stride}.")
        if margin < 0:
            raise ValueError(f"margin must not be negative, got {margin}.")
        self.rate = rate
        self.stride = int(stride)
        self.margin = margin

    def __call__(self, experiment: Experiment) -> np.ndarray:
        start, end = _recorded_range(experiment)
        start, end = start + self.margin, end - self.margin
        if start >= end:
            raise ValueError(
                f"Session {experiment.root_folder}: the devices share no time range "
                f"after removing a margin of {self.margin} s at each end."
            )
        return np.arange(start, end, 1.0 / self.rate)[:: self.stride]

    def __repr__(self) -> str:
        return f"Equidistant(rate={self.rate!r}, stride={self.stride!r}, margin={self.margin!r})"


class Events(SampleTimeSource):
    """The event times of one channel of an ``events`` (or ``spikes``) device.

    Parameters
    ----------
    device : str
        Folder name of the events device.
    channel : int or str
        Channel index, or name if the device's ``meta.yml`` gives
        ``channel_names``.
    missing : {"error", "empty"}, default="error"
        What to do when the session has no such device or channel.
        ``"empty"`` gives no events. A missing device passes silently. A
        device that exists but lacks the channel gives a warning, since a
        misspelled channel name looks the same: with ``missing="empty"``, a
        typo yields no samples in every session, and the warning is the only
        sign of it.
    """

    def __init__(self, device: str, channel: int | str, missing: str = "error"):
        self.device = device
        self.channel = channel
        self.missing = _check_missing(missing)

    def __call__(self, experiment: Experiment) -> np.ndarray:
        from .interpolators import EventInterpolator

        device = _get_device(experiment, self.device, self.missing)
        if device is None:
            return np.empty(0, dtype=np.float64)
        if not isinstance(device, EventInterpolator):
            raise TypeError(
                f"'{self.device}' ({type(device).__name__}) is not an events device."
            )
        try:
            (times,) = device.events_between(-np.inf, np.inf, [self.channel])
        except (KeyError, IndexError, ValueError) as e:
            if self.missing == "empty":
                warnings.warn(
                    f"Session {experiment.root_folder}: {e.args[0] if e.args else e} "
                    f"{self!r} is treated as having no events; check the "
                    "spelling if this is unexpected.",
                    UserWarning,
                    stacklevel=2,
                )
                return np.empty(0, dtype=np.float64)
            raise
        return np.sort(times)

    def __repr__(self) -> str:
        return f"Events({self.device!r}, {self.channel!r})"


class _Filtered(SampleTimeSource):
    def __init__(
        self,
        source: SampleTimeSource,
        filter: Filter,
        window: tuple[float, float] | None,
        merge: bool,
    ) -> None:
        if window is not None:
            before, after = window
            if after < before:
                raise ValueError(f"window must satisfy before <= after, got {window}.")
            window = (float(before), float(after))
        self.source = source
        self.filter = filter
        self.window = window
        self.merge = merge

    def devices(self) -> set[str]:
        return self.source.devices() | self.filter.devices()

    def __call__(self, experiment: Experiment) -> np.ndarray:
        times = self.source(experiment)
        keep = times_in_intervals(
            times, self.filter.intervals(experiment), self.window, self.merge
        )
        return times[keep]

    def __repr__(self) -> str:
        return (
            f"{self.source!r}.where({self.filter!r}, window={self.window!r}, "
            f"merge={self.merge!r})"
        )
