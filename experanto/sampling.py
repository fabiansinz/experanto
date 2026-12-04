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

Filters compose with ``&`` (both), ``|`` (either), ``~`` (not),
:meth:`Filter.overlapping` (whole rows that overlap another filter) and
:meth:`Filter.extend` (a margin around every row). They return rows of
half-open ``[start, end)`` intervals and never merge rows.
:func:`check_disjoint` checks that filters, such as the training,
validation and test conditions, share no time on a session.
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
    "check_disjoint",
    "SampleTimeSource",
    "Equidistant",
    "Events",
    "from_config",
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


_RANGE_MODES = ("intersection", "union")


def _recorded_range(
    experiment: Experiment,
    devices: tuple[str, ...] | None = None,
    mode: str = "intersection",
) -> tuple[float, float]:
    """The range in which the devices recorded.

    With ``mode="intersection"``, from the latest start to the earliest end
    over the devices; with ``mode="union"``, from the earliest start to the
    latest end. ``devices=None`` means every loaded device.
    """
    if devices is None:
        names = list(experiment.devices)
    else:
        for name in devices:
            _get_device(experiment, name, "error")  # raises for a missing device
        names = list(devices)
    ranges = [experiment.get_valid_range(name) for name in names]
    starts = [r[0] for r in ranges]
    ends = [r[1] for r in ranges]
    if mode == "union":
        return min(starts), max(ends)
    return max(starts), min(ends)


def _range_options(devices, mode: str) -> tuple[str, ...] | None:
    """Check the arguments shared by RecordingTime and return the devices."""
    if mode not in _RANGE_MODES:
        raise ValueError(f"mode must be one of {_RANGE_MODES}, got {mode!r}.")
    if devices is None:
        return None
    if isinstance(devices, str):
        devices = [devices]
    devices = tuple(devices)
    if not devices:
        raise ValueError("devices must name at least one device, or be None for all.")
    for name in devices:
        if not isinstance(name, str):
            raise TypeError(
                f"devices must be device names (str), got {type(name).__name__}."
            )
    return devices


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

    def extend(self, before: float, after: float) -> Filter:
        """Extend every row by ``before`` seconds at its start and ``after`` at its end.

        Each row ``[s, e)`` becomes ``[s - before, e + after)``. Rows stay
        separate, so a filter with one row per trial still has one row per
        trial, and extended rows may overlap. Rows are not clipped to the
        session. Like every filter operation, this returns a new filter.

        Extending distributes over ``|`` but not over ``&`` or ``~``. In
        particular, ``(~f).extend(m, m)`` grows the gaps of ``f`` into ``f``,
        while ``~f.extend(m, m)``, which Python reads as
        ``~(f.extend(m, m))``, removes ``m`` seconds around every row of
        ``f``.

        Parameters
        ----------
        before, after : float
            Seconds added before the start and after the end of each row.
            Both must be non-negative.

        Examples
        --------
        Training chunks with 0.5 s of context on each side, kept at least
        2 s away from every validation and test trial:

        >>> held_out = Interval("screen", {"tier": "validation"}) | Interval(
        ...     "screen", {"tier": "test"}
        ... )
        >>> Equidistant(rate=30).where(
        ...     ~held_out.extend(2.0, 2.0) & RecordingTime(), window=(-0.5, 2.5)
        ... )  # doctest: +ELLIPSIS
        Equidistant(...).where(...)
        """
        return _Extended(self, before, after)


def _postfix_operand(filter: Filter) -> str:
    """The repr of ``filter`` as the operand of a method call."""
    text = repr(filter)
    return f"({text})" if isinstance(filter, _Not) else text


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
    """The time range in which the devices recorded.

    One row. By default it runs from the latest start time to the earliest
    end time over all loaded devices, so every device recorded throughout.
    With a window, it keeps only start times whose whole chunk lies in the
    recording:

    >>> Equidistant(rate=30).where(RecordingTime(), window=(0, 2.0))  # doctest: +ELLIPSIS
    Equidistant(...).where(RecordingTime(), ...)

    Parameters
    ----------
    devices : list of str, optional
        The devices whose ranges are combined, by folder name. A single name
        is accepted as well. Default: every loaded device. A listed device
        the session does not have raises :class:`KeyError`.
    mode : {"intersection", "union"}, default="intersection"
        ``"intersection"`` runs from the latest start to the earliest end,
        so every listed device recorded throughout. ``"union"`` runs from the
        earliest start to the latest end, so at least one of them recorded
        at each end. :class:`~experanto.datasets.ChunkDataset` still requires
        every chunk to lie in the range of each device it loads.

    Examples
    --------
    >>> RecordingTime(devices=["responses", "screen"])
    RecordingTime(devices=['responses', 'screen'])
    >>> RecordingTime(mode="union")
    RecordingTime(mode='union')
    """

    def __init__(self, devices=None, mode: str = "intersection") -> None:
        self.device_names = _range_options(devices, mode)
        self.mode = mode

    def devices(self) -> set[str]:
        return set(self.device_names or ())

    def intervals(self, experiment: Experiment) -> np.ndarray:
        start, end = _recorded_range(experiment, self.device_names, self.mode)
        if start >= end:
            return _empty()
        return np.array([[start, end]], dtype=np.float64)

    def __repr__(self) -> str:
        args = []
        if self.device_names is not None:
            args.append(f"devices={list(self.device_names)!r}")
        if self.mode != "intersection":
            args.append(f"mode={self.mode!r}")
        return f"RecordingTime({', '.join(args)})"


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
        return f"{_postfix_operand(self.rows)}.overlapping({self.other!r})"


class _Extended(Filter):
    def __init__(self, inner: Filter, before: float, after: float) -> None:
        for name, value in (("before", before), ("after", after)):
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.number)
            ):
                raise TypeError(f"{name} must be a number of seconds, got {value!r}.")
            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    f"{name} must be a non-negative number, got {value!r}."
                )
        self.inner = inner
        self.before, self.after = float(before), float(after)

    def devices(self) -> set[str]:
        return self.inner.devices()

    def intervals(self, experiment: Experiment) -> np.ndarray:
        rows = as_interval_array(self.inner.intervals(experiment))
        return rows + np.array([-self.before, self.after])

    def __repr__(self) -> str:
        return f"{_postfix_operand(self.inner)}.extend({self.before!r}, {self.after!r})"


# Sample time sources


def check_disjoint(experiment: Experiment, **filters: Filter) -> None:
    """Raise if any two of the filters overlap on the experiment.

    Rows that only touch, such as ``[0, 10)`` and ``[10, 20)``, do not
    overlap. Checking the filters is enough: ``where(f, window=w)`` keeps a
    time only when its whole window lies in ``f``, so if the filters are
    disjoint, so are the windows sampled from them. This holds only when each
    ``where`` uses a window that covers the chunk and the context the model
    reads.

    Parameters
    ----------
    experiment : Experiment
        The session to check.
    **filters : Filter
        At least two filters, named for the error message.

    Raises
    ------
    ValueError
        Naming each overlapping pair, the number of overlapping intervals and
        the first of them.

    Examples
    --------
    >>> val = Interval("screen", {"tier": "validation"})
    >>> test = Interval("screen", {"tier": "test"})
    >>> held_out = (val | test).extend(2.0, 2.0)
    >>> check_disjoint(
    ...     experiment,
    ...     train=~held_out & RecordingTime(),
    ...     val=val.extend(2.0, 2.0),
    ...     test=test.extend(2.0, 2.0),
    ... )  # doctest: +SKIP
    """
    if len(filters) < 2:
        raise ValueError("check_disjoint needs at least two filters.")
    for name, f in filters.items():
        if not isinstance(f, Filter):
            raise TypeError(f"{name} must be a Filter, got {type(f).__name__}.")
    rows = {name: f.intervals(experiment) for name, f in filters.items()}
    names = list(filters)
    problems = []
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            overlap = intersect_intervals(rows[first], rows[second])
            if len(overlap):
                start, end = overlap[0]
                problems.append(
                    f"'{first}' and '{second}' overlap in {len(overlap)} "
                    f"interval(s), the first [{start}, {end})."
                )
    if problems:
        raise ValueError("The filters are not disjoint: " + " ".join(problems))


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
    """Times spaced ``1 / rate`` apart over the whole session.

    The times start at the earliest start time over all loaded devices and
    stop before the latest end time, so near the ends some devices may have
    no data. Apply :class:`RecordingTime` to choose the range, with a window
    that covers the chunk:

    >>> Equidistant(rate=30).where(RecordingTime(), window=(0, 2.0))  # doctest: +ELLIPSIS
    Equidistant(...).where(RecordingTime(), ...)

    Parameters
    ----------
    rate : float
        Rate in Hz.
    stride : int, default=1
        Keep every ``stride``-th time.
    """

    def __init__(self, rate: float, stride: int = 1) -> None:
        if rate <= 0:
            raise ValueError(f"rate must be positive, got {rate}.")
        if int(stride) != stride or stride < 1:
            raise ValueError(f"stride must be a positive integer, got {stride}.")
        self.rate = rate
        self.stride = int(stride)

    def __call__(self, experiment: Experiment) -> np.ndarray:
        start, end = _recorded_range(experiment, mode="union")
        return np.arange(start, end, 1.0 / self.rate)[:: self.stride]

    def __repr__(self) -> str:
        return f"Equidistant(rate={self.rate!r}, stride={self.stride!r})"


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
            # With one channel, the first element is its times in both forms:
            # a list of arrays, or (times, offsets) with events_format="flat".
            times = device.events_between(-np.inf, np.inf, [self.channel])[0]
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


# Dataset configs


_CONFIG_KEYS = {"source", "filters", "where", "window", "merge", "sessions"}


def _instantiate(node: Any, path: str) -> Any:
    """Build objects from ``_target_`` entries, recursively, without Hydra.

    A mapping with ``_target_`` is replaced by the result of calling the named
    callable with the mapping's other entries as keyword arguments, and with
    ``_args_`` as positional arguments. Other mappings and lists are walked.
    """
    import importlib

    if isinstance(node, dict):
        if "_target_" in node:
            target = node["_target_"]
            if not isinstance(target, str) or "." not in target:
                raise ValueError(
                    f"{path}._target_ must be a dotted path, got {target!r}."
                )
            module_name, name = target.rsplit(".", 1)
            try:
                func = getattr(importlib.import_module(module_name), name)
            except (ImportError, AttributeError) as e:
                raise ValueError(f"{path}: cannot import {target}: {e}") from e
            args = [
                _instantiate(a, f"{path}._args_[{i}]")
                for i, a in enumerate(node.get("_args_", []))
            ]
            kwargs = {
                k: _instantiate(v, f"{path}.{k}")
                for k, v in node.items()
                if k not in ("_target_", "_args_")
            }
            return func(*args, **kwargs)
        return {k: _instantiate(v, f"{path}.{k}") for k, v in node.items()}
    if isinstance(node, list):
        return [_instantiate(v, f"{path}[{i}]") for i, v in enumerate(node)]
    return node


def _is_number(node: Any) -> bool:
    import ast

    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _evaluate_where(expression: str, filters: dict[str, Filter]) -> Filter:
    """Combine named filters with a restricted Python expression.

    Allowed are names of filters, ``&``, ``|``, ``~``, ``.overlapping(...)``,
    ``.extend(before, after)`` with two numbers, and parentheses.
    """
    import ast

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"where: cannot parse {expression!r}: {e.msg}") from e

    def build(node: ast.AST) -> Filter:
        if isinstance(node, ast.Name):
            if node.id not in filters:
                raise ValueError(
                    f"where: unknown filter {node.id!r}. Filters: {list(filters)}"
                )
            return filters[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            return build(node.left) & build(node.right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return build(node.left) | build(node.right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return ~build(node.operand)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "overlapping"
            and len(node.args) == 1
            and not node.keywords
        ):
            return build(node.func.value).overlapping(build(node.args[0]))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "extend"
        ):
            margins = list(node.args) + [k.value for k in node.keywords]
            names = [k.arg for k in node.keywords]
            if (
                len(margins) == 2
                and names in ([], ["after"], ["before", "after"])
                and all(_is_number(m) for m in margins)
            ):
                before, after = (m.value for m in margins)  # type: ignore[attr-defined]
                return build(node.func.value).extend(before, after)
            raise ValueError(
                f"where: {ast.unparse(node)!r} is not allowed. .extend takes two "
                "numbers, before and after, such as .extend(2.0, 2.0)."
            )
        raise ValueError(
            f"where: {ast.unparse(node)!r} is not allowed. Use filter names, &, |, "
            "~, .overlapping(...), .extend(before, after) and parentheses."
        )

    return build(tree.body)


def _to_container(config: Any) -> Any:
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf
    except ImportError:  # pragma: no cover
        return config
    if isinstance(config, (DictConfig, ListConfig)):
        return OmegaConf.to_container(config, resolve=True)
    return config


def from_config(config: Any, session: str | None = None) -> SampleTimeSource:
    """Build a sample time source from a config.

    Parameters
    ----------
    config : dict or DictConfig
        A mapping with these keys:

        ``source``
            A ``_target_`` entry that builds a :class:`SampleTimeSource`.
        ``filters`` (optional)
            Named ``_target_`` entries that build :class:`Filter` objects.
        ``where`` (optional)
            An expression that combines the named filters with ``&``, ``|``,
            ``~``, ``.overlapping(...)``, ``.extend(before, after)`` with two
            numbers, and parentheses. Without it, all filters are
            intersected.
        ``window``, ``merge`` (optional)
            Passed to :meth:`SampleTimeSource.where`.
        ``sessions`` (optional)
            Overrides by session name. Each value holds any of the keys above
            and replaces them for that session; named filters are replaced one
            by one.

        ``_target_`` entries are resolved by experanto itself: the named
        callable is imported and called with the entry's other keys as
        keyword arguments (and ``_args_`` as positional arguments).

        .. warning::

           A ``_target_`` entry imports and calls whatever it names, as
           Hydra's ``instantiate`` does. Load configs only from sources you
           trust.
    session : str, optional
        Name of the session, to apply its overrides.

    Returns
    -------
    SampleTimeSource

    Examples
    --------
    >>> source = from_config({
    ...     "source": {"_target_": "experanto.sampling.Events",
    ...                "device": "breathing_events", "channel": "first_prex"},
    ...     "filters": {
    ...         "engagement": {"_target_": "experanto.sampling.Interval",
    ...                        "device": "trials", "query": "engagement"},
    ...         "trials": {"_target_": "experanto.sampling.Interval",
    ...                    "device": "trials", "query": "all"},
    ...         "opto": {"_target_": "experanto.sampling.Interval",
    ...                  "device": "opto", "query": "pulse", "missing": "empty"},
    ...     },
    ...     "where": "engagement & ~trials.overlapping(opto)",
    ... })
    """
    config = _to_container(config)
    if not isinstance(config, dict):
        raise TypeError(f"A sampling config is a mapping, got {type(config).__name__}.")
    unknown = set(config) - _CONFIG_KEYS
    if unknown:
        raise ValueError(
            f"Unknown sampling config keys {sorted(unknown)}. "
            f"Allowed: {sorted(_CONFIG_KEYS)}."
        )
    config = dict(config)
    sessions = config.pop("sessions", None) or {}
    if session is not None and session in sessions:
        override = sessions[session] or {}
        unknown = set(override) - (_CONFIG_KEYS - {"sessions"})
        if unknown:
            raise ValueError(f"sessions.{session}: unknown keys {sorted(unknown)}.")
        for key, value in override.items():
            if key == "filters":
                config["filters"] = {**(config.get("filters") or {}), **(value or {})}
            else:
                config[key] = value

    if "source" not in config:
        raise ValueError("A sampling config needs a 'source'.")
    source = _instantiate(config["source"], "source")
    if not isinstance(source, SampleTimeSource):
        raise TypeError(
            f"source must build a SampleTimeSource, got {type(source).__name__}."
        )

    filters = {}
    for name, entry in (config.get("filters") or {}).items():
        f = _instantiate(entry, f"filters.{name}")
        if not isinstance(f, Filter):
            raise TypeError(
                f"filters.{name} must build a Filter, got {type(f).__name__}."
            )
        filters[name] = f

    where = config.get("where")
    if where is not None:
        combined = _evaluate_where(where, filters)
    elif filters:
        combined = None
        for f in filters.values():
            combined = f if combined is None else combined & f
    else:
        combined = None

    window = config.get("window")
    if window is not None:
        window = tuple(window)
        if len(window) != 2:
            raise ValueError(f"window must be [before, after], got {list(window)}.")
    if combined is None:
        if window is not None:
            raise ValueError("window needs filters to apply to.")
        return source
    return source.where(combined, window=window, merge=config.get("merge", True))
