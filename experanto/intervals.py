import typing
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Optional

import numpy as np


class TimeInterval(typing.NamedTuple):
    """A time interval represented by start and end times.

    Parameters
    ----------
    start : float
        Start time in seconds.
    end : float
        End time in seconds.

    Examples
    --------
    >>> interval = TimeInterval(0.0, 10.0)
    >>> 5.0 in interval
    True
    >>> 15.0 in interval
    False
    """

    start: float
    end: float

    def __contains__(self, time):
        return self.start <= time <= self.end

    def find_intersection_between_two_intervals(
        self, other_interval: "TimeInterval"
    ) -> Optional["TimeInterval"]:
        start = max(self.start, other_interval.start)
        end = min(self.end, other_interval.end)
        if start <= end:
            return TimeInterval(start, end)
        else:
            return None

    def __repr__(self) -> str:
        return f"TimeInterval(start={self.start}, end={self.end})"

    def intersect(self, times: np.ndarray) -> np.ndarray:
        return np.where((times >= self.start) & (times <= self.end))[0]


def uniquefy_interval_array(interval_array: list[TimeInterval]) -> list[TimeInterval]:
    """Merge overlapping or adjacent intervals into non-overlapping intervals.

    Parameters
    ----------
    interval_array : list of TimeInterval
        Input intervals, may overlap or be adjacent.

    Returns
    -------
    list of TimeInterval
        Non-overlapping intervals sorted by start time.
    """
    if not interval_array:
        return []

    # Sort intervals by start time
    sorted_intervals = sorted(interval_array, key=lambda x: x.start)

    unique_intervals = [sorted_intervals[0]]

    for current in sorted_intervals[1:]:
        previous = unique_intervals[-1]

        # If current interval overlaps or is adjacent to previous
        if current.start <= previous.end or current.start == previous.end:
            # Merge by creating new interval with max end time
            merged = TimeInterval(previous.start, max(previous.end, current.end))
            unique_intervals[-1] = merged
        else:
            unique_intervals.append(current)

    return unique_intervals


def find_intersection_between_two_interval_arrays(
    interval_array_1: list[TimeInterval], interval_array_2: list[TimeInterval]
) -> list[TimeInterval]:
    """Find the intersection of two interval arrays.

    Parameters
    ----------
    interval_array_1 : list of TimeInterval
        First set of intervals.
    interval_array_2 : list of TimeInterval
        Second set of intervals.

    Returns
    -------
    list of TimeInterval
        Intervals where both input arrays overlap.
    """
    # Sort both arrays by start time
    sorted_1 = sorted(interval_array_1, key=lambda x: x.start)
    sorted_2 = sorted(interval_array_2, key=lambda x: x.start)

    intersection_array = []
    i = j = 0

    while i < len(sorted_1) and j < len(sorted_2):
        interval_1 = sorted_1[i]
        interval_2 = sorted_2[j]

        # Check for intersection
        intersection = interval_1.find_intersection_between_two_intervals(interval_2)
        if intersection is not None:
            intersection_array.append(intersection)

        # Advance the interval with the earlier end point
        if interval_1.end < interval_2.end:
            i += 1
        else:
            j += 1

    return intersection_array


def find_intersection_across_arrays_of_intervals(
    intervals_array: list[list[TimeInterval]],
) -> list[TimeInterval]:
    """Find the common intersection across multiple interval arrays.

    Parameters
    ----------
    intervals_array : list of list of TimeInterval
        Multiple sets of intervals.

    Returns
    -------
    list of TimeInterval
        Intervals where all input arrays overlap.
    """
    common_interval_array = intervals_array[0]

    for interval_array in intervals_array[1:]:
        common_interval_array = find_intersection_between_two_interval_arrays(
            common_interval_array, interval_array
        )

    return uniquefy_interval_array(common_interval_array)


def find_union_across_arrays_of_intervals(
    intervals_array: list[list[TimeInterval]],
) -> list[TimeInterval]:
    """Find the union of multiple interval arrays.

    Parameters
    ----------
    intervals_array : list of list of TimeInterval
        Multiple sets of intervals.

    Returns
    -------
    list of TimeInterval
        Merged non-overlapping intervals covering all input intervals.
    """
    union_array = []
    for interval_array in intervals_array:
        union_array.extend(interval_array)
    return uniquefy_interval_array(union_array)


def find_complement_of_interval_array(
    start: float, end: float, interval_array: list[TimeInterval]
) -> list[TimeInterval]:
    """Find gaps not covered by intervals within a range.

    Parameters
    ----------
    start : float
        Start of the range.
    end : float
        End of the range.
    interval_array : list of TimeInterval
        Intervals to find the complement of.

    Returns
    -------
    list of TimeInterval
        Intervals representing uncovered gaps in ``[start, end]``.
    """
    if not interval_array:
        return [TimeInterval(start, end)]

    # Sort intervals by start time
    sorted_intervals = sorted(interval_array, key=lambda x: x.start)

    complement_intervals = []
    current_time = start

    for interval in sorted_intervals:
        # If there's a gap before current interval, add it
        if current_time < interval.start:
            complement_intervals.append(TimeInterval(current_time, interval.start))
        # Update current_time to the rightmost point we've seen
        current_time = max(current_time, interval.end)

    # Add final interval if there's space after the last interval
    if current_time < end:
        complement_intervals.append(TimeInterval(current_time, end))

    return complement_intervals


# stat information about valid intervals


def get_stats_for_valid_interval(
    intervals: list[TimeInterval], start_time: float, end_time: float
) -> str:
    """Calculate statistics about valid and invalid intervals within a range.

    Parameters
    ----------
    intervals : list of TimeInterval
        Valid time intervals.
    start_time : float
        Start of the analysis range.
    end_time : float
        End of the analysis range.

    Returns
    -------
    str
        Formatted string with statistics (duration, mean, std) for both
        valid and invalid intervals.
    """
    total_duration = end_time - start_time
    if total_duration <= 0:
        return "Error: Invalid time range (end_time <= start_time). Total duration must be positive."

    # Ensure intervals are unique and sorted, then clamp them to the analysis window
    unique_intervals = uniquefy_interval_array(intervals)
    valid_intervals_in_range = []
    for interval in unique_intervals:
        clamped_start = max(interval.start, start_time)
        clamped_end = min(interval.end, end_time)
        if (
            clamped_end > clamped_start
        ):  # Only consider intervals with positive duration within the range
            valid_intervals_in_range.append(TimeInterval(clamped_start, clamped_end))

    # Calculate stats for valid intervals
    if valid_intervals_in_range:
        valid_durations = np.array(
            [inv.end - inv.start for inv in valid_intervals_in_range]
        )
        total_valid_duration = np.sum(valid_durations)
        mean_valid_duration = np.mean(valid_durations)
        std_valid_duration = np.std(valid_durations)
        num_valid_intervals = len(valid_intervals_in_range)
    else:
        total_valid_duration = 0.0
        mean_valid_duration = 0.0
        std_valid_duration = 0.0
        num_valid_intervals = 0

    valid_percentage = (total_valid_duration / total_duration) * 100

    # Calculate stats for invalid intervals (complement)
    invalid_intervals = find_complement_of_interval_array(
        start_time, end_time, valid_intervals_in_range
    )

    if invalid_intervals:
        invalid_durations = np.array([inv.end - inv.start for inv in invalid_intervals])
        total_invalid_duration = np.sum(invalid_durations)
        mean_invalid_duration = np.mean(invalid_durations)
        std_invalid_duration = np.std(invalid_durations)
        num_invalid_intervals = len(invalid_intervals)
    else:
        total_invalid_duration = 0.0
        mean_invalid_duration = 0.0
        std_invalid_duration = 0.0
        num_invalid_intervals = 0

    invalid_percentage = (total_invalid_duration / total_duration) * 100

    # Format the results into a string
    stats_string = (
        f"Interval Statistics, Total Duration: {total_duration:.3f}s):\n"
        f"  Valid Intervals ({num_valid_intervals}):\n"
        f"    - Total Duration: {total_valid_duration:.3f}s ({valid_percentage:.2f}%)\n"
        f"    - Mean Duration:  {mean_valid_duration:.3f}s\n"
        f"    - Std Dev:        {std_valid_duration:.3f}s\n"
        f"  Invalid Intervals ({num_invalid_intervals}):\n"
        f"    - Total Duration: {total_invalid_duration:.3f}s ({invalid_percentage:.2f}%)\n"
        f"    - Mean Duration:  {mean_invalid_duration:.3f}s\n"
        f"    - Std Dev:        {std_invalid_duration:.3f}s\n"
    )

    return stats_string


# Array versions of the helpers above. An interval array is a float array of
# shape (n, 2) whose rows are half-open [start, end) intervals in seconds,
# sorted by start. Rows may touch or overlap unless a helper says otherwise.


class MissingIntervals(KeyError):
    """Raised by :meth:`IntervalSource.intervals` when the requested intervals
    do not exist in this session, for example an unknown label.

    Filters with ``missing="empty"`` treat this as no intervals.
    """


class IntervalSource(ABC):
    """Base class for interpolators that can describe parts of a session as intervals.

    An interpolator that inherits from this class can serve as a filter through
    :class:`experanto.sampling.Interval`. Subclasses implement
    :meth:`intervals`, whose arguments depend on the modality.
    """

    @abstractmethod
    def intervals(self, *args, **kwargs) -> np.ndarray:
        """Return a sorted float array of shape ``(n, 2)`` of half-open
        ``[start, end)`` intervals in seconds.

        Raises
        ------
        MissingIntervals
            If the requested intervals do not exist in this session.
        """


def merge_fields(fields: Mapping | None, kwargs: Mapping) -> dict:
    """Merge fields given as a mapping with fields given as keywords.

    Interpolators that select rows by field values take both forms: keywords
    for the usual case, and a mapping for field names that are not valid
    keywords or that clash with an argument, such as ``"missing"``.

    Parameters
    ----------
    fields : Mapping or None
        Field names and values, for example a dict or an OmegaConf
        ``DictConfig``.
    kwargs : Mapping
        Field names and values given as keywords.

    Returns
    -------
    dict
        All fields.

    Raises
    ------
    TypeError
        If ``fields`` is neither None nor a mapping.
    ValueError
        If a field is given both in ``fields`` and as a keyword.
    """
    if fields is None:
        fields = {}
    elif not isinstance(fields, Mapping):
        raise TypeError(
            "Fields must be a mapping of field names to values, got "
            f"{type(fields).__name__}."
        )
    both = set(fields) & set(kwargs)
    if both:
        raise ValueError(
            f"Fields {sorted(both)} are given both in the dict and as keywords."
        )
    return {**fields, **kwargs}


def as_interval_array(intervals) -> np.ndarray:
    """Convert intervals to a float array of shape ``(n, 2)`` sorted by start.

    Parameters
    ----------
    intervals : array-like or list of TimeInterval
        Rows of ``(start, end)``.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape ``(n, 2)``, sorted by start (stable).

    Raises
    ------
    ValueError
        If the input does not have two columns, holds non-finite values or a
        row ends before it starts.
    """
    array = np.asarray(
        [tuple(i) for i in intervals] if isinstance(intervals, list) else intervals,
        dtype=np.float64,
    )
    if array.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"Intervals must have shape (n, 2), got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError("Intervals must be finite.")
    if np.any(array[:, 1] < array[:, 0]):
        raise ValueError("Every interval must end at or after its start.")
    order = np.argsort(array[:, 0], kind="stable")
    return array[order]


def merge_intervals(intervals) -> np.ndarray:
    """Merge touching and overlapping rows.

    Parameters
    ----------
    intervals : array-like of shape (n, 2)
        Half-open intervals, in any order.

    Returns
    -------
    numpy.ndarray
        The same set of times as rows that neither touch nor overlap, sorted
        by start. Rows of zero length are dropped, since they contain no time.

    Examples
    --------
    >>> merge_intervals([[12.0, 12.5], [12.5, 13.0]])
    array([[12., 13.]])
    """
    array = as_interval_array(intervals)
    array = array[array[:, 1] > array[:, 0]]
    if len(array) == 0:
        return array
    ends_so_far = np.maximum.accumulate(array[:, 1])
    # A row starts a new block when it starts after every earlier row has ended.
    new_block = np.ones(len(array), dtype=bool)
    new_block[1:] = array[1:, 0] > ends_so_far[:-1]
    block_starts = np.flatnonzero(new_block)
    block_ends = np.append(block_starts[1:], len(array)) - 1
    return np.column_stack([array[block_starts, 0], ends_so_far[block_ends]])


def intersect_intervals(a, b) -> np.ndarray:
    """Intersect every row of ``a`` with every row of ``b``.

    Rows are not merged: the result has one row for each pair of rows that
    overlap in a non-empty interval, so the row boundaries of both inputs are
    kept.

    Parameters
    ----------
    a, b : array-like of shape (n, 2) and (m, 2)
        Half-open intervals.

    Returns
    -------
    numpy.ndarray
        The non-empty pairwise intersections, sorted by start.
    """
    a = as_interval_array(a)
    b = as_interval_array(b)
    if len(a) == 0 or len(b) == 0:
        return np.empty((0, 2), dtype=np.float64)
    b_ends_so_far = np.maximum.accumulate(b[:, 1])
    # Rows of b before `first` end before a's row starts; rows from `stop` on
    # start after it ends. Rows in between may overlap it.
    first = np.searchsorted(b_ends_so_far, a[:, 0], side="right")
    stop = np.searchsorted(b[:, 0], a[:, 1], side="left")
    counts = np.maximum(stop - first, 0)
    a_index = np.repeat(np.arange(len(a)), counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    b_index = np.repeat(first, counts) + offsets
    starts = np.maximum(a[a_index, 0], b[b_index, 0])
    ends = np.minimum(a[a_index, 1], b[b_index, 1])
    keep = ends > starts
    return as_interval_array(np.column_stack([starts[keep], ends[keep]]))


def complement_intervals(intervals, start: float, end: float) -> np.ndarray:
    """Return the gaps of the merged intervals within ``[start, end)``.

    Parameters
    ----------
    intervals : array-like of shape (n, 2)
        Half-open intervals.
    start, end : float
        The range to take the complement in.

    Returns
    -------
    numpy.ndarray
        One row per gap, sorted by start.
    """
    merged = merge_intervals(intervals)
    merged = merged[(merged[:, 1] > start) & (merged[:, 0] < end)]
    bounds = np.concatenate([[start], np.clip(merged.ravel(), start, end), [end]])
    gaps = bounds.reshape(-1, 2)
    return gaps[gaps[:, 1] > gaps[:, 0]]


def overlapping_rows(a, b) -> np.ndarray:
    """Return the rows of ``a`` that overlap at least one row of ``b``.

    Each selected row of ``a`` is kept whole. A row of ``b`` with zero length
    (a single time point) counts when it lies inside a row of ``a``.

    Parameters
    ----------
    a, b : array-like of shape (n, 2) and (m, 2)
        Half-open intervals.

    Returns
    -------
    numpy.ndarray
        The selected rows of ``a``, sorted by start.
    """
    a = as_interval_array(a)
    b = as_interval_array(b)
    if len(a) == 0 or len(b) == 0:
        return np.empty((0, 2), dtype=np.float64)
    hit = np.zeros(len(a), dtype=bool)

    spans = b[b[:, 1] > b[:, 0]]
    if len(spans):
        # Some row of b starting before a's row ends must end after it starts.
        n_before = np.searchsorted(spans[:, 0], a[:, 1], side="left")
        ends_so_far = np.maximum.accumulate(spans[:, 1])
        has = n_before > 0
        hit[has] = ends_so_far[n_before[has] - 1] > a[has, 0]

    points = b[b[:, 1] == b[:, 0], 0]
    if len(points):
        lo = np.searchsorted(points, a[:, 0], side="left")
        hi = np.searchsorted(points, a[:, 1], side="left")
        hit |= hi > lo

    return a[hit]


def times_in_intervals(
    times: np.ndarray,
    intervals,
    window: tuple[float, float] | None = None,
    merge: bool = True,
) -> np.ndarray:
    """Return a boolean mask of the times that fall into the intervals.

    Parameters
    ----------
    times : numpy.ndarray
        1-D array of times in seconds.
    intervals : array-like of shape (n, 2)
        Half-open intervals.
    window : tuple of float, optional
        ``(before, after)``. If given, a time ``t`` is kept only when the whole
        window ``[t + before, t + after)`` lies in the intervals. Without it,
        ``t`` itself must lie in an interval.
    merge : bool, default=True
        With a window, whether the rows are merged first, so that a window
        may span touching or overlapping rows. With ``merge=False``, the
        window must lie inside a single row.

    Returns
    -------
    numpy.ndarray
        Boolean array of the same length as ``times``.
    """
    times = np.asarray(times, dtype=np.float64)
    rows = as_interval_array(intervals)
    if window is None:
        rows = merge_intervals(rows)
        lo, hi = times, times
    else:
        before, after = window
        if after < before:
            raise ValueError(f"window must satisfy before <= after, got {window}.")
        if merge:
            rows = merge_intervals(rows)
        lo, hi = times + before, times + after
    if len(rows) == 0:
        return np.zeros(len(times), dtype=bool)

    # Rows that start at or before lo; the one ending last decides.
    n_started = np.searchsorted(rows[:, 0], lo, side="right")
    ends_so_far = np.maximum.accumulate(rows[:, 1])
    has = n_started > 0
    latest_end = np.full(len(times), -np.inf)
    latest_end[has] = ends_so_far[n_started[has] - 1]
    if window is None:
        return latest_end > hi
    return latest_end >= hi
