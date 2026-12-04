(choosing_sample_times)=

# Choosing sample times

A dataset item reads every modality in a chunk that starts at one time point. {mod}`experanto.sampling` decides which time points a dataset uses. It splits the choice into two parts:

1. A **sample time source** proposes candidate times for a session.
2. A **filter** says which time intervals of a session are valid. Filters compose with operators, and applying a filter to a source keeps the candidates that fall into the valid intervals.

Sources and filters are descriptions, not data. Constructing one stores its arguments and reads nothing. They name devices by folder name, so a source written once works for every session of a multi-session dataset. Only calling a source on a session's {class}`~experanto.experiment.Experiment` produces times:

```python
from experanto.sampling import Events, Interval

onsets = Events("breathing_events", "first_prex")   # a SampleTimeSource, no data
engagement = Interval("trials", "engagement")       # a filter, no data

engaged_onsets = onsets.where(engagement)   # filtered source: again a SampleTimeSource, no data

for experiment in experiments:        # one Experiment per session
    times = engaged_onsets(experiment)   # np.ndarray of shape (n_samples,), seconds
```

`Interval`'s first argument is a device, named by its folder: here `trials`, a `time_interval` signal. The second argument is a query, passed to that device's `intervals(...)` method, so its meaning depends on the device's modality. A `time_interval` device takes a label (`"engagement"`), and a screen takes a dict of conditions on its trial metadata (`{"tier": "train"}`).

The same mechanics give image datasets. The source is a set of equidistant times at 30 Hz, and the filter keeps image trials of the training tier, read from the screen's trial metadata:

```python
from experanto.datasets import ChunkDataset
from experanto.sampling import Equidistant, Interval

every_frame = Equidistant(rate=30)
train_images = Interval("screen", {"modality": "image", "tier": "train"})
test_images = Interval("screen", {"modality": "image", "tier": "test"})

# the whole 500 ms chunk must lie in training image trials
train_times = every_frame.where(train_images, window=(0, 0.5))
test_times = every_frame.where(test_images, window=(0, 0.5))

train_set = ChunkDataset(root, modality_config=cfg, sample_times=train_times)
test_set = ChunkDataset(root, modality_config=cfg, sample_times=test_times)
```

Both datasets read the same session and differ only in their filter.

Three rules cover the mechanics:

- A source called on an `Experiment` returns a sorted array of times in seconds.
- `source.where(filter)` returns a new source, which evaluates nothing until it is called. A filtered source can be filtered again.
- Calling a filtered source on an `Experiment` computes the source's candidate times and the filter's intervals for that session, and keeps the candidates inside the intervals.

## Sample times in a dataset

`ChunkDataset(root, ..., sample_times=source)` calls the source on the session it loads. `sample_times` also accepts an array of times, which the dataset uses as it is, for example times computed outside experanto or saved from an earlier run. Either way, the times are final: the dataset filters nothing itself, and a session needs no `screen` folder. Setting `valid_condition`, `include_blanks` or `sample_stride` on the screen, or `filters` on any modality, together with `sample_times` raises, since they would have no effect. Without `sample_times`, the dataset takes its start times from the screen and those config keys.

The times are the start times of the dataset's items. For item `i`, each modality reads `chunk_size` samples at its own `sampling_rate`, starting at `times[i] + offset`. A modality with `chunk_size: 1` gives one value per item, for example the spike count in a 300 ms window.

```python
source = Events("breathing_events", "first_prex").where(Interval("trials", "engagement"))
dataset = ChunkDataset(root, modality_config=cfg, sample_times=source)
len(dataset)   # one item per engaged onset; dataset[i] starts from the i-th onset
```

Devices that the source reads but `modality_config` does not list, such as the `trials` folder above, are loaded for sampling only and are not part of the items.

Each modality's chunk covers `[t + offset, t + offset + chunk_size / sampling_rate)` and must lie in that device's recorded range. The dataset checks the times, whether they come from a source or an array, and raises when they are not sorted or a chunk leaves the recording. Event devices count events in their `interpolation_window` around each sample time. Where that window reaches past the recording, the count includes only the recorded part, and the dataset warns. See {class}`~experanto.sampling.RecordingTime` below for keeping chunks inside the recording.

## Interpolators provide intervals

Interpolators that can describe parts of a session as intervals inherit from {class}`~experanto.intervals.IntervalSource`, which declares one method, `intervals(query=None)`. It returns a sorted array of shape `(n, 2)` of half-open `[start, end)` intervals in seconds. These interpolators implement it:

| Interpolator | Query and what `intervals(query)` returns |
|---|---|
| {class}`~experanto.interpolators.TimeIntervalInterpolator` | a label (str): the intervals of that label |
| {class}`~experanto.interpolators.ScreenInterpolator` | a dict of metadata fields: the trials whose fields all equal the given values, where a trial without the field does not match; a callable: the trials whose metadata dict it returns True for; nothing: every trial |

A query of a type the device does not accept raises `TypeError`. `Interval` on any other device raises (`'responses' (SpikeInterpolator) provides no intervals`). A new modality becomes usable as a filter by inheriting from `IntervalSource` and implementing `intervals`.

To inspect one session's intervals directly, call the interpolator's method: `experiment.devices["trials"].intervals("engagement")`.

## Filters

A filter is used in two steps. `source.where(f)` returns a filtered source and evaluates nothing. When that source is called on a session, it evaluates the filter on the session's `Experiment`, `f.intervals(experiment)`, and keeps the candidate times that fall into the returned intervals. The intervals do not depend on the source, so `&`, `|` and `~` combine filters before any candidate times exist.

`f.intervals(experiment)` returns a float array of shape `(n, 2)` of half-open `[start, end)` intervals in seconds, with rows sorted by start. Filters never merge rows. Each row keeps the meaning it had in the input:

- `Interval` returns the device's intervals as they are, one row per trial or label interval. Adjacent trials stay separate rows, so `[[12.0, 12.5], [12.5, 13.0]]` stays two rows. `overlapping` relies on this to keep whole trials.
- `NanFree`, `Custom` and `RecordingTime` return the stretches they find, one row each.
- The operators keep row boundaries, as described below.

Merging happens in one place: in `where`, when `merge=True` (the default), or on request with {func}`~experanto.intervals.merge_intervals`, which returns the time set with no touching or overlapping rows. The two rows above then become `[[12.0, 13.0]]`.

| Filter | Valid where |
|---|---|
| `Interval(device, query=None)` | `experiment.devices[device].intervals(query)` |
| `NanFree(device, vicinity)` | the stretches of a sequence device without NaN, as `nan_filter` |
| `Custom(fn, device=None)` | any function that returns intervals, called with the experiment, or with `device_=` the named device as the `filters` entries of a modality config are |
| `RecordingTime(devices=None, mode="intersection")` | the range in which the devices recorded, one row: from the latest start to the earliest end, or with `mode="union"` from the earliest start to the latest end; `devices` lists folder names, default every loaded device |

```python
Interval("trials", "engagement")                       # a time_interval label
Interval("screen", {"tier": "train"})                  # screen trials
Interval("screen", lambda m: m.get("contrast", 0) > 0.5)  # screen trials, any rule
```

`Interval` takes only device names, so it reads the intervals of whichever experiment it is evaluated on. All fields of a dict must match, so a dict is an AND over fields; combining several `Interval`s takes `&` and `|`. Field names are plain dict keys, so any name works, including ones that are not Python identifiers or that equal `Interval`'s own arguments: `Interval("screen", {"stim-type": "natural", "missing": False}, missing="empty")`.

Filters compose with Python's operators for sets and boolean masks:

| Operator | Meaning | Implemented with |
|---|---|---|
| `f & g` | both | the non-empty intersections of each row of `f` with each row of `g`, one row each |
| `f \| g` | either | all rows of `f` and `g`, sorted by start, possibly overlapping |
| `~f` | not, within the experiment's time range | the gaps of `f`'s merged time set, one row each |
| `f.overlapping(g)` | the rows of `f` that overlap at least one row of `g`, each kept whole | |
| `f.extend(before, after)` | every row of `f`, `before` seconds earlier and `after` seconds later | each row `[s, e)` becomes `[s - before, e + after)`, not merged or clipped |

`Interval("screen", {"modality": "image"}) & NanFree("responses")` thus gives one row per image trial, cut where a NaN gap falls, and adjacent trials stay separate rows. Python's precedence (`~` before `&` before `|`) matches the usual precedence of not, and, or.

`overlapping` selects whole intervals instead of combining time sets. It answers questions like "which trials had optogenetic stimulation", where the stimulation covers only part of a trial or is a single pulse. An interval of `g` with zero length counts when it lies inside an interval of `f`, since some sessions store opto pulses as one sample.

`extend` adds a margin around every row. To keep training chunks 2 s away from every test trial, extend the test trials and exclude them:

```python
test = Interval("screen", {"tier": "test"})
train_times = Equidistant(rate=30).where(
    ~test.extend(2.0, 2.0) & RecordingTime(), window=(0, 0.5)
)
```

Python reads `~test.extend(2.0, 2.0)` as `~(test.extend(2.0, 2.0))`. `(~test).extend(2.0, 2.0)` extends the gaps between test trials instead, so it reaches 2 s into every test trial. Extended rows can overlap, and `merge=False` in `where` still requires a chunk to lie inside a single row. In a config, the `where` expression accepts `extend` with two numbers: `"~test.extend(2.0, 2.0) & recorded"`.

{func}`~experanto.sampling.check_disjoint` checks on a session that the conditions share no time. It raises and names each overlapping pair with its first shared interval. Rows that only touch do not overlap:

```python
check_disjoint(experiment, train=~test.extend(2.0, 2.0) & RecordingTime(), test=test.extend(2.0, 2.0))
```

Checking the filters is enough when every `where` uses a window that covers the chunk and its context: then each chunk lies inside its filter.

Whether validation and test chunks also need a gap between them is up to the user. Two rows extended by `m` on each side overlap exactly when they are less than `2 * m` apart, so extending both by half the gap checks it. For a 2 s gap:

```python
val = Interval("screen", {"tier": "validation"})
check_disjoint(experiment, val=val.extend(1.0, 1.0), test=test.extend(1.0, 1.0))
```

## Missing devices and labels

Sessions differ in what they record. A session without optogenetic stimulation has no `opto` folder, or an `opto` folder without the label asked for. `Interval`, `NanFree`, `Custom` with a device, and `Events` take `missing`:

- `missing="error"` (the default) raises, naming the session and the device or label. A typo in a device name should not silently select everything.
- `missing="empty"` treats the device or label as having no intervals (or `Events` as having no events). `Interval("opto", "pulse", missing="empty")` is then empty in sessions without opto, so `~Interval(...)` is the whole session and no trial counts as stimulated.

A missing device passes silently with `missing="empty"`. A device that exists but lacks the label or channel, or a screen on which no trial has the field, gives a warning, because a misspelled name looks the same: `Interval("opto", "plse", missing="empty")` selects nothing in every session, and the warning is the only sign of the typo.

## Sample time sources

A source is an instance of a subclass of {class}`~experanto.sampling.SampleTimeSource`. Calling it on a session returns a sorted 1-D array of candidate times in seconds: `source(experiment)`.

| Source | Candidate times |
|---|---|
| `Equidistant(rate, stride=1)` | times spaced `1 / rate` apart over the whole session, from the earliest start to the latest end over all loaded devices, keeping every `stride`-th |
| `Events(device, channel)` | the event times of one channel of an `events` (or `spikes`) device |

`Equidistant` covers the whole session, so near its ends some devices may have no data. The rate is not taken from any device; it is a choice about the dataset. A filter selects the range, since a filter can only remove times and the whole session contains every range a filter can select.

A source does not know how long the dataset's chunks are, so it can also propose a start time whose chunk runs past the end of the recording, for example the last `Equidistant` times with a 2 s chunk, or an event onset near the end of the session. The dataset raises on such times rather than dropping them. `RecordingTime()` with a window keeps only start times whose whole chunk lies in the time every loaded device recorded, for any source:

```python
Equidistant(rate=30).where(RecordingTime(), window=(0, 2.0))
```

The window must cover every modality's chunk, including its offset. The error message names the window each device needs. To keep the count windows of event devices inside the recording too, widen the window by them: a centered 0.3 s count window needs `window=(-0.15, 2.15)` for a 2 s chunk.

`RecordingTime` can also combine the ranges of fewer devices. A camera that starts a minute late shortens the time every device recorded by a minute. If the model does not use the camera, keep only the times in which the responses and the screen recorded:

```python
Equidistant(rate=30).where(RecordingTime(devices=["responses", "screen"]), window=(0, 2.0))
```

With `mode="union"`, the range runs from the earliest start to the latest end of the listed devices. `ChunkDataset` still requires each chunk to lie in the range of every device it loads.

## Applying a filter to a source

Every `SampleTimeSource` has one method for filtering:

```python
def where(
    self,
    filter: Filter,
    window: tuple[float, float] | None = None,
    merge: bool = True,
) -> SampleTimeSource: ...
```

It returns a filtered source, which is again a `SampleTimeSource`, so calls chain: `source.where(f).where(g)` keeps the same times as `source.where(f & g)`.

By default `where` keeps a candidate time when the time itself lies in the valid intervals. With `window=(before, after)` it keeps a candidate only when the whole window `[t + before, t + after)` lies in the valid intervals. Use the window form for NaN checks and for keeping training samples away from test trials, since there the whole sample must be clean.

`merge` decides whether a window may cross from one row of the filter into the next. Take two consecutive training trials, `[10.0, 10.6)` and `[10.6, 11.2)`, which `train_images` returns as two rows, and a window of `(0, 0.5)`:

| Candidate | Window | `merge=True` | `merge=False` |
|---|---|---|---|
| 10.0 | `[10.0, 10.5)` | kept | kept, inside the first trial |
| 10.3 | `[10.3, 10.8)` | kept, the merged row `[10.0, 11.2)` covers it | dropped, it spans both trials |
| 10.9 | `[10.9, 11.4)` | dropped, it runs past the last trial | dropped |

With `merge=True`, the default, `where` merges the rows first, so a chunk may span consecutive training trials. With `merge=False`, each chunk stays within one trial, for a model that needs the stimulus to stay the same within a sample. Either way, a chunk never reaches into a trial the filter excludes, such as a test trial. Without a window, only the candidate time itself is tested, and `merge` makes no difference.

Two models on the same recording, in which images are flashed back to back, each shown for 0.6 s, need the two settings:

```python
# A static model predicts the response to one image. Every chunk must show a single
# image, so no chunk may cross an image flip.
static = every_frame.where(train_images, window=(0, 0.5), merge=False)

# A dynamic model learns how responses change over time, including the transient
# after each flip. Chunks run across flips between consecutive training images.
dynamic = every_frame.where(train_images, window=(0, 0.5))
```

In both, a chunk ends where the training images end: at a test image, and at a blank or video trial, since `train_images` selects image trials only. A dynamic model that should also see blanks between images selects them too, `Interval("screen", {"modality": "image", "tier": "train"}) | Interval("screen", {"modality": "blank"})`.

Without a window, `where` tests only the candidate time, which is usually what event-aligned sampling needs. `Events("breathing_events", "first_prex").where(Interval("trials", "engagement"))` keeps every sniff onset that falls inside an engagement trial. The chunk read around the onset may still reach past the end of the trial, into the inter-trial interval, which is fine for a model of the response to the odor.

## Examples

The default config, written as a source. Here `cfg` is the default `modality_config` without the keys the source replaces: `valid_condition`, `include_blanks` and `sample_stride` on the screen, and `filters` on the other devices. `NanFree` replaces `nan_filter`, and the blank trials replace `include_blanks: True`. The window keeps the rule that the whole chunk must be valid:

```python
screen = Interval("screen", {"tier": "train"}) | Interval("screen", {"modality": "blank"})
valid = screen & NanFree("responses") & NanFree("eye_tracker") & NanFree("treadmill") & RecordingTime()
source = Equidistant(rate=30).where(valid, window=(0, chunk_duration))
dataset = ChunkDataset(root, modality_config=cfg, sample_times=source)
```

One sample per engagement trial at the first sniff after valve opening, skipping trials with optogenetic stimulation, in sessions with and without opto:

```python
trials = Interval("trials", "all")
stimulated = trials.overlapping(Interval("opto", "pulse", missing="empty"))
source = Events("breathing_events", "first_prex").where(
    Interval("trials", "engagement") & ~stimulated
)
# responses: chunk_size 1, interpolation_window 0.3, align left -> spike counts
```

Sniff-aligned samples during trials, from a session without a screen:

```python
source = Events("breathing_events", "inh").where(Interval("trials", "all"))
```

Spontaneous activity, at 20 Hz between trials only, with a whole 1 s window clean:

```python
source = Equidistant(rate=20).where(~Interval("trials", "all") & NanFree("breathing") & RecordingTime(), window=(0, 1.0))
```

Two kinds of screen trials:

```python
valid = Interval("screen", {"stimulus": "natural"}) | Interval("screen", {"stimulus": "gabor"})
```

## Train and test splits

A split is any filter: an `Interval` on a `time_interval` signal, on screen trials (`Interval("screen", {"tier": "test"})`), or a predicate computed per fold. The recorded fact behind a fixed split, which trials repeat the test stimuli, can also be exported once as an interval label:

```python
train = Interval("splits", "train")
test = Interval("splits", "test")
```

## Dataset configs

Sources and filters are ordinary Python objects, and everything above works without any config file. For many sessions, a dataset config can store a source and reuse it. It is kept with the training code or the project, separate from the sessions' data and metadata. Its `sample_times` entry builds the same Python objects from `_target_` entries, which experanto resolves itself, and can override settings per session:

```yaml
dataset:
  modality_config: ...
  sample_times:
    source:
      _target_: experanto.sampling.Events
      device: breathing_events
      channel: first_prex
    filters:
      engagement: {_target_: experanto.sampling.Interval, device: trials, query: engagement}
      trials: {_target_: experanto.sampling.Interval, device: trials, query: all}
      opto: {_target_: experanto.sampling.Interval, device: opto, query: pulse, missing: empty}
    where: "engagement & ~trials.overlapping(opto)"
    window: null   # or [before, after]
    merge: true
    sessions:      # optional overrides, by session folder name or data_key
      030063__24_05_16_new:
        window: [0, 0.3]
```

`ChunkDataset(root, **cfg.dataset)` accepts the `sample_times` mapping as it accepts a source, so {func}`~experanto.dataloaders.get_multisession_dataloader` passes it on unchanged. {func}`~experanto.sampling.from_config` builds the source directly. A session's entry under `sessions` replaces the keys it names, and named filters one by one.

YAML has no operators, so filters are named and combined by the `where` expression, parsed with Python's `ast` and restricted to names, `&`, `|`, `~`, `.overlapping(...)`, `.extend(before, after)` with two numbers, and parentheses. Without `where`, all filters are intersected.

```{warning}
A `_target_` entry imports and calls whatever it names, as Hydra's `instantiate` does. Load configs only from sources you trust.
```
