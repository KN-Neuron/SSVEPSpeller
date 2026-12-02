"""LSL acquisition: stream lookup, EEG and marker inlets, a ring buffer, the recorder,
and the clock fit (ClockFit, restamp) that re-stamps EEG samples from their arrival
times.

Used by scripts/record.py (calibration session -> .npz), scripts/fake_eeg_stream.py
(reads the markers) and later by the online backend (ring buffer).

Recording file (.npz), written by Recorder.save and read by datasets.load_recording:

    eeg           (n_channels, n_samples) float32, µV, continuous
    eeg_times     (n_samples,) float64, LSL time of every sample
    markers       (n_markers,) str, the JSON marker strings as received
    marker_times  (n_markers,) float64, LSL time of every marker
    channels      (n_channels,) str, channel labels
    fs            float, nominal sampling rate in Hz
    pull_counts   (n_pulls,) int64, EEG samples received so far, after every pull that
                  returned EEG
    pull_times    (n_pulls,) float64, the recorder's LSL time right after that pull

Both inlets use clock synchronisation, so eeg_times and marker_times are on the
recorder's clock and can be compared directly. eeg_times are the stream's own
timestamps; restamp(pull_counts, pull_times, fs) gives timestamps that follow the
cap's real rate (ClockFit). Recordings made before 2026-12-02 have no pull_counts or
pull_times.
"""

from pathlib import Path

import numpy as np
from pylsl import (
    StreamInfo,
    StreamInlet,
    resolve_byprop,
    proc_clocksync,
    proc_dejitter,
    local_clock,
)
from collections import deque

CLOCK_WINDOW = 120.0  # s of pulls the clock line is fitted on
CLOCK_REFIT = 1.0  # s of arrival time between two fits of the clock line
CLOCK_MIN_SPAN = 10.0  # s of pulls needed before the rate is fitted, not nominal
CLOCK_OUTLIER = 3.0  # late pulls beyond this many robust SDs are left out of the fit


def find_stream(
    stream_type: str, name: str | None = None, timeout: float = 5.0
) -> StreamInfo:
    """The first stream of type ``stream_type`` (and name ``name``, if given).

    Raises TimeoutError if no such stream appears within ``timeout`` seconds.
    """
    if name is None:
        stream = resolve_byprop("type", stream_type, timeout=timeout)
    else:
        stream = resolve_byprop("name", name, timeout=timeout)

    if not stream:
        raise TimeoutError(f"No {stream_type} stream named {name} found in {timeout}s")

    return stream[0]


def channel_labels(info: StreamInfo) -> list[str]:
    """Channel labels from the stream description; [] if it has none."""
    xml = info.as_xml()
    labels = []
    for line in xml.splitlines():
        if "<label>" in line:
            label = line.strip().removeprefix("<label>").removesuffix("</label>")
            labels.append(label)
    return labels


def open_eeg_inlet(info: StreamInfo) -> StreamInlet:
    """Inlet for a regular-rate stream: clock synchronisation and dejittering."""
    inlet = StreamInlet(
        info,
        max_buflen=3600,
        processing_flags=proc_clocksync | proc_dejitter,
        recover=True,
    )
    inlet.open_stream(timeout=5.0)
    inlet.time_correction(timeout=5.0)
    return inlet


def open_marker_inlet(info: StreamInfo) -> StreamInlet:
    """Inlet for an irregular-rate marker stream: clock synchronisation only."""
    inlet = StreamInlet(
        info, max_buflen=3600, processing_flags=proc_clocksync, recover=True
    )
    inlet.open_stream(timeout=5.0)
    inlet.time_correction(timeout=5.0)
    return inlet


class RingBuffer:
    """The most recent ``capacity`` samples of a stream, with their timestamps.

    The online backend appends every chunk it pulls and cuts trial windows by time.
    """

    def __init__(self, n_channels: int, capacity: int):
        self.n_channels = n_channels
        self.capacity = capacity
        self.data = np.zeros((capacity, n_channels), dtype=np.float32)
        self.times = np.zeros(capacity, dtype=np.float64)
        self.count = 0  # number of samples stored, at most capacity
        self.index = 0  # index of the next sample to overwrite, 0..capacity-1

    def __len__(self) -> int:
        """Number of samples stored, at most ``capacity``."""
        return self.count

    def append(self, samples, timestamps) -> None:
        """Add a chunk, oldest sample first: samples (n, n_channels), timestamps (n,).

        Accepts lists (as pylsl returns them) or arrays. When the buffer is full the
        oldest samples are overwritten; a chunk longer than ``capacity`` leaves only
        its last ``capacity`` samples.
        """
        if len(samples) == 0:
            return

        if len(samples) > self.capacity:
            samples = samples[-self.capacity :]
            timestamps = timestamps[-self.capacity :]

        end = self.index + len(samples)
        if end > self.capacity:
            # Wrap around: overwrite the oldest samples first
            n_wrap = end - self.capacity
            self.data[self.index : self.capacity, :] = samples[:-n_wrap]
            self.times[self.index : self.capacity] = timestamps[:-n_wrap]
            self.data[0:n_wrap, :] = samples[-n_wrap:]
            self.times[0:n_wrap] = timestamps[-n_wrap:]
        else:
            self.data[self.index : self.index + len(samples), :] = samples
            self.times[self.index : self.index + len(samples)] = timestamps

        self.index = (self.index + len(samples)) % self.capacity
        self.count = min(self.count + len(samples), self.capacity)

    def get(self) -> tuple[np.ndarray, np.ndarray]:
        """Copy of everything stored, oldest first: data (n_channels, n), times (n,)."""

        if self.count < self.capacity:
            data = self.data[: self.count, :].copy()
            times = self.times[: self.count].copy()
        else:
            data = np.concatenate(
                (self.data[self.index :, :], self.data[: self.index, :]), axis=0
            )
            times = np.concatenate(
                (self.times[self.index :], self.times[: self.index]), axis=0
            )

        return data.T, times

    def window(self, t_start: float, n_samples: int) -> np.ndarray | None:
        """Copy of ``n_samples`` samples from the first one with timestamp >= ``t_start``,
        as (n_channels, n_samples).

        Returns None while those samples have not all arrived. Raises ValueError if
        ``t_start`` is before the oldest stored sample (that data is gone).
        """
        if self.count == 0:
            return None

        data, times = self.get()  # oldest first, already a copy
        if t_start < times[0]:
            raise ValueError(
                f"t_start {t_start} is before the oldest sample {times[0]}"
            )

        start_index = np.searchsorted(times, t_start, side="left")
        if start_index + n_samples > len(times):
            return None
        return data[:, start_index : start_index + n_samples]


class Recorder:
    """Keeps everything an EEG inlet and a marker inlet deliver, and saves it.

    The inlets only need ``pull_chunk(timeout=...)``, so tests can pass stand-ins.
    """

    def __init__(
        self,
        eeg_inlet: StreamInlet,
        marker_inlet: StreamInlet,
        channels: list[str],
        fs: float,
        clock=local_clock,
    ):
        """``clock``: returns the LSL time now (pylsl.local_clock); tests pass a stand-in."""
        self.eeg_inlet = eeg_inlet
        self.marker_inlet = marker_inlet
        self.channels = channels
        self.fs = fs
        self.clock = clock
        self.eeg_data = []
        self.eeg_times = []
        self.markers = []
        self.marker_times = []
        self.pull_counts = []  # samples received so far, after each pull with EEG
        self.arrival_times = []  # self.clock() right after that pull

    @property
    def n_samples(self) -> int:
        """EEG samples recorded so far."""
        return len(self.eeg_data)

    def pull(self) -> list[tuple[str, float]]:
        """Fetch whatever both inlets have, without waiting.

        Returns the markers that arrived in this call as (marker, timestamp) pairs, so
        the caller can react to them (e.g. stop after ``session_end``).

        A pull that returns EEG also adds a pull point for restamp: the number of
        samples received so far and ``clock()`` read right after the EEG pull.
        """
        marker_samples, timestamp = self.marker_inlet.pull_chunk(timeout=0.0)
        # Each marker sample is a one-channel list, so take its only string
        marker = [sample[0] for sample in marker_samples]
        self.markers.extend(marker)
        self.marker_times.extend(timestamp)

        eeg, eeg_times = self.eeg_inlet.pull_chunk(timeout=0.0)
        arrival = self.clock()  # first, so nothing else delays it
        if eeg:
            self.eeg_data.extend(eeg)
            self.eeg_times.extend(eeg_times)
            self.pull_counts.append(len(self.eeg_data))
            self.arrival_times.append(arrival)

        return list(zip(marker, timestamp))

    def save(self, path: Path) -> None:
        """Write the recording file described at the top of this module."""
        eeg = np.array(self.eeg_data, dtype=np.float32).T
        eeg_times = np.array(self.eeg_times, dtype=np.float64)
        markers = np.array(self.markers, dtype=str)
        marker_times = np.array(self.marker_times, dtype=np.float64)
        np.savez_compressed(
            path,
            eeg=eeg,
            eeg_times=eeg_times,
            markers=markers,
            marker_times=marker_times,
            channels=self.channels,
            fs=self.fs,
            pull_counts=np.array(self.pull_counts, dtype=np.int64),
            pull_times=np.array(self.arrival_times, dtype=np.float64),
        )


def fit_clock(
    index: np.ndarray,
    arrival: np.ndarray,
    fs: float,
    min_span: float = CLOCK_MIN_SPAN,
    outlier: float = CLOCK_OUTLIER,
) -> tuple[float, float]:
    """The line ``arrival ≈ intercept + slope * index`` through pull points
    -> (slope, intercept): slope in s per sample, intercept the LSL time of sample 0.

    ``index`` (n,): the index of the newest sample a pull returned. ``arrival`` (n,):
    the LSL time (pylsl.local_clock()) right after that pull, so always a little after
    that sample was measured.

    - Points whose arrivals span less than ``min_span`` s (max - min): slope 1 / fs
      (the nominal rate), intercept the median of ``arrival - index / fs``.
    - Otherwise: the least-squares line. Then the points that arrived late compared
      with it are left out, and the least-squares line of the other points is returned
      (one refit, not repeated). Late: the residual ``arrival - line`` is larger than
      ``median(residuals) + outlier * 1.4826 * MAD``, where MAD is the median of
      ``|residual - median(residuals)|`` (1.4826 * MAD estimates the SD of normal
      noise). Points earlier than the line are always kept.

    Raises ValueError without points, or if ``index`` and ``arrival`` differ in length.
    """
    index = np.asarray(index, dtype=np.float64)
    arrival = np.asarray(arrival, dtype=np.float64)
    if len(index) == 0:
        raise ValueError("fit_clock needs at least one point")
    if len(index) != len(arrival):
        raise ValueError("fit_clock needs index and arrival of the same length")

    if arrival.max() - arrival.min() < min_span:
        slope = 1.0 / fs
        intercept = np.median(arrival - index / fs)
        return slope, float(intercept)

    slope, intercept = np.polyfit(index, arrival, 1)
    residuals = arrival - (intercept + slope * index)
    med = np.median(residuals)
    mad = np.median(np.abs(residuals - med))
    threshold = med + outlier * 1.4826 * mad
    keep = residuals <= threshold
    slope, intercept = np.polyfit(index[keep], arrival[keep], 1)
    return slope, intercept


class ClockFit:
    """LSL times for the samples of a regularly sampled stream, from the times its
    chunks arrive, in place of the stream's own timestamps.

    The cap's timestamps count samples at the nominal rate (exactly 1 / fs apart), but
    its clock runs about 10 ppm slow against the laptop clock the GUI stamps its
    markers with, so those timestamps fall behind by about 0.7 ms per minute. Arrival
    times are on the laptop clock but noisy. A line through the pulls of the last
    ``window`` s (fit_clock) gives the real rate, and timestamps whose remaining offset
    (the mean delivery delay) stays constant, so calibration and online epochs line up.

    Use: after every pull, ``add(samples received so far, pylsl.local_clock())``, then
    ``stamps(index of the chunk's first sample, chunk length)``.
    """

    def __init__(
        self,
        fs: float,
        window: float = CLOCK_WINDOW,
        refit: float = CLOCK_REFIT,
        min_span: float = CLOCK_MIN_SPAN,
        outlier: float = CLOCK_OUTLIER,
    ):
        """``fs``: nominal sampling rate in Hz. ``window``: s of pulls kept for the
        fit. ``refit``: s of arrival time between two fits. ``min_span``, ``outlier``:
        as in fit_clock. Stores all five under the same names. ``slope_``,
        ``intercept_`` (the last fit) and ``fitted_at_`` (the arrival time of the pull
        that triggered it) are None until the first point."""
        self.fs = fs
        self.window = window
        self.refit = refit
        self.min_span = min_span
        self.outlier = outlier
        self.slope_: float | None = None
        self.intercept_: float | None = None
        self.fitted_at_: float | None = None
        self._index: deque[int] = deque()
        self._arrival: deque[float] = deque()

    def add(self, count: int, arrival: float) -> None:
        """One pull: ``count`` samples received so far (the newest has index
        ``count - 1``), ``arrival`` the LSL time right after the pull.

        - Ignored if ``count`` isn't larger than in the last call that wasn't ignored
          (0 before the first): a pull without new samples says nothing about when a
          sample arrived.
        - Otherwise the point ``(count - 1, arrival)`` is kept, and points that arrived
          more than ``window`` s before ``arrival`` are forgotten.
        - On the first point, and whenever ``arrival`` is at least ``refit`` s after
          ``fitted_at_``, the line is fitted again: fit_clock on the kept points (with
          fs, min_span and outlier) gives ``slope_`` and ``intercept_``, and
          ``fitted_at_`` becomes ``arrival``. In between, all three stay as they are.
        """
        if count <= (self._index[-1] + 1 if self._index else 0):
            return

        self._index.append(count - 1)
        self._arrival.append(arrival)

        # Remove old points
        while self._arrival and arrival - self._arrival[0] > self.window:
            self._index.popleft()
            self._arrival.popleft()

        if self.fitted_at_ is None or arrival - self.fitted_at_ >= self.refit:
            self.slope_, self.intercept_ = fit_clock(
                np.array(self._index),
                np.array(self._arrival),
                self.fs,
                min_span=self.min_span,
                outlier=self.outlier,
            )
            self.fitted_at_ = arrival

    def stamps(self, first: int, n: int) -> np.ndarray:
        """LSL times of samples ``first`` ... ``first + n - 1`` -> (n,) float64:
        ``intercept_ + slope_ * index`` of the last fit. Raises ValueError before the
        first point."""
        if self.slope_ is None or self.intercept_ is None:
            raise ValueError("ClockFit.stamps called before the first point")
        index = np.arange(first, first + n, dtype=np.float64)
        return self.intercept_ + self.slope_ * index

    @property
    def rate(self) -> float:
        """The fitted sampling rate in Hz, ``1 / slope_``. Raises ValueError before
        the first point."""
        if self.slope_ is None:
            raise ValueError("ClockFit.rate called before the first point")
        return 1.0 / self.slope_


def restamp(
    pull_counts: np.ndarray,
    pull_times: np.ndarray,
    fs: float,
    window: float = CLOCK_WINDOW,
    refit: float = CLOCK_REFIT,
    min_span: float = CLOCK_MIN_SPAN,
    outlier: float = CLOCK_OUTLIER,
) -> np.ndarray:
    """LSL times of every sample of a recording from its pull points (Recorder's
    pull_counts and pull_times) -> (pull_counts[-1],) float64.

    The pulls go through a ClockFit (fs and the four settings) in order, and each pull's
    new samples get the stamps of the fit as it was right after that pull: the same
    stamps the online backend gets when it does the same while pulling, so calibration
    and online epochs are cut the same way.

    Raises ValueError without pulls, if the two arrays differ in length, or if the
    counts don't keep increasing.
    """
    pull_counts = np.asarray(pull_counts, dtype=np.int64)
    pull_times = np.asarray(pull_times, dtype=np.float64)
    if len(pull_counts) == 0:
        raise ValueError("restamp needs at least one pull")
    if len(pull_counts) != len(pull_times):
        raise ValueError("restamp needs pull_counts and pull_times of the same length")
    if pull_counts[0] <= 0 or np.any(np.diff(pull_counts) <= 0):
        raise ValueError("pull_counts must be positive and keep increasing")

    clock = ClockFit(fs, window=window, refit=refit, min_span=min_span, outlier=outlier)
    times = np.empty(pull_counts[-1], dtype=np.float64)
    first = 0  # index of the first sample of this pull
    for count, arrival in zip(pull_counts, pull_times):
        clock.add(int(count), float(arrival))
        times[first:count] = clock.stamps(first, count - first)
        first = count
    return times
