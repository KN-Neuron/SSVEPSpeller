"""Tests for ssvep.acquisition."""

import json
import time
import uuid

import numpy as np
import pylsl
import pytest

from scipy.stats import linregress

from ssvep.acquisition import (
    CLOCK_MIN_SPAN,
    CLOCK_OUTLIER,
    CLOCK_REFIT,
    CLOCK_WINDOW,
    ClockFit,
    Recorder,
    RingBuffer,
    channel_labels,
    find_stream,
    fit_clock,
    open_marker_inlet,
    restamp,
)


def unique_name():
    """A stream name no real device uses, so tests never pick up the cap or the GUI."""
    return f"pytest-{uuid.uuid4().hex[:8]}"


def labelled_info(name, labels):
    info = pylsl.StreamInfo(name, "EEG", len(labels), 250, pylsl.cf_float32, name)
    channels = info.desc().append_child("channels")
    for label in labels:
        channels.append_child("channel").append_child_value("label", label)
    return info


def chunk(start, n, n_channels=2, fs=250.0):
    """n samples whose value encodes (sample index, channel): 10 * index + channel."""
    index = np.arange(start, start + n)
    samples = 10.0 * index[:, None] + np.arange(n_channels)[None, :]
    return samples, index / fs


# --- find_stream / channel_labels / inlets --------------------------------------


def test_find_stream_times_out_with_timeout_error():
    """No stream of that type -> TimeoutError after about ``timeout`` seconds."""
    t0 = time.perf_counter()
    with pytest.raises(TimeoutError):
        find_stream("NoSuchType", name=unique_name(), timeout=0.3)
    assert time.perf_counter() - t0 < 3.0


def test_find_stream_finds_a_stream_by_type_and_name():
    """A stream published in this test is found by its type and name, and the result
    can open an inlet that connects."""
    name = unique_name()
    outlet = pylsl.StreamOutlet(labelled_info(name, ["O1", "Oz"]))
    info = find_stream("EEG", name=name, timeout=5.0)
    assert info.name() == name
    assert info.channel_count() == 2
    pylsl.StreamInlet(info).open_stream(timeout=5.0)  # TimeoutError if it can't
    del outlet


def test_channel_labels_reads_the_description():
    """Labels in the order of the stream description."""
    info = labelled_info(unique_name(), ["O1", "Oz", "O2"])
    assert channel_labels(info) == ["O1", "Oz", "O2"]


def test_channel_labels_without_description_is_empty():
    info = pylsl.StreamInfo(unique_name(), "EEG", 3, 250, pylsl.cf_float32, "x")
    assert channel_labels(info) == []


def test_marker_inlet_receives_markers_with_their_timestamps():
    """A marker pushed with an explicit LSL time arrives unchanged, with that time
    (same machine, clock-synced: within 10 ms)."""
    name = unique_name()
    info = pylsl.StreamInfo(
        name, "Markers", 1, pylsl.IRREGULAR_RATE, pylsl.cf_string, name
    )
    outlet = pylsl.StreamOutlet(info)
    inlet = open_marker_inlet(find_stream("Markers", name=name, timeout=5.0))
    assert isinstance(inlet, pylsl.StreamInlet)
    inlet.open_stream(timeout=5.0)
    time.sleep(0.2)
    marker = json.dumps({"event": "stim_on", "target": 2, "freq": 12.0})
    t_flip = pylsl.local_clock() - 0.05
    outlet.push_sample([marker], t_flip)
    sample, timestamp = inlet.pull_sample(timeout=5.0)
    assert sample == [marker]
    assert timestamp == pytest.approx(t_flip, abs=0.01)


# --- RingBuffer ----------------------------------------------------------------


def test_ring_buffer_starts_empty():
    buffer = RingBuffer(n_channels=2, capacity=5)
    data, times = buffer.get()
    assert len(buffer) == 0
    assert data.shape == (2, 0) and times.shape == (0,)


def test_ring_buffer_returns_channels_by_samples_in_time_order():
    """Input is (n, n_channels) like LSL; get() gives (n_channels, n), oldest first."""
    buffer = RingBuffer(n_channels=2, capacity=10)
    samples, times = chunk(0, 4)
    buffer.append(samples, times)
    data, got_times = buffer.get()
    assert len(buffer) == 4
    assert np.array_equal(data, samples.T)
    assert np.array_equal(got_times, times)


def test_ring_buffer_accepts_lists_like_pylsl():
    buffer = RingBuffer(n_channels=2, capacity=10)
    samples, times = chunk(0, 3)
    buffer.append(samples.tolist(), times.tolist())
    assert np.array_equal(buffer.get()[0], samples.T)


def test_ring_buffer_overwrites_the_oldest_samples():
    """Capacity 5, chunks of 3 and 4 samples: the last 5 samples remain, in order."""
    buffer = RingBuffer(n_channels=2, capacity=5)
    buffer.append(*chunk(0, 3))
    buffer.append(*chunk(3, 4))
    expected, expected_times = chunk(2, 5)
    data, times = buffer.get()
    assert len(buffer) == 5
    assert np.array_equal(data, expected.T)
    assert np.array_equal(times, expected_times)


def test_ring_buffer_many_small_chunks_wrap_around_correctly():
    buffer = RingBuffer(n_channels=2, capacity=7)
    for start in range(0, 40, 3):
        buffer.append(*chunk(start, 3))
    expected, expected_times = chunk(35, 7)
    data, times = buffer.get()
    assert np.array_equal(data, expected.T)
    assert np.array_equal(times, expected_times)


def test_ring_buffer_chunk_longer_than_capacity_keeps_its_end():
    buffer = RingBuffer(n_channels=2, capacity=5)
    buffer.append(*chunk(0, 12))
    expected, _ = chunk(7, 5)
    assert np.array_equal(buffer.get()[0], expected.T)


def test_ring_buffer_window_starts_at_first_sample_not_before_t_start():
    """t_start between samples -> starts at the next one; exactly on a sample -> that one."""
    buffer = RingBuffer(n_channels=2, capacity=50)
    samples, times = chunk(0, 30)
    buffer.append(samples, times)
    between = buffer.window(t_start=times[10] - 0.001, n_samples=5)
    exact = buffer.window(t_start=times[10], n_samples=5)
    assert between.shape == (2, 5)
    assert np.array_equal(between, samples[10:15].T)
    assert np.array_equal(exact, samples[10:15].T)


def test_ring_buffer_window_after_wraparound():
    buffer = RingBuffer(n_channels=2, capacity=8)
    for start in range(0, 30, 4):
        buffer.append(*chunk(start, 4))
    samples, times = chunk(0, 32)
    assert np.array_equal(buffer.window(times[26], 4), samples[26:30].T)


def test_ring_buffer_window_at_every_position_after_wraparound():
    """After wrapping, every window inside the stored range comes back whole and in
    order, including the windows that span the place where writing wrapped around."""
    buffer = RingBuffer(n_channels=2, capacity=8)
    for start in range(0, 30, 3):
        buffer.append(*chunk(start, 3))
    samples, times = chunk(0, 30)  # the buffer now holds samples 22..29
    for first in range(22, 27):
        window = buffer.window(times[first], 4)
        assert np.array_equal(window, samples[first : first + 4].T)


def test_ring_buffer_window_is_none_until_all_samples_arrived():
    buffer = RingBuffer(n_channels=2, capacity=50)
    samples, times = chunk(0, 12)
    buffer.append(samples, times)
    assert buffer.window(times[8], n_samples=5) is None
    assert buffer.window(times[8], n_samples=4) is not None
    buffer.append(*chunk(12, 1))
    assert np.array_equal(buffer.window(times[8], n_samples=5), chunk(8, 5)[0].T)


def test_ring_buffer_window_raises_when_the_start_was_overwritten():
    buffer = RingBuffer(n_channels=2, capacity=5)
    samples, times = chunk(0, 20)
    buffer.append(samples, times)
    with pytest.raises(ValueError):
        buffer.window(times[3], n_samples=2)


def test_ring_buffer_window_raises_before_the_first_sample_when_not_full():
    """A t_start earlier than the oldest stored sample also raises before the buffer
    is full, instead of silently starting the window later than asked."""
    buffer = RingBuffer(n_channels=2, capacity=50)
    samples, times = chunk(100, 20)
    buffer.append(samples, times)
    with pytest.raises(ValueError):
        buffer.window(times[0] - 0.1, n_samples=2)


def test_ring_buffer_returns_copies():
    """Changing what get() or window() returned does not change the buffer."""
    buffer = RingBuffer(n_channels=2, capacity=10)
    samples, times = chunk(0, 6)
    buffer.append(samples, times)
    buffer.get()[0][:] = -1
    buffer.window(times[0], 3)[:] = -1
    assert np.array_equal(buffer.get()[0], samples.T)


# --- Recorder ------------------------------------------------------------------


class FakeInlet:
    """Stands in for pylsl.StreamInlet: hands out prepared chunks, then empty ones."""

    def __init__(self, chunks):
        self.chunks = list(chunks)

    def pull_chunk(self, timeout=0.0, max_samples=1024):
        return self.chunks.pop(0) if self.chunks else ([], [])


def eeg_chunk(start, n, n_channels=3):
    samples, times = chunk(start, n, n_channels)
    return samples.tolist(), (100.0 + times).tolist()


MARKERS = [
    json.dumps({"event": "stim_on", "target": 1}),
    json.dumps({"event": "stim_off"}),
]


def make_recorder():
    eeg = FakeInlet([eeg_chunk(0, 4), ([], []), eeg_chunk(4, 6)])
    markers = FakeInlet(
        [([], []), ([[MARKERS[0]]], [100.01]), ([[MARKERS[1]]], [100.03])]
    )
    return Recorder(eeg, markers, channels=["O1", "Oz", "O2"], fs=250.0)


def test_recorder_pull_returns_the_new_markers_and_counts_samples():
    recorder = make_recorder()
    assert recorder.pull() == [] and recorder.n_samples == 4
    assert recorder.pull() == [(MARKERS[0], 100.01)] and recorder.n_samples == 4
    assert recorder.pull() == [(MARKERS[1], 100.03)] and recorder.n_samples == 10
    assert recorder.pull() == [] and recorder.n_samples == 10


def test_recorder_save_writes_the_documented_file(tmp_path):
    """Keys, shapes and dtypes as in the module docstring; loads without allow_pickle."""
    recorder = make_recorder()
    for _ in range(4):
        recorder.pull()
    recorder.save(tmp_path / "rec.npz")
    with np.load(tmp_path / "rec.npz") as f:
        assert set(f.files) == {
            "eeg",
            "eeg_times",
            "markers",
            "marker_times",
            "channels",
            "fs",
            "pull_counts",
            "pull_times",
        }
        samples, times = chunk(0, 10, n_channels=3)
        assert f["eeg"].dtype == np.float32 and f["eeg"].shape == (3, 10)
        assert np.array_equal(f["eeg"], samples.T.astype(np.float32))
        assert f["eeg_times"].dtype == np.float64
        assert np.allclose(f["eeg_times"], 100.0 + times)
        assert f["markers"].dtype.kind == "U" and f["markers"].tolist() == MARKERS
        assert f["marker_times"].dtype == np.float64
        assert np.allclose(f["marker_times"], [100.01, 100.03])
        assert f["channels"].tolist() == ["O1", "Oz", "O2"]
        assert float(f["fs"]) == 250.0


def test_recorder_without_markers_saves_an_empty_marker_list(tmp_path):
    recorder = Recorder(
        FakeInlet([eeg_chunk(0, 5)]), FakeInlet([]), ["O1", "Oz", "O2"], 250.0
    )
    recorder.pull()
    recorder.save(tmp_path / "rec.npz")
    with np.load(tmp_path / "rec.npz") as f:
        assert f["markers"].shape == (0,) and f["marker_times"].shape == (0,)
        assert f["eeg"].shape == (3, 5)


class TimedInlet(FakeInlet):
    """A FakeInlet that moves a stand-in clock to 200.0 + pull number when it is
    pulled, so the clock tells which pull a time was read after."""

    def __init__(self, chunks, clock):
        super().__init__(chunks)
        self.clock = clock
        self.n_pulls = 0

    def pull_chunk(self, timeout=0.0, max_samples=1024):
        self.n_pulls += 1
        self.clock.now = 200.0 + self.n_pulls
        return super().pull_chunk(timeout, max_samples)


class StandInClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def timed_recorder():
    clock = StandInClock()
    eeg = TimedInlet(
        [eeg_chunk(0, 4), ([], []), eeg_chunk(4, 6), eeg_chunk(10, 3)], clock
    )
    return Recorder(eeg, FakeInlet([]), ["O1", "Oz", "O2"], 250.0, clock=clock)


def test_recorder_keeps_a_pull_point_after_every_pull_with_eeg():
    """Pulls 1, 3 and 4 return EEG (4, 6 and 3 samples), pull 2 none: three points,
    the samples received so far and the clock read after that EEG pull."""
    recorder = timed_recorder()
    for _ in range(5):  # the 5th pull returns nothing either
        recorder.pull()
    assert recorder.pull_counts == [4, 10, 13]
    assert recorder.arrival_times == [201.0, 203.0, 204.0]


def test_recorder_saves_the_pull_points(tmp_path):
    recorder = timed_recorder()
    for _ in range(4):
        recorder.pull()
    recorder.save(tmp_path / "rec.npz")
    with np.load(tmp_path / "rec.npz") as f:
        assert f["pull_counts"].dtype == np.int64
        assert f["pull_counts"].tolist() == [4, 10, 13]
        assert f["pull_times"].dtype == np.float64
        assert f["pull_times"].tolist() == [201.0, 203.0, 204.0]
        assert f["pull_counts"][-1] == f["eeg"].shape[1]


def test_recorder_without_eeg_saves_empty_pull_points(tmp_path):
    recorder = Recorder(FakeInlet([]), FakeInlet([]), ["O1"], 250.0)
    recorder.pull()
    recorder.save(tmp_path / "rec.npz")
    with np.load(tmp_path / "rec.npz") as f:
        assert f["pull_counts"].shape == (0,) and f["pull_times"].shape == (0,)


def test_recorder_uses_the_lsl_clock_by_default():
    recorder = Recorder(
        FakeInlet([eeg_chunk(0, 4)]), FakeInlet([]), ["O1", "Oz", "O2"], 250.0
    )
    before = pylsl.local_clock()
    recorder.pull()
    after = pylsl.local_clock()
    assert before <= recorder.arrival_times[0] <= after


# --- fit_clock / ClockFit --------------------------------------------------------

FS = 250.0
SLOW = FS * (1 - 11e-6)  # the cap's real rate on the laptop clock, ~11 ppm slow
PACKET = 10  # samples per chunk in these tests


def packets(n_packets, rate=SLOW, t0=1000.0, delay=0.030):
    """Index of the last sample of each chunk of PACKET samples, and its arrival time
    without noise: when it was measured (t0 + index / rate) plus a fixed delay."""
    last = np.arange(n_packets) * PACKET + PACKET - 1
    return last, t0 + last / rate + delay


def line_at(slope, intercept, index):
    return intercept + slope * np.asarray(index, dtype=float)


def test_fit_clock_recovers_an_exact_line():
    """Noise-free pulls 2 min long: the slope is 1 / the real rate and the line goes
    through the points."""
    index, arrival = packets(3000)
    slope, intercept = fit_clock(index, arrival, FS)
    assert slope == pytest.approx(1 / SLOW, rel=1e-9)
    assert np.allclose(line_at(slope, intercept, index), arrival, rtol=0, atol=1e-7)


def test_fit_clock_returns_plain_floats():
    index, arrival = packets(3000)
    slope, intercept = fit_clock(index, arrival, FS)
    assert isinstance(slope, float) and isinstance(intercept, float)


def test_fit_clock_is_least_squares_when_no_pull_is_late():
    """Small, even noise (±5 ms) leaves no pull far above the line, so the result is
    the ordinary least-squares line."""
    rng = np.random.default_rng(0)
    index, arrival = packets(3000)
    arrival = arrival + rng.uniform(-0.005, 0.005, len(arrival))
    slope, intercept = fit_clock(index, arrival, FS)
    ref = linregress(index, arrival)
    assert slope == pytest.approx(ref.slope, rel=1e-9)
    for i in (index[0], index[-1]):
        assert line_at(slope, intercept, i) == pytest.approx(
            ref.intercept + ref.slope * i, abs=1e-9
        )


def test_fit_clock_leaves_out_pulls_that_arrived_late():
    """2 % of the pulls arrive 100-300 ms late (the loop was busy): the result is the
    least-squares line of the other pulls."""
    rng = np.random.default_rng(1)
    index, arrival = packets(3000)
    arrival = arrival + rng.uniform(-0.005, 0.005, len(arrival))
    late = rng.random(len(arrival)) < 0.02
    arrival[late] += rng.uniform(0.1, 0.3, late.sum())
    slope, intercept = fit_clock(index, arrival, FS)
    ref = linregress(index[~late], arrival[~late])
    assert slope == pytest.approx(ref.slope, rel=1e-9)
    for i in (index[0], index[-1]):
        assert line_at(slope, intercept, i) == pytest.approx(
            ref.intercept + ref.slope * i, abs=1e-9
        )


def test_fit_clock_keeps_pulls_that_arrived_early():
    """Points far below the line are never left out: with 1 % of them 200 ms early,
    the result is the least-squares line of all pulls."""
    rng = np.random.default_rng(2)
    index, arrival = packets(3000)
    arrival = arrival + rng.uniform(-0.005, 0.005, len(arrival))
    early = rng.random(len(arrival)) < 0.01
    arrival[early] -= 0.2
    slope, intercept = fit_clock(index, arrival, FS)
    ref = linregress(index, arrival)
    assert slope == pytest.approx(ref.slope, rel=1e-9)
    assert line_at(slope, intercept, index[-1]) == pytest.approx(
        ref.intercept + ref.slope * index[-1], abs=1e-9
    )


def test_fit_clock_outlier_sets_how_late_is_too_late():
    """With a huge ``outlier`` nothing counts as late: least squares of all pulls,
    the late ones included."""
    rng = np.random.default_rng(3)
    index, arrival = packets(3000)
    arrival = arrival + rng.uniform(-0.005, 0.005, len(arrival))
    late = rng.random(len(arrival)) < 0.02
    arrival[late] += 0.2
    slope, intercept = fit_clock(index, arrival, FS, outlier=1e6)
    ref = linregress(index, arrival)
    assert slope == pytest.approx(ref.slope, rel=1e-9)


def test_fit_clock_late_threshold_is_in_robust_sds():
    """Residuals designed so the first least-squares line is the true line: spread
    evenly over ±2 ms (MAD 1 ms, robust SD 1.48 ms), plus pairs at ±3.6 ms and ±5 ms.
    With outlier 3, the limit is 3 * 1.4826 * MAD ≈ 4.5 ms above the median: the +5 ms
    pulls are left out, the +3.6 ms pulls (above 3 MAD, but below 3 robust SDs) and
    all early ones are kept."""
    rng = np.random.default_rng(7)
    base = rng.permutation(np.linspace(-0.002, 0.002, 1001))
    pair_values = np.concatenate([base, [0.0036, -0.0036, 0.005, -0.005]])
    n_pairs = len(pair_values)
    index = np.arange(2 * n_pairs) * PACKET + PACKET - 1
    # Each value goes to a point and its mirror image, so the residuals add up to zero
    # and don't tilt the line: the least-squares line is exactly the true one
    residual = np.concatenate([pair_values, pair_values[::-1]])
    arrival = 1000.0 + index / SLOW + 0.030 + residual
    med = np.median(residual)
    mad = np.median(np.abs(residual - med))
    assert 3 * mad < 0.0036 - med < 3 * 1.4826 * mad < 0.005 - med  # the design

    slope, intercept = fit_clock(index, arrival, FS)
    keep = residual != 0.005
    ref = linregress(index[keep], arrival[keep])
    assert slope == pytest.approx(ref.slope, rel=1e-9)
    for i in (index[0], index[-1]):
        assert line_at(slope, intercept, i) == pytest.approx(
            ref.intercept + ref.slope * i, abs=1e-9
        )


def test_fit_clock_uses_the_nominal_rate_over_a_short_span():
    """Pulls spanning less than min_span s: slope exactly 1 / fs, intercept the
    median of arrival - index / fs (a late pull doesn't move it much)."""
    rng = np.random.default_rng(4)
    index, arrival = packets(100)  # 4 s of pulls
    arrival = arrival + rng.exponential(0.005, len(arrival))
    arrival[10] += 0.3
    assert arrival.max() - arrival.min() < CLOCK_MIN_SPAN
    slope, intercept = fit_clock(index, arrival, FS)
    assert slope == 1 / FS
    assert intercept == pytest.approx(np.median(arrival - index / FS), abs=1e-12)


def test_fit_clock_min_span_is_a_parameter():
    """The same 4 s of noise-free pulls with min_span 2 s are fitted: real rate."""
    index, arrival = packets(100)
    slope, _ = fit_clock(index, arrival, FS, min_span=2.0)
    assert slope == pytest.approx(1 / SLOW, rel=1e-8)
    assert slope != 1 / FS


def test_fit_clock_with_a_single_point_uses_the_nominal_rate():
    slope, intercept = fit_clock(np.array([9]), np.array([100.0]), FS)
    assert slope == 1 / FS
    assert intercept == pytest.approx(100.0 - 9 / FS, abs=1e-12)


def test_fit_clock_rejects_empty_or_mismatched_input():
    with pytest.raises(ValueError):
        fit_clock(np.array([]), np.array([]), FS)
    with pytest.raises(ValueError):
        fit_clock(np.array([9, 19, 29]), np.array([1.0, 2.0]), FS)
    with pytest.raises(ValueError):  # these shapes would broadcast without a check
        fit_clock(np.array([9]), np.array([1.0, 2.0, 3.0]), FS)


def test_fit_clock_is_precise_with_real_lsl_magnitudes():
    """After two days of uptime and streaming (LSL time ~2e5 s, index ~4e7), the line
    still predicts the newest arrival to within 1 µs."""
    index, arrival = packets(3000, t0=2e5)
    index = index + 40_000_000
    slope, intercept = fit_clock(index, arrival, FS)
    assert line_at(slope, intercept, index[-1]) == pytest.approx(arrival[-1], abs=1e-6)
    assert slope == pytest.approx(1 / SLOW, rel=1e-9)


def test_clockfit_stores_its_settings_and_starts_empty():
    fit = ClockFit(FS, window=60.0, refit=2.0, min_span=5.0, outlier=4.0)
    assert (fit.fs, fit.window, fit.refit, fit.min_span, fit.outlier) == (
        FS,
        60.0,
        2.0,
        5.0,
        4.0,
    )
    assert fit.slope_ is None and fit.intercept_ is None and fit.fitted_at_ is None


def test_clockfit_defaults():
    fit = ClockFit(FS)
    assert (fit.window, fit.refit, fit.min_span, fit.outlier) == (
        CLOCK_WINDOW,
        CLOCK_REFIT,
        CLOCK_MIN_SPAN,
        CLOCK_OUTLIER,
    )


def test_clockfit_raises_before_the_first_point():
    fit = ClockFit(FS)
    with pytest.raises(ValueError):
        fit.stamps(0, 10)
    with pytest.raises(ValueError):
        fit.rate


def test_clockfit_first_point_is_fitted_at_the_nominal_rate():
    """add(10, 100.0): the newest sample, index 9, arrived at 100.0. One point: the
    nominal rate, and sample 9 is stamped 100.0."""
    fit = ClockFit(FS)
    fit.add(10, 100.0)
    assert fit.fitted_at_ == 100.0
    assert fit.slope_ == 1 / FS
    assert fit.intercept_ == pytest.approx(100.0 - 9 / FS, abs=1e-12)
    assert fit.rate == pytest.approx(FS)
    assert np.allclose(fit.stamps(0, 10), 100.0 + (np.arange(10) - 9) / FS, atol=1e-12)


def test_clockfit_stamps_shape_and_dtype():
    fit = ClockFit(FS)
    fit.add(10, 100.0)
    for n in (0, 1, 7):
        stamps = fit.stamps(3, n)
        assert stamps.shape == (n,) and stamps.dtype == np.float64


def test_clockfit_ignores_pulls_without_new_samples():
    """A pull whose count isn't larger than the last kept one changes nothing and
    isn't used later; a count of 0 before the first point is ignored too."""
    fit = ClockFit(FS)
    fit.add(0, 99.0)
    with pytest.raises(ValueError):
        fit.stamps(0, 1)
    fit.add(10, 100.0)
    fit.add(10, 101.5)  # same count, 1.5 s later: would refit if it counted
    fit.add(5, 102.0)  # fewer samples
    assert fit.fitted_at_ == 100.0
    assert fit.intercept_ == pytest.approx(100.0 - 9 / FS, abs=1e-12)
    fit.add(11, 102.5)  # new sample: kept, and 2.5 s after the last fit -> refit
    assert fit.fitted_at_ == 102.5
    # Kept points: (9, 100.0) and (10, 102.5) only, 2.5 s < min_span -> nominal rate
    expected = np.median([100.0 - 9 / FS, 102.5 - 10 / FS])
    assert fit.slope_ == 1 / FS
    assert fit.intercept_ == pytest.approx(expected, abs=1e-12)


def test_clockfit_follows_an_exact_slow_clock():
    """3 min of noise-free chunks from a cap 11 ppm slow: the fitted rate is the real
    one and the stamps are the true sample times plus the fixed 30 ms delay."""
    fit = ClockFit(FS)
    last, arrival = packets(25 * 180)
    for i, t in zip(last, arrival):
        fit.add(int(i) + 1, float(t))
    assert fit.rate == pytest.approx(SLOW, rel=1e-8)
    first = int(last[-1]) - 749  # the newest 3 s, about one trial's epoch
    true_times = 1000.0 + np.arange(first, first + 750) / SLOW
    assert np.allclose(fit.stamps(first, 750), true_times + 0.030, rtol=0, atol=1e-6)


def test_clockfit_refits_only_every_refit_seconds():
    """Between two fits slope_, intercept_ and fitted_at_ stay exactly as they were;
    the first pull at least ``refit`` s after fitted_at_ fits again."""
    rng = np.random.default_rng(5)
    fit = ClockFit(FS, refit=1.0)
    last, arrival = packets(25 * 30)
    arrival = arrival + rng.uniform(0, 0.01, len(arrival))
    for i, t in zip(last[:500], arrival[:500]):
        fit.add(int(i) + 1, float(t))
    state = (fit.slope_, fit.intercept_, fit.fitted_at_)
    k = 500
    while arrival[k] < state[2] + 1.0:  # at most ~25 pulls, then the loop ends
        fit.add(int(last[k]) + 1, float(arrival[k]))
        assert (fit.slope_, fit.intercept_, fit.fitted_at_) == state
        k += 1
        assert k < 600
    fit.add(int(last[k]) + 1, float(arrival[k]))
    assert fit.fitted_at_ == float(arrival[k])
    assert fit.slope_ != state[0]


def test_clockfit_with_refit_zero_fits_at_every_pull():
    fit = ClockFit(FS, refit=0.0)
    last, arrival = packets(50)
    for i, t in zip(last, arrival):
        fit.add(int(i) + 1, float(t))
        assert fit.fitted_at_ == float(t)


def test_clockfit_forgets_pulls_older_than_the_window():
    """The cap's rate jumps from 200 ppm slow to 200 ppm fast. 60 s later, with a 20 s
    window, the fit only sees the new rate."""
    fit = ClockFit(FS, window=20.0)
    a = FS * (1 - 200e-6)
    b = FS * (1 + 200e-6)
    last = np.arange(25 * 120) * PACKET + PACKET - 1
    switch = last[25 * 60]
    t_switch = 1000.0 + switch / a
    arrival = np.where(last < switch, 1000.0 + last / a, t_switch + (last - switch) / b)
    for i, t in zip(last, arrival):
        fit.add(int(i) + 1, float(t))
    assert fit.rate == pytest.approx(b, rel=1e-8)
    assert fit.stamps(int(last[-1]), 1)[0] == pytest.approx(arrival[-1], abs=1e-6)


def test_clockfit_keeps_the_offset_constant_on_a_realistic_stream():
    """12 min of a cap 11 ppm slow: chunks of 10 samples, 30 ms delay plus random
    extra delay, 1 % of pulls 100-300 ms late. Each chunk is stamped right after its
    pull, as online. The counting timestamps drift by more than 4 ms between minute
    3-4 and minute 11-12; the fitted stamps' offset changes by less than 1 ms, stays
    within 2 ms after the first 2 minutes, keeps increasing, and the final rate is
    within 8 ppm of the real one."""
    rng = np.random.default_rng(6)
    n_packets = 25 * 60 * 12
    last, arrival = packets(n_packets, delay=0.0)
    arrival = arrival + 0.030 + rng.exponential(0.005, n_packets)
    busy = rng.random(n_packets) < 0.01
    arrival[busy] += rng.uniform(0.1, 0.3, busy.sum())

    fit = ClockFit(FS)
    stamps = []
    for i, t in zip(last, arrival):  # n_packets iterations
        fit.add(int(i) + 1, float(t))
        stamps.append(fit.stamps(int(i) - PACKET + 1, PACKET))
    stamps = np.concatenate(stamps)
    index = np.arange(len(stamps))
    error = stamps - (1000.0 + index / SLOW)
    counting_error = (1000.0 + index / FS) - (1000.0 + index / SLOW)
    minute = index / SLOW / 60

    def mean_between(values, start, stop):
        return values[(minute >= start) & (minute < stop)].mean()

    assert (
        abs(mean_between(counting_error, 11, 12) - mean_between(counting_error, 3, 4))
        > 0.004
    )
    assert abs(mean_between(error, 11, 12) - mean_between(error, 3, 4)) < 0.001
    settled = error[minute >= 2]
    assert settled.max() - settled.min() < 0.002
    assert np.all(np.diff(stamps) > 0)
    assert fit.rate == pytest.approx(SLOW, rel=8e-6)


# --- restamp ---------------------------------------------------------------------


def uneven_pulls(n_pulls, rate=SLOW, seed=8, jitter=True):
    """Pull points of a stream: 1-20 new samples per pull, arriving 30 ms after the
    newest one was measured (plus 0-10 ms if ``jitter``)."""
    rng = np.random.default_rng(seed)
    counts = np.cumsum(rng.integers(1, 21, n_pulls))
    times = 1000.0 + (counts - 1) / rate + 0.030
    if jitter:
        times = times + rng.uniform(0, 0.010, n_pulls)
    return counts, times


def test_restamp_gives_one_time_per_sample():
    counts, times = uneven_pulls(500)
    stamps = restamp(counts, times, FS)
    assert stamps.shape == (counts[-1],) and stamps.dtype == np.float64
    assert np.all(np.diff(stamps) > 0)


def test_restamp_follows_an_exact_slow_clock():
    """Noise-free pulls over 3 min from a cap 11 ppm slow: after the first 2 min,
    every sample's stamp is its true time plus the fixed 30 ms delay."""
    counts, times = uneven_pulls(4500, jitter=False)  # ~3.5 min at 10.5 samples/pull
    stamps = restamp(counts, times, FS)
    true_times = 1000.0 + np.arange(counts[-1]) / SLOW + 0.030
    late = np.arange(counts[-1]) / FS > 120
    assert np.allclose(stamps[late], true_times[late], rtol=0, atol=1e-6)


def test_restamp_gives_the_stamps_clockfit_gives_while_pulling():
    """The same stamps as a ClockFit fed pull by pull, each pull's new samples stamped
    right after it: what the online backend will do."""
    counts, times = uneven_pulls(3000)
    clock = ClockFit(FS)
    online = []
    first = 0
    for count, arrival in zip(counts, times):
        clock.add(int(count), float(arrival))
        online.append(clock.stamps(first, int(count) - first))
        first = int(count)
    assert np.array_equal(restamp(counts, times, FS), np.concatenate(online))


def test_restamp_passes_the_clockfit_settings_on():
    """min_span longer than the recording: the nominal rate throughout, so the samples
    of each pull are exactly 1 / fs apart (with the default min_span of 10 s, the rate
    fitted on these 20 s of pulls is not 250 Hz). Between pulls the intercept may move
    at a refit, so those steps aren't checked."""
    counts, times = uneven_pulls(500)
    within = ~np.isin(np.arange(1, counts[-1]), counts[:-1])  # step k -> k + 1
    stamps = restamp(counts, times, FS, min_span=1e6)
    assert np.allclose(np.diff(stamps)[within], 1 / FS, rtol=0, atol=1e-9)
    default = restamp(counts, times, FS)
    assert not np.allclose(np.diff(default)[within], 1 / FS, rtol=0, atol=1e-9)


def test_restamp_works_on_a_saved_recording(tmp_path):
    recorder = timed_recorder()
    for _ in range(4):
        recorder.pull()
    recorder.save(tmp_path / "rec.npz")
    with np.load(tmp_path / "rec.npz") as f:
        stamps = restamp(f["pull_counts"], f["pull_times"], float(f["fs"]))
        assert stamps.shape == (f["eeg"].shape[1],)


def test_restamp_rejects_bad_pull_points():
    with pytest.raises(ValueError):
        restamp(np.array([], dtype=int), np.array([]), FS)
    with pytest.raises(ValueError):
        restamp(np.array([4, 10]), np.array([1.0]), FS)
    with pytest.raises(ValueError):
        restamp(np.array([4, 10, 10]), np.array([1.0, 2.0, 3.0]), FS)
    with pytest.raises(ValueError):
        restamp(np.array([0, 10]), np.array([1.0, 2.0]), FS)
