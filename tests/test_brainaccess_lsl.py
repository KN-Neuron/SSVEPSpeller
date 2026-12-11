import importlib.util
from pathlib import Path

import numpy as np
import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "brainaccess_lsl.py"
SPEC = importlib.util.spec_from_file_location("brainaccess_lsl", MODULE_PATH)
brainaccess_lsl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(brainaccess_lsl)

FS = 250.0
CHUNK = 25  # the SDK's default chunk size
DELAY = 0.03  # s, shortest Bluetooth delivery delay in the simulations


class FakeOutlet:
    """Keeps what push_chunk receives."""

    def __init__(self):
        self.chunks = []
        self.stamps = []

    def push_chunk(self, x, timestamp):
        self.chunks.append(np.asarray(x))
        self.stamps.extend(timestamp)


def make_chunk(numbers, eeg, received):
    """A chunk as the SDK passes it: rows SAMPLE_NUMBER, the electrodes, STREAMING."""
    return [numbers.astype(np.uint64), *eeg, received.astype(np.uint8)]


def stream(seconds, ppm=-20.0, stall=None, seed=0):
    """Runs a simulated cap through a Streamer -> (true times, stamps), one per sample.

    The cap's clock is ``ppm`` off the laptop's, so sample n is measured at
    ``n / (FS * (1 + ppm * 1e-6))`` s. Each chunk arrives DELAY s plus an exponential
    jitter (mean 5 ms) after its newest sample. ``stall`` = (start, length) s: chunks
    due in that span wait for its end and then arrive together.
    """
    rng = np.random.default_rng(seed)
    true_rate = FS * (1 + ppm * 1e-6)
    n_chunks = int(seconds * FS) // CHUNK
    numbers = np.arange(n_chunks * CHUNK)
    true_times = 1000.0 + numbers / true_rate  # LSL time when each sample is measured
    arrivals = true_times[CHUNK - 1 :: CHUNK] + DELAY + rng.exponential(0.005, n_chunks)
    if stall is not None:
        start, length = stall
        stuck = (arrivals >= 1000.0 + start) & (arrivals < 1000.0 + start + length)
        arrivals[stuck] = 1000.0 + start + length + 0.001 * np.arange(stuck.sum())

    outlet = FakeOutlet()
    clock = iter(arrivals)
    streamer = brainaccess_lsl.Streamer(
        outlet,
        FS,
        rows=[1, 2],
        number_row=0,
        streaming_row=3,
        clock=lambda: next(clock),
    )
    for k in range(n_chunks):
        part = numbers[k * CHUNK : (k + 1) * CHUNK]
        eeg = rng.normal(size=(2, CHUNK))
        streamer.on_chunk(make_chunk(part, eeg, np.ones(CHUNK)), CHUNK)
    return true_times, np.array(outlet.stamps)


def test_fit_clock_uses_the_nominal_rate_while_the_arrivals_span_is_short():
    index = np.arange(24, 2000, 25)  # 8 s of chunks
    arrival = 50.0 + index / FS + DELAY + np.tile([0.0, 0.002, 0.010, 0.001], 20)

    slope, intercept = brainaccess_lsl.fit_clock(index, arrival, FS)

    assert slope == 1 / FS
    assert intercept == pytest.approx(50.0 + DELAY + 0.0015, abs=1e-9)  # the median


def test_fit_clock_recovers_the_rate_and_ignores_late_arrivals():
    index = np.arange(24, 15000, 25)  # 60 s of chunks
    rate = FS * (1 - 30e-6)
    arrival = 7000.0 + index / rate + DELAY
    arrival[100:110] += 0.5  # a burst of late chunks

    slope, intercept = brainaccess_lsl.fit_clock(index, arrival, FS)

    assert 1 / slope == pytest.approx(rate, rel=1e-8)
    assert intercept == pytest.approx(7000.0 + DELAY, abs=1e-6)


def test_streamer_sends_the_electrode_rows_and_counts_lost_samples():
    outlet = FakeOutlet()
    streamer = brainaccess_lsl.Streamer(
        outlet, FS, rows=[2, 1], number_row=0, streaming_row=3, clock=lambda: 10.0
    )
    eeg = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    streamer.on_chunk(make_chunk(np.array([0, 1, 2]), eeg, np.array([1, 0, 1])), 3)

    assert outlet.chunks[0].dtype == np.float32
    np.testing.assert_array_equal(outlet.chunks[0], [[4, 1], [5, 2], [6, 3]])
    np.testing.assert_allclose(np.diff(outlet.stamps), 1 / FS)
    assert outlet.stamps[-1] == pytest.approx(10.0)  # the newest sample, at arrival
    assert (streamer.sent, streamer.lost) == (3, 1)


def test_stamps_follow_a_drifting_cap_clock_at_a_constant_offset():
    true_times, stamps = stream(600)

    error = (stamps - true_times)[true_times > true_times[0] + 120]
    # Within half a sample; the nominal 1 / FS spacing would drift by 12 ms
    assert np.ptp(error) < 0.002
    assert DELAY < np.median(error) < DELAY + 0.005  # the typical delivery delay


@pytest.mark.parametrize("length", [2.0, 5.0, 10.0])
def test_a_bluetooth_stall_does_not_shift_the_stamps(length):
    _, clean = stream(400)
    _, stamps = stream(400, stall=(250.0, length))

    # Same cap and jitter: only the late chunks differ
    assert np.max(np.abs(stamps - clean)) < 0.001
