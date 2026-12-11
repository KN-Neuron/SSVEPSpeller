"""Stream a BrainAccess cap to LSL, with timestamps on the laptop's clock.

Usage:
    .venv/bin/python scripts/brainaccess_lsl.py                         # first BA MIDI found
    .venv/bin/python scripts/brainaccess_lsl.py --device "BA MIDI 026"

Needs the BrainAccess SDK: .venv/bin/pip install brainaccess==4.0.0

Connects to the cap over Bluetooth and publishes its electrodes as an LSL stream of type
EEG, named after the cap (also its source id), at the cap's rate (250 Hz), labelled
MIDI_LABELS (the pin order of BrainAccess Board's MIDI template). Bias feedback comes
from BIAS_ELECTRODES. scripts/record.py and scripts/online.py find the stream by type.

Timestamps: sample number n gets ``intercept + slope * n``, a line through the times the
chunks arrived (pylsl.local_clock(), the clock the GUI stamps its markers with) over the
last CLOCK_WINDOW s, refitted every CLOCK_REFIT s; chunks that arrived late are left out
of the fit (fit_clock). So the samples keep the cap's even spacing, without Bluetooth
jitter, and the slope follows the cap's real rate, so the timestamps don't drift against
the markers. (Stamping at the nominal 1 / fs from one anchor turns the cap's clock error
into a drift of about 1 ms per minute.) What is left is a constant offset, the typical
Bluetooth delivery delay, so keep one streamer running for a whole session.

Prints the samples sent, the fitted rate and the lost samples every STATUS_EVERY s.
Ctrl+C stops the stream and disconnects.
"""

import argparse
from collections import deque
import subprocess
import tempfile
import threading

import numpy as np
import pylsl

# Electrode label of each pin, in streaming order (BrainAccess Board's MIDI template)
MIDI_LABELS = ["P8", "O2", "P4", "C4", "F8", "F4", "Oz", "Cz"]
MIDI_LABELS += ["Fz", "Pz", "F3", "O1", "P7", "C3", "P3", "F7"]
BIAS_ELECTRODES = [0]  # pins that drive the bias feedback, P8 as in Board

CLOCK_WINDOW = 120.0  # s of chunk arrivals the clock line is fitted on
CLOCK_REFIT = 1.0  # s of arrival time between two fits
CLOCK_MIN_SPAN = 10.0  # s of arrivals needed before the rate is fitted, not nominal
CLOCK_OUTLIER = 3.0  # chunks later than this many robust SDs are left out of the fit
STATUS_EVERY = 5.0  # s between status prints


def fit_clock(
    index: np.ndarray,
    arrival: np.ndarray,
    fs: float,
    min_span: float = CLOCK_MIN_SPAN,
    outlier: float = CLOCK_OUTLIER,
) -> tuple[float, float]:
    """The line ``arrival ≈ intercept + slope * index`` -> (slope, intercept): slope in s
    per sample, intercept the LSL time of sample 0.

    ``index``: the sample number of each chunk's newest sample, ``arrival``: the LSL time
    that chunk arrived, so always a little after that sample was measured. While the
    arrivals span less than ``min_span`` s, the slope is the nominal 1 / fs and the
    intercept the median of ``arrival - index / fs``. Then: the least-squares line
    through the points that didn't arrive late against it (residual above the median by
    more than ``outlier`` robust SDs, 1.4826 * MAD), refitted until those points stop
    changing (at most 10 times), so a Bluetooth stall can't tilt the line.
    """
    index = np.asarray(index, dtype=np.float64)
    arrival = np.asarray(arrival, dtype=np.float64)
    if arrival.max() - arrival.min() < min_span:
        return 1.0 / fs, float(np.median(arrival - index / fs))

    # Centred, so large LSL times and sample numbers don't cost precision
    x = index - index[0]
    y = arrival - arrival[0]
    keep = np.ones(len(x), dtype=bool)
    for _ in range(10):
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        residuals = y - (intercept + slope * x)
        median = np.median(residuals[keep])
        mad = np.median(np.abs(residuals[keep] - median))
        on_time = residuals <= median + outlier * 1.4826 * mad
        if np.array_equal(on_time, keep):
            break
        keep = on_time
    return float(slope), float(arrival[0] + intercept - slope * index[0])


class ClockFit:
    """The LSL time of each sample number, from the times the chunks arrived.

    Use: for every chunk, ``add(its newest sample number, its arrival time)``, then
    ``stamps(its sample numbers)``.
    """

    def __init__(
        self, fs: float, window: float = CLOCK_WINDOW, refit: float = CLOCK_REFIT
    ):
        """``fs``: nominal rate in Hz. ``window``: s of arrivals kept for the fit.
        ``refit``: s of arrival time between two fits."""
        self.fs = fs
        self.window = window
        self.refit = refit
        self.slope: float | None = None
        self.intercept: float | None = None
        self.fitted_at: float | None = None  # arrival that triggered the last fit
        self.numbers: deque[float] = deque()
        self.arrivals: deque[float] = deque()

    def add(self, number: float, arrival: float) -> None:
        """Keeps the point, forgets points older than ``window`` s and refits the line
        (fit_clock) on the first point and then every ``refit`` s."""
        self.numbers.append(number)
        self.arrivals.append(arrival)
        while arrival - self.arrivals[0] > self.window:
            self.numbers.popleft()
            self.arrivals.popleft()

        if self.fitted_at is None or arrival - self.fitted_at >= self.refit:
            self.slope, self.intercept = fit_clock(self.numbers, self.arrivals, self.fs)
            self.fitted_at = arrival

    def stamps(self, numbers: np.ndarray) -> np.ndarray:
        """LSL times of the samples ``numbers`` -> float64 array, from the last fit."""
        if self.slope is None or self.intercept is None:
            raise ValueError("ClockFit.stamps called before the first point")
        return self.intercept + self.slope * np.asarray(numbers, dtype=np.float64)

    @property
    def rate(self) -> float:
        """The fitted sampling rate in Hz."""
        if self.slope is None:
            raise ValueError("ClockFit.rate called before the first point")
        return 1.0 / self.slope


class Streamer:
    """The SDK's chunk callback: sends the EEG of every chunk to an LSL outlet, with
    ClockFit stamps.

    ``rows``: the electrodes' positions in a chunk, ``number_row`` and ``streaming_row``
    those of the SAMPLE_NUMBER and STREAMING channels (EEGManager.get_channel_index).
    ``outlet`` needs only push_chunk; ``clock`` stamps the arrivals (pylsl.local_clock,
    tests pass their own).
    """

    def __init__(
        self, outlet, fs, rows, number_row, streaming_row, clock=pylsl.local_clock
    ):
        self.outlet = outlet
        self.rows = rows
        self.number_row = number_row
        self.streaming_row = streaming_row
        self.clock = clock
        self.clock_fit = ClockFit(fs)
        self.sent = 0  # samples pushed so far
        self.lost = 0  # of those, samples the SDK filled in because they were lost

    def on_chunk(self, chunk: list, chunk_size: int) -> None:
        """``chunk``: one array of ``chunk_size`` values per streamed channel."""
        arrival = self.clock()  # first, so nothing else delays it
        if chunk_size == 0:
            return
        numbers = np.asarray(chunk[self.number_row], dtype=np.float64)
        eeg = np.stack([chunk[row] for row in self.rows], axis=1).astype(np.float32)
        self.clock_fit.add(numbers[-1], arrival)
        self.outlet.push_chunk(eeg, self.clock_fit.stamps(numbers).tolist())
        self.sent += chunk_size
        self.lost += int(np.sum(np.asarray(chunk[self.streaming_row]) == 0))


def open_outlet(name: str, labels: list[str], fs: float) -> pylsl.StreamOutlet:
    """LSL outlet of type EEG with one float32 channel per label, in µV."""
    info = pylsl.StreamInfo(name, "EEG", len(labels), fs, pylsl.cf_float32, name)
    info.desc().append_child_value("manufacturer", "BrainAccess")
    channels = info.desc().append_child("channels")
    for label in labels:
        channel = channels.append_child("channel")
        channel.append_child_value("label", label)
        channel.append_child_value("unit", "microvolts")
        channel.append_child_value("type", "EEG")
    return pylsl.StreamOutlet(info)


def bluetoothctl(*args: str) -> str:
    return subprocess.run(
        ["bluetoothctl", *args],
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
        timeout=5,
        check=False,
    ).stdout


def forget_cached_headsets() -> None:
    """Removes idle, unpaired "BA ..." devices from BlueZ's cache. On Linux the SDK's
    scan, which connect also runs, misses a headset any scan saw in the last ~30 s."""
    try:
        for line in bluetoothctl("devices").splitlines():
            parts = line.split(" ", 2)
            if len(parts) == 3 and parts[0] == "Device" and parts[2].startswith("BA "):
                info = bluetoothctl("info", parts[1])
                if "Paired: yes" not in info and "Connected: yes" not in info:
                    bluetoothctl("remove", parts[1])
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Could not clear the Bluetooth cache, the scan may miss the cap: {exc}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--device",
        help='name on the cap, e.g. "BA MIDI 026"; default: first BA MIDI found',
    )
    args = parser.parse_args()

    # Here, so the tests and CI run without the SDK
    # pylint: disable=import-error,import-outside-toplevel
    from brainaccess import core
    from brainaccess.core import eeg_channel
    from brainaccess.core.eeg_manager import EEGManager
    from brainaccess.core.gain_mode import GainMode

    core.init()
    # Otherwise the SDK writes bacore.log into the current folder
    core.set_config_fields(log_path=f"{tempfile.gettempdir()}/brainaccess_lsl_core.log")
    try:
        device = args.device
        if device is None:
            print("Scanning (~5 s)...")
            forget_cached_headsets()
            names = [str(found.name) for found in core.scan()]
            midi = [name for name in names if name.startswith("BA MIDI")]
            if not midi:
                raise SystemExit(f"No BA MIDI cap found (found: {names}). Is it on?")
            device = midi[0]

        forget_cached_headsets()
        with EEGManager() as manager:
            print(f"Connecting to {device}...")
            manager.connect(device)
            n = manager.get_device_features().electrode_count()
            labels = (
                MIDI_LABELS if n == len(MIDI_LABELS) else [f"E{i}" for i in range(n)]
            )
            electrodes = [eeg_channel.ELECTRODE_MEASUREMENT + i for i in range(n)]
            for electrode in electrodes:
                manager.set_channel_enabled(electrode, True)
                manager.set_channel_gain(electrode, GainMode.X8)
            for pin in BIAS_ELECTRODES:
                manager.set_channel_bias_feedback(
                    eeg_channel.ELECTRODE_MEASUREMENT + pin
                )
            manager.set_channel_enabled(eeg_channel.SAMPLE_NUMBER, True)
            manager.set_channel_enabled(eeg_channel.STREAMING, True)
            fs = manager.get_sample_frequency()
            manager.load_config()

            streamer = Streamer(
                open_outlet(device, labels, fs),
                fs,
                rows=[manager.get_channel_index(electrode) for electrode in electrodes],
                number_row=manager.get_channel_index(eeg_channel.SAMPLE_NUMBER),
                streaming_row=manager.get_channel_index(eeg_channel.STREAMING),
            )
            disconnected = threading.Event()
            manager.set_callback_disconnect(disconnected.set)
            manager.set_callback_chunk(streamer.on_chunk)
            manager.start_stream()
            print(
                f'Streaming {n} channels at {fs} Hz on LSL as "{device}". Ctrl+C stops.'
            )
            print(f"Battery {manager.get_battery_info().level} %")

            try:
                while not disconnected.wait(STATUS_EVERY):
                    if streamer.sent == 0:
                        print("No samples yet...")
                        continue
                    sdk_rate = manager.get_time_sync_info().sample_rate_hz
                    print(
                        f"{streamer.sent} samples, rate {streamer.clock_fit.rate:.4f} Hz "
                        f"(SDK {sdk_rate:.4f}), {streamer.lost} lost"
                    )
                print("The cap disconnected.")
            except KeyboardInterrupt:
                print("Stopping...")
            finally:
                if manager.is_streaming():
                    manager.stop_stream()
    finally:
        core.close()


if __name__ == "__main__":
    main()
