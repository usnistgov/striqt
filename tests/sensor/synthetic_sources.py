"""factories and oracles for sweeps over the synthetic (function generator) sources.

The synthetic bindings call the `striqt.analysis.testing` generators at the source
sample rate with absolute indices referenced to the corrected capture. Thus, the
corrected output is the same generator evaluated at `capture.sample_rate` from
index 0. The presets keep every acquisition under 5e4 samples per port.
"""

from __future__ import annotations

import dataclasses
import math
import threading
from collections.abc import Iterable
from fractions import Fraction
from typing import ClassVar, Optional

import numpy as np
from sweep_strategies import SOURCE, make_capture, rebound

import striqt.analysis as sa
import striqt.sensor as ss
import striqt.waveform as sw
from striqt.analysis import testing

BINDINGS = {
    'single_tone': ss.bindings.single_tone,
    'noise': ss.bindings.noise,
    'sawtooth': ss.bindings.sawtooth,
    'dirac_delta': ss.bindings.dirac_delta,
}

GENERATORS = {
    'single_tone': testing.single_tone,
    'noise': testing.circular_awgn,
    'sawtooth': testing.sawtooth,
    'dirac_delta': testing.dirac_delta,
}

# capture fields of each binding that are also generator keywords
SIGNAL_KWS = {
    'single_tone': ('frequency_offset', 'snr'),
    'noise': ('noise_psd',),
    'sawtooth': ('period', 'power'),
    'dirac_delta': ('time', 'power'),
}

RESAMPLE_FILTER = {
    'port': (0, 1),
    'sample_rate': 6.144e6,
    'duration': 2e-3,
    'analysis_bandwidth': 5e6,
}
RESAMPLE_ONLY = {
    'port': (0, 1),
    'sample_rate': 6e6,
    'duration': 2e-3,
    'analysis_bandwidth': float('inf'),
}
SCALE_ONLY = {
    'port': (0, 1),
    'sample_rate': 15.36e6,
    'duration': 1e-3,
    'analysis_bandwidth': float('inf'),
    'host_resample': False,
}
FILTER_ONLY = {
    'port': (0, 1),
    'sample_rate': 7.68e6,
    'duration': 2e-3,
    'analysis_bandwidth': 5e6,
    'host_resample': False,
}
PRESETS = {
    'resample_filter': RESAMPLE_FILTER,
    'resample_only': RESAMPLE_ONLY,
    'scale_only': SCALE_ONLY,
    'filter_only': FILTER_ONLY,
}
ONE_PORT = {**SCALE_ONLY, 'port': 0}

LO_SHIFT_CAPTURE = {
    'port': (0, 1),
    'sample_rate': 7.68e6,
    'duration': 1e-3,
    'analysis_bandwidth': 3.072e6,
}

FILTER_SIZE = ss.lib.compute.corrections.FILTER_SIZE

# 8 kHz divides all four preset sample rates
PSD_RESOLUTION = 8e3
DETECTOR_PERIOD = Fraction(1, 8000)
ANALYSIS = ss.specs.BundledAnalysis.from_dict({
    'iq_waveform': {},
    'power_spectral_density': {
        'window': 'hann',
        'frequency_resolution': PSD_RESOLUTION,
    },
    'channel_power_time_series': {'detector_period': DETECTOR_PERIOD},
})

IQ_ONLY = ss.specs.BundledAnalysis.from_dict({'iq_waveform': {}})
SPECTROGRAM = ss.specs.BundledAnalysis.from_dict({
    'spectrogram': {'window': 'hann', 'frequency_resolution': PSD_RESOLUTION}
})

NO_SINK = ss.specs.ZarrSink(path=None)


def preset_capture(binding: str, **kws):
    """return the capture spec of `binding` built from `RESAMPLE_FILTER` updated with
    `kws`."""
    return BINDINGS[binding].schema.capture(**{**RESAMPLE_FILTER, **kws})


def preset_sweep(
    binding: str,
    captures,
    *,
    analysis=ANALYSIS,
    loops=(),
    source=SOURCE,
    **replace,
):
    """return a sweep spec bound to `binding` with `NO_SINK` unless `replace` gives
    `sink`."""
    cls = BINDINGS[binding].implementation.action_cls
    replace.setdefault('sink', NO_SINK)
    return cls(
        source=source,
        captures=tuple(captures),
        loops=tuple(loops),
        analysis=analysis,
        **replace,
    )


def tone_capture(preset: dict, **kws) -> ss.specs.SingleToneCapture:
    """return a `single_tone` capture from `preset` at a 1 MHz offset with no added
    noise, with `kws` overriding both."""
    fields = {**preset, 'frequency_offset': 1e6, 'snr': None, **kws}
    return preset_capture('single_tone', **fields)


def tone_captures(
    offsets: Iterable[float], **kws
) -> tuple[ss.specs.SingleToneCapture, ...]:
    """return one `ONE_PORT` `tone_capture` per entry of `offsets` (Hz)"""
    return tuple(tone_capture(ONE_PORT, **kws, frequency_offset=f) for f in offsets)


def tone_sweep(offsets, *, analysis=IQ_ONLY, **replace):
    """return a `single_tone` sweep with `NO_SINK` over ``tone_captures(offsets)``"""
    return preset_sweep(
        'single_tone', tone_captures(offsets), analysis=analysis, **replace
    )


def fs_sdr(capture, source=SOURCE) -> float:
    """return the source sample rate (S/s) from which `capture` is resampled"""
    return float(
        ss.lib.compute.design_resampler(capture, source.master_clock_rate)['fs_sdr']
    )


def spectrogram_frames(capture, spec) -> tuple[int, float]:
    """return the frame count and hop period (s) of the spectrogram of `capture` under
    `spec`."""
    nfft = round(capture.sample_rate / spec.frequency_resolution)
    hop = nfft - round(Fraction(spec.fractional_overlap) * nfft)
    count = round(capture.duration * capture.sample_rate)
    return (count - nfft) // hop + 1, hop / capture.sample_rate


def source_count(capture, source=SOURCE) -> int:
    """return the source-rate sample count of `capture.duration`, from the exact
    rational resampler ratio with a half sample rounded up."""
    design = ss.lib.compute.design_resampler(capture, source.master_clock_rate)
    samples_out = round(capture.duration * capture.sample_rate)
    exact = Fraction(samples_out * design['nfft'], design['nfft_out'])
    return math.floor(exact + Fraction(1, 2))


def expected_raw(
    binding: str,
    capture,
    source=SOURCE,
    *,
    overlaps=None,
    xp=np,
):
    """return the acquisition buffer ``[lead overlap | source_count | tail overlap]``,
    computed by one call of the generator of `binding` at the sample rate returned by
    `fs_sdr`.

    Args:
        binding: a key of `BINDINGS`
        capture: the capture spec of the acquisition
        source: the function source spec
        overlaps: the (lead, tail) overlap sample counts at `fs_sdr`; `None` selects
            the correction overlaps of `capture` under `source`
        xp: the array namespace of the result

    Returns:
        the samples from index ``-lead``, shape
        ``(ports, lead + source_count + tail)``
    """
    if overlaps is None:
        overlaps = ss.lib.compute.get_correction_overlaps(capture, source, None)
    fs = fs_sdr(capture, source)
    record = source_count(capture, source)
    count = overlaps[0] + record + overlaps[1]
    return generator(
        binding, capture, sample_rate=fs, start_index=-overlaps[0], count=count, xp=xp
    )


def build_acquired_iq(x, capture, source=SOURCE, *, info=None, power_units='mW'):
    """return `x` packaged as the `AcquiredIQ` of `capture` before any correction"""
    return ss.specs.AcquiredIQ(
        x=x,
        capture=capture,
        power_units=power_units,
        dynamic_range_dB=None,
        info=ss.specs.AcquisitionInfo() if info is None else info,
        extra_data={},
        source_spec=source,
        resampler=ss.lib.compute.design_resampler(capture, source.master_clock_rate),
        radio=source.radio_context(capture),
    )


@dataclasses.dataclass(frozen=True, eq=False)
class Stages:
    """the acquisition of one capture, without and with the conditioning attached"""

    raw: ss.specs.AcquiredIQ
    """the acquired samples,
    ``[lead overlap | round(duration*fs_sdr) | tail overlap]`` at `fs_sdr`"""
    corrected: ss.specs.AcquiredIQ
    """the acquisition returned by `attach_corrections` for `raw`, from which
    `unfiltered`, `filtered`, and `aligned` return a conditioned waveform at
    `capture.sample_rate`"""
    overlaps: tuple[int, int]
    """lead and tail overlap sample counts at `fs_sdr`"""
    resampler: dict
    """the resampler design of the controller"""


def acquire_corrected(
    binding,
    capture,
    *,
    source=SOURCE,
    analysis=None,
    array_backend=None,
) -> Stages:
    """acquire `capture` from a fresh controller and attach the conditioning.

    Args:
        binding: a key of `BINDINGS` or a bound sensor
        capture: the capture spec to arm
        source: the function source spec
        analysis: the analysis targeted by the controller, or None
        array_backend: replaces that field of `source` when given
    """
    if isinstance(binding, str):
        binding = BINDINGS[binding]
    if array_backend is not None:
        source = source.replace(array_backend=array_backend)
    with binding.from_source_spec(source, reuse_iq=False, analysis=analysis) as ctrl:
        ctrl._arm_spec(capture)
        raw = ctrl.acquire()
        overlaps = ss.lib.compute.get_correction_overlaps(capture, source, analysis)
        resampler = dict(ctrl.get_resampler())
    corrected = ss.lib.compute.attach_corrections(raw)
    return Stages(raw, corrected, overlaps, resampler)


def unfiltered(iq: sa.AcquiredIQ) -> sw.typing.Array:
    """return the resampled waveform before the analysis filter, trigger-shifted when
    a trigger is set."""
    return iq.preprocess(prefer_filtered=False, prefer_aligned=True)


def filtered(iq: sa.AcquiredIQ) -> sw.typing.Array:
    """return the resampled and low-passed waveform, without the trigger shift"""
    return iq.preprocess(prefer_filtered=True, prefer_aligned=False)


def aligned(iq: sa.AcquiredIQ) -> sw.typing.Array:
    """return the resampled, low-passed, and trigger-shifted waveform"""
    return iq.preprocess(prefer_filtered=True, prefer_aligned=True)


def generator(
    binding: str, capture, *, sample_rate, start_index, count, xp=np, ports=None
):
    """return the `striqt.analysis.testing` waveform of `capture`, shape
    ``(ports, count)``.

    `ports` defaults to the port count of `capture`. The noise-bearing generators
    reproduce the acquisition row for row only at that count.
    """
    if ports is None:
        ports = len(capture.port) if isinstance(capture.port, tuple) else 1
    kws = {name: getattr(capture, name) for name in SIGNAL_KWS[binding]}
    if binding == 'noise':
        kws['power'] = kws.pop('noise_psd') * sample_rate
    kws.update(ports=ports, start_index=start_index, count=count, xp=xp)
    return GENERATORS[binding](None, sample_rate, **kws)


def expected_corrected(binding: str, capture):
    """return the corrected waveform of `capture` under the uniform time origin: the
    generator at `capture.sample_rate` from index 0.

    The return is None for the noise binding.
    """
    if binding == 'noise':
        return None
    count = round(capture.duration * capture.sample_rate)
    return generator(
        binding, capture, sample_rate=capture.sample_rate, start_index=0, count=count
    )


def run_in_memory(sweep, *, loop=False, take=None, delayed=False, **replace) -> list:
    """run `sweep` through `open_resources` and `iterate_sweep` with a `NoSink`.

    Returns:
        one `xarray.Dataset` per capture, or the `DelayedDataset` of each when
        `delayed` is True, truncated to the first `take` when `take` is set
    """
    datasets = []
    with ss.open_resources(sweep, None) as resources:
        # nothing is written even when the sink of the sweep names a path
        replace.setdefault('sink', ss.sinks.NoSink(sweep))
        results = ss.iterate_sweep(resources, loop=loop, **replace)
        for dd in results:
            if dd is None:
                continue
            datasets.append(dd if delayed else ss.lib.compute.from_delayed(dd))
            if take is not None and len(datasets) >= take:
                break
    return datasets


def flat_rows(ds):
    """return `ds` with the `port` dimension stacked into `capture`, in capture order
    and then receiver port order."""
    flat = ds.stack(row=('capture', 'port'), create_index=False)
    flat = flat.drop_vars('capture', errors='ignore').rename(row='capture')
    return flat.transpose('capture', ...)


class FakeTrigger:
    """a stand-in for `striqt.analysis.Trigger` that shifts each port by a fixed lag.

    `lags` is one lag (s) per port; a scalar applies to every port.
    """

    def __init__(self, lags, max_lag=None):
        self.lags = lags
        self._max_lag = max_lag

    def max_lag(self, capture, radio=None) -> float:
        if self._max_lag is not None:
            return self._max_lag
        return float(np.max(np.abs(self.lags)))

    def __call__(
        self,
        iq: sw.typing.Array | sa.AcquiredIQ,
        capture: sa.specs.Capture,
        radio: sa.specs.RadioContext | None = None,
    ) -> sw.typing.Array:
        if isinstance(iq, sa.AcquiredIQ):
            x = iq.preprocess(prefer_aligned=False)
        else:
            x = iq
        xp = sw.array_namespace(x)
        lags = xp.asarray(self.lags, dtype='float64')
        return xp.broadcast_to(lags, (x.shape[0],)).copy()


# %% derived sweeps shared by several sensor test modules

TONE_OFFSETS = (1e6, 2e6, 3e6)
CUPY_SOURCE = SOURCE.replace(array_backend='cupy')


def scale_only(**kws):
    """return a `single_tone` capture on the `SCALE_ONLY` path with fields replaced by `kws`"""
    return preset_capture('single_tone', **{**SCALE_ONLY, **kws})


def cupy_sweep(captures, *, analysis=IQ_ONLY, loops=(), **kws):
    """return a `single_tone` sweep over `captures` on the cupy array backend"""
    return preset_sweep(
        'single_tone',
        captures,
        analysis=analysis,
        loops=loops,
        source=CUPY_SOURCE,
        **kws,
    )


def mixed_rate_sweep(path=None, **sink_kws):
    """return a sweep of 2 single-tone captures at 2 sample rates and bandwidths. The
    PSD frequency grids and the IQ time axes differ between the captures.

    With `path`, the sink is a `ZarrSink` at `path` with `sink_kws`; otherwise the
    preset sink.
    """
    captures = (
        preset_capture('single_tone', sample_rate=6.144e6),
        preset_capture('single_tone', sample_rate=3.072e6, analysis_bandwidth=2.5e6),
    )
    sweep = preset_sweep('single_tone', captures)
    if path is None:
        return sweep
    return sweep.replace(sink=ss.specs.ZarrSink(path=str(path), **sink_kws))


def outer_join(datasets):
    """return the per-capture `datasets` concatenated along `capture`.

    A dimension with a coordinate is outer-joined by value. A dimension without a
    coordinate is padded with NaN after the last position to the longest length
    over `datasets`.
    """
    # `xarray.concat` raises when a dimension without an index has different sizes
    # in 2 of `datasets`
    import xarray as xr

    lengths: dict = {}
    for ds in datasets:
        for dim, size in ds.sizes.items():
            if dim not in ds.coords:
                lengths[dim] = max(size, lengths.get(dim, 0))

    padded = []
    for ds in datasets:
        pad = {d: (0, n - ds.sizes[d]) for d, n in lengths.items() if d in ds.sizes}
        pad = {d: widths for d, widths in pad.items() if widths[1] > 0}
        padded.append(ds.pad(pad) if pad else ds)

    return xr.concat(padded, 'capture', join='outer', combine_attrs='drop_conflicts')


class ToyRows(sa.specs.Analysis):
    rate: float = 3000.0


class ToyTwin(sa.specs.Analysis):
    rate: float = 3000.0


TOY_PORTS = (0, 1)


def toy_rows_sweep(durations, *, twin_rate=None, sink=None):
    """return a sweep that runs `toy_rows`, and `toy_twin` when `twin_rate` is given."""

    @sa.register.coordinates('int32', standard_name='Toy bin')
    def toy_bin(capture: sa.specs.Capture, spec: sa.specs.Analysis) -> np.ndarray:
        """0 and the capture `duration` in ms"""
        return np.array([0, round(capture.duration * 1e3)], dtype='int32')

    @sa.register.dimension
    def toy_sample(capture: sa.specs.Capture, spec: sa.specs.Analysis) -> int:
        return round(capture.duration * spec.rate)  # ty: ignore[missing-attribute]

    def body(x: np.ndarray, capture: sa.specs.Capture, rate: float) -> np.ndarray:
        return toy_rows_values(round(capture.duration * rate))

    @sa.register.measurement(
        ToyRows,
        dtype='float32',
        standard_name='Toy rows',
        long_name='Toy rows',
        coord_factories=[toy_bin, toy_sample],
    )
    def toy_rows(
        x: np.ndarray, capture: sa.specs.Capture, rate: float = 3000.0
    ) -> np.ndarray:
        return body(x, capture, rate)

    @sa.register.measurement(
        ToyTwin,
        dtype='float32',
        standard_name='Toy twin',
        long_name='Toy twin',
        coord_factories=[toy_sample],
    )
    def toy_twin(
        x: np.ndarray, capture: sa.specs.Capture, rate: float = 3000.0
    ) -> np.ndarray:
        return body(x, capture, rate)[:, 0]

    class ToyAnalyses(sa.specs.AnalysisGroup):
        toy_rows: Optional[ToyRows] = None
        toy_twin: Optional[ToyTwin] = None

    ctrl = rebound(
        ss.bindings.single_tone,
        'toy_rows',
        register=True,
        module=__name__,
        analysis=ToyAnalyses,
    )
    twin = None if twin_rate is None else ToyTwin(rate=twin_rate)
    return ctrl.implementation.action_cls(
        source=SOURCE,
        captures=tuple(make_capture(port=TOY_PORTS, duration=d) for d in durations),
        analysis=ToyAnalyses(toy_rows=ToyRows(), toy_twin=twin),
        sink=ss.specs.ZarrSink(path=None) if sink is None else sink,
    )


def toy_rows_values(length: int) -> np.ndarray:
    """return the `toy_rows` output of shape ``(2 ports, 2 bins, length)``.

    Each value is ``100 * port + 10 * bin + sample``.
    """
    port, bin_, sample = np.indices((len(TOY_PORTS), 2, length))
    return (100 * port + 10 * bin_ + sample).astype('float32')


def toy_rows_reference(duration_ms: int, shape: tuple[int, ...]) -> np.ndarray:
    values = toy_rows_values(3 * duration_ms)
    block = np.full((len(TOY_PORTS), *shape), np.nan, dtype='float32')
    block[:, 0, : values.shape[2]] = values[:, 0]
    block[:, duration_ms, : values.shape[2]] = values[:, 1]
    return block


# %% a blocked `on_analyzed` hook


class PacedSource(BINDINGS['single_tone'].implementation.source_cls):
    """a source that waits for `entered` before each read after the first"""

    entered: ClassVar[threading.Event] = threading.Event()
    reads: ClassVar[int] = 0

    def read(self, buffers, offset, count, timeout_sec=None, *, on_overflow='except'):
        PacedSource.reads += 1
        if self.reads > 1 and not self.entered.wait(timeout=30):
            raise TimeoutError('the hook was never entered')
        return super().read(
            buffers, offset, count, timeout_sec, on_overflow=on_overflow
        )


class LivePacedSource(PacedSource):
    live_stream: ClassVar[bool] = True


class LiveStreamSource(BINDINGS['single_tone'].implementation.source_cls):
    live_stream: ClassVar[bool] = True


class BlockedHook:
    """an `on_analyzed` hook that blocks at its first call.

    The first call sets `entered` and waits for `release`.
    """

    seen: list
    """the ``(capture_index, burst_index)`` of every call, in call order"""

    def __init__(self, entered, release):
        self.entered = entered
        self.release = release
        self.seen = []

    def __call__(self, dd):
        if not self.seen:
            self.entered.set()
            if not self.release.wait(timeout=30):
                raise TimeoutError('the acquisition thread never released the hook')
        coords = dd.extra_coords
        self.seen.append((int(coords.capture_index), int(coords.burst_index)))


def blocked_hook(monkeypatch, returns, *, live_stream=False) -> BlockedHook:
    """install a paced source class in the ``single_tone`` binding, and return a
    `BlockedHook`.

    The source class is `LivePacedSource` when `live_stream` is True, and
    `PacedSource` otherwise. The hook is released when `Controller.acquire_burst`
    has returned or raised `returns` times.
    """
    entered = threading.Event()
    release = threading.Event()
    acquire_burst = ss.lib.controller.Controller.acquire_burst
    remaining = [returns]

    def counted(self, *args, **kws):
        try:
            return acquire_burst(self, *args, **kws)
        finally:
            remaining[0] -= 1
            if remaining[0] == 0:
                release.set()

    monkeypatch.setattr(ss.lib.controller.Controller, 'acquire_burst', counted)
    monkeypatch.setattr(
        BINDINGS['single_tone'].implementation,
        'source_cls',
        LivePacedSource if live_stream else PacedSource,
    )
    monkeypatch.setattr(PacedSource, 'entered', entered)
    monkeypatch.setattr(PacedSource, 'reads', 0)
    return BlockedHook(entered, release)


def backpressure_hook(monkeypatch) -> BlockedHook:
    """return a `BlockedHook` that is released at the first `AcquisitionQueue.put` on
    a queue that is full after the hook is entered."""
    entered = threading.Event()
    release = threading.Event()
    queue_cls = ss.lib.controller.AcquisitionQueue
    put = queue_cls.put

    def watched(self, item, block=True, timeout=None):
        if self.full():
            if not entered.wait(timeout=30):
                raise TimeoutError('the hook was never entered')
            if self.full():
                release.set()
        return put(self, item, block, timeout)

    monkeypatch.setattr(queue_cls, 'put', watched)
    return BlockedHook(entered, release)
