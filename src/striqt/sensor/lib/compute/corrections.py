from __future__ import annotations as __

import dataclasses
import os
import warnings
from math import ceil, gcd, isfinite, prod
from typing import TYPE_CHECKING, Any, NoReturn, cast

import striqt.analysis as sa

from ... import specs
from .. import util

if TYPE_CHECKING:
    import striqt.waveform as sw

    from ..typing import Array, ResamplerKws, Unpack

else:
    sw = util.lazy_import('striqt.waveform')

FILTER_SIZE = 4001
FIR_TRANSITION_BW = 250e3
MIN_OARESAMPLE_FFT_SIZE = 4 * 4096 - 1
RESAMPLE_COLA_WINDOW = 'hann'
OARESAMPLE_COLA_WINDOW = 'hann'

# bypass for the conjugate correction for downconversion based on high-side LO
IGNORE_HIGHSIDE_LO = int(os.environ.get('STRIQT_IGNORE_HIGHSIDE_LO', '0'))
if IGNORE_HIGHSIDE_LO:
    warnings.warn(
        'bypassing corrections for highside-LO downconversion '
        '(shell STRIQT_IGNORE_HIGHSIDE_LO=1)'
    )

# 1 selects resampling and low-pass in one STFT pass. 0 selects the whole-record FFT
# resampler followed by the FIR.
USE_OARESAMPLE = int(os.environ.get('STRIQT_USE_OARESAMPLE', '1'))
if not USE_OARESAMPLE:
    warnings.warn(
        'the whole-record resampler and FIR are enabled (shell STRIQT_USE_OARESAMPLE=0)'
    )


_TIME_AXIS = 1


def attach_corrections(
    iq: specs.AcquiredIQ,
    *,
    signal_trigger: sa.Trigger | None = None,
    overwrite_x: bool = False,
) -> specs.AcquiredIQ:
    """return a copy of `iq` with the given `signal_trigger` and `overwrite_x`.

    The copy has a `Preprocessor` of its own with every stage empty.

    Args:
        signal_trigger: the trigger run by `preprocess` for alignment, or None
            for `iq.signal_trigger`
        overwrite_x: True lets the resampling stage consume `iq.x` in place and
            replace `x` of the copy with a `ConsumedBuffer`

    Raises:
        TypeError: if `iq.capture` is not a `SensorCapture`
    """
    _sensor_capture(iq)
    if signal_trigger is None:
        signal_trigger = iq.signal_trigger
    return dataclasses.replace(
        iq, signal_trigger=signal_trigger, overwrite_x=overwrite_x
    )


_CONSUMED_MESSAGE = (
    'the acquisition buffer was consumed by the resampling stage under overwrite_x; '
    'read the waveform from preprocess()'
)


@dataclasses.dataclass(frozen=True)
class ConsumedBuffer:
    """the stand-in for `x` of an acquisition after the resampling stage has consumed
    the buffer under `overwrite_x`.

    `shape`, `dtype`, `nbytes`, `ndim`, and `size` are readable. Every read of the
    samples raises `RuntimeError`.
    """

    shape: tuple[int, ...]
    """the shape of the consumed buffer"""
    dtype: Any
    """the dtype of the consumed buffer"""
    nbytes: int
    """the size (in bytes) of the consumed buffer"""

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return prod(self.shape)

    def __array__(self, dtype: Any = None, copy: Any = None) -> NoReturn:
        raise RuntimeError(_CONSUMED_MESSAGE)

    def __array_namespace__(self, api_version: Any = None) -> NoReturn:
        raise RuntimeError(_CONSUMED_MESSAGE)

    def __getitem__(self, key: Any) -> NoReturn:
        raise RuntimeError(_CONSUMED_MESSAGE)

    def __len__(self) -> NoReturn:
        raise RuntimeError(_CONSUMED_MESSAGE)

    def __iter__(self) -> NoReturn:
        raise RuntimeError(_CONSUMED_MESSAGE)


def consumed_buffer(x: Array) -> ConsumedBuffer:
    """return the `ConsumedBuffer` with the shape, dtype, and byte size of `x`."""
    return ConsumedBuffer(tuple(x.shape), x.dtype, int(x.nbytes))


class Preprocessor(sa.Preprocessor):
    """the sensor signal path of one acquisition, memoized stage by stage.

    An instance holds a weak reference to the acquisition and memoizes the stages of
    only that acquisition. Each stage runs only on the first call that needs the
    stage, so `x` of the acquisition must not change after that call.
    """

    def __init__(self, iq: specs.AcquiredIQ) -> None:
        super().__init__(iq)
        self.resampled: tuple[Array, int | None] | None = None
        self.unfiltered: Array | None = None
        self.filtered: Array | None = None
        self.shifts: Array | None = None
        self.outputs: dict[tuple[bool, bool], Array] = {}
        self.aligning: bool = False

    @property
    def iq(self) -> specs.AcquiredIQ:
        """the sensor acquisition that the preprocessor conditions.

        Raises:
            RuntimeError: if the acquisition has been garbage collected
        """
        return cast('specs.AcquiredIQ', super().iq)

    def __call__(
        self, *, prefer_filtered: bool = True, prefer_aligned: bool = True
    ) -> Array:
        """return the waveform conditioned from `x` of the acquisition.

        The waveform is `x` of the acquisition multiplied by `voltage_scale`,
        resampled to `capture.sample_rate` when `capture.host_resample` is set, and
        conjugated at the receiver ports in `conjugate`. The resampled waveform is
        low-passed to a finite `capture.analysis_bandwidth` for either value of
        `prefer_filtered` when 2 conditions hold: `needs_resample` returns True for
        the capture, and the environment variable ``STRIQT_USE_OARESAMPLE`` is not 0.

        2 calls that select the same waveform return the same array object.

        Args:
            prefer_filtered: True selects the FIR low-pass to
                `capture.analysis_bandwidth` when `needs_analysis_filter` returns
                True for the acquisition
            prefer_aligned: True selects the span that starts at the trigger shift of
                each receiver port when the acquisition has a trigger; otherwise the
                span starts at the first IQ sample after the lead overlap

        Returns:
            shape (receiver port, IQ sample) array of
            ``round(capture.duration * capture.sample_rate)`` IQ samples per receiver
            port, in the units of `x` multiplied by `voltage_scale` and in the
            namespace of `x`

        Raises:
            TypeError: if `capture` of the acquisition is not a `SensorCapture`
            RuntimeError: if the trigger measurement calls the preprocessor with
                `prefer_aligned` True during alignment, or if the acquisition has
                been garbage collected
            ValueError: if `x` has fewer IQ samples than the STFT resampler requires
                for the capture and the overlaps, if the whole-record resampler reads
                a record that does not resample to a whole number of IQ samples or an
                LO offset that is not a whole number of DFT bins of the record, or if
                the resampled waveform has fewer IQ samples than the largest trigger
                shift plus the returned span
        """
        iq = self.iq
        capture = _sensor_capture(iq)
        filtered = prefer_filtered and needs_analysis_filter(iq)
        aligned = prefer_aligned and iq.signal_trigger is not None
        key = (filtered, aligned)

        if key in self.outputs:
            return self.outputs[key]
        if aligned and self.aligning:
            raise RuntimeError(
                'the signal_trigger measurement selected prefer_aligned=True while '
                'the alignment was being computed; a trigger must select '
                'prefer_aligned=False'
            )

        base = _filtered_stage(self) if filtered else _unfiltered_stage(self)
        size_out = round(capture.duration * capture.sample_rate)

        if aligned:
            out = _apply_trigger_shifts(base, _trigger_shifts(self), size_out)
        else:
            out = sw.axis_slice(base, 0, size_out, axis=_TIME_AXIS)

        assert out.shape[_TIME_AXIS] == size_out
        self.outputs[key] = out
        return out


def needs_analysis_filter(iq: specs.AcquiredIQ) -> bool:
    """return whether `preprocess` low-passes `iq` to `analysis_bandwidth` with the FIR.

    The FIR runs when `analysis_bandwidth` is finite, except when the oaresample path
    resamples the capture.
    """
    capture = _sensor_capture(iq)
    if not isfinite(capture.analysis_bandwidth):
        return False
    return not (USE_OARESAMPLE and needs_resample(iq.resampler, capture))


def _sensor_capture(iq: specs.AcquiredIQ) -> specs.SensorCapture:
    if not isinstance(iq.capture, specs.SensorCapture):
        raise TypeError('iq.capture must be a capture specification')
    return iq.capture


def _resampled_stage(pp: Preprocessor) -> tuple[Array, int | None]:
    """return the resampled `x` and the lead pad in output samples.

    The waveform is `x` scaled by the voltage scale, resampled to
    `capture.sample_rate`, and conjugated at the ports in `conjugate`. No other stage
    reads `x` of the acquisition. Under `overwrite_x`, the stage consumes `x` in
    place. When the output is an array other than `x`, the stage then replaces `x` of
    the acquisition with a `ConsumedBuffer`.
    """
    if pp.resampled is not None:
        return pp.resampled

    iq = pp.iq
    x = iq.x
    capture = _sensor_capture(iq)
    max_lag = _get_max_trigger_lag(iq.source_spec, capture, iq.radio, iq.signal_trigger)
    resample_kws = {
        'overwrite_x': iq.overwrite_x,
        'min_overlap': max_lag,
        'axis': _TIME_AXIS,
    }

    with sa.util.stage('resampling filter'):
        if not needs_resample(iq.resampler, capture):
            y, offs = _scale_only(iq, **resample_kws)
        elif USE_OARESAMPLE:
            y, offs = _oaresample(iq, **resample_kws)
        else:
            y, offs = _resample(iq, **resample_kws)

        if iq.conjugate and not IGNORE_HIGHSIDE_LO:
            # _scale_only returns the acquisition buffer itself when there is nothing
            # to scale, so the conjugate runs in place only on a fresh array or under
            # overwrite_x
            y = _apply_conj(
                y, iq.conjugate, overwrite_x=iq.overwrite_x or y is not iq.x
            )

    if iq.overwrite_x and y is not x:
        iq.x = cast('Array', consumed_buffer(x))

    pp.resampled = (y, offs)
    return pp.resampled


def _unfiltered_stage(pp: Preprocessor) -> Array:
    """return the resampled waveform from the lead offset, with the tail overlap."""
    if pp.unfiltered is None:
        y, offs = _resampled_stage(pp)
        if offs is not None:
            y = sw.axis_slice(y, offs, None, axis=_TIME_AXIS)
        pp.unfiltered = y
    return pp.unfiltered


def _filtered_stage(pp: Preprocessor) -> Array:
    """return the low-passed waveform from the lead offset, with the tail overlap.

    When `needs_analysis_filter` returns False for the acquisition, the return value
    is the array returned by `_unfiltered_stage`.
    """
    if pp.filtered is not None:
        return pp.filtered

    iq = pp.iq
    if not needs_analysis_filter(iq):
        pp.filtered = _unfiltered_stage(pp)
        return pp.filtered

    capture = _sensor_capture(iq)
    y, offs = _resampled_stage(pp)
    xp = sw.array_namespace(y)
    h = sw.design_fir_lpf(
        bw=capture.analysis_bandwidth,
        fs=capture.sample_rate,
        transition_bw=FIR_TRANSITION_BW,
        numtaps=FILTER_SIZE,
        xp=xp,
    )
    with sa.util.stage('analysis filter'):
        z = sw.oaconvolve(y, h[xp.newaxis, :], 'same', axes=_TIME_AXIS)
    if offs is not None:
        z = sw.axis_slice(z, offs, None, axis=_TIME_AXIS)
    pp.filtered = z
    return z


def trigger_shifts(iq: specs.AcquiredIQ) -> Array:
    """return the alignment shift of `iq` at each receiver port, in output samples.

    `iq.trigger_shifts` is returned when set. Otherwise the return value is the shift
    memoized by `iq.preprocess` from the trigger of the acquisition.

    Raises:
        TypeError: if `iq.capture` is not a `SensorCapture`
        ValueError: if the acquisition has no trigger
    """
    if iq.trigger_shifts is not None:
        return iq.trigger_shifts
    if iq.signal_trigger is None:
        raise ValueError('the acquisition has no signal trigger')
    return _trigger_shifts(iq.preprocess)


def _trigger_shifts(pp: Preprocessor) -> Array:
    """return the per-port shift, in samples, from the trigger of the acquisition.

    `trigger_shifts` of the acquisition is returned when set. `pp.aligning` is True
    while the trigger measurement runs on the acquisition.
    """
    if pp.shifts is not None:
        return pp.shifts

    iq = pp.iq
    if iq.trigger_shifts is not None:
        pp.shifts = iq.trigger_shifts
        return pp.shifts
    capture = _sensor_capture(iq)
    trigger = iq.signal_trigger
    assert trigger is not None

    pp.aligning = True
    try:
        lags = trigger(iq, capture, iq.radio)
    finally:
        pp.aligning = False

    xp = sw.array_namespace(lags)
    pp.shifts = xp.rint(lags * capture.sample_rate).astype('int')
    return pp.shifts


# `lru_cache` keys on the capture without conversion to `SensorCapture`, because
# `setup.radio_context` reads fields of the capture subclass
@sa.util.lru_cache(maxsize=30000)
def get_correction_overlaps(
    capture: specs.SensorCapture,
    setup: specs.Source,
    analysis: specs.AnalysisGroup | None = None,
) -> tuple[int, int]:
    """return the ``(lead, tail)`` acquisition overlap of `capture` in source samples.

    The lead covers the transient of the conditioning filters. The tail covers that
    transient and the largest lag of the trigger named by ``setup.signal_trigger``.
    The padded record is a whole number of resampler FFTs on the whole-record path
    and a whole number of STFT hops on the oaresample path.

    Args:
        capture: the capture with the `duration`, `sample_rate`, and
            `analysis_bandwidth` that size the record and the filter
        setup: the source with the `master_clock_rate` that fixes the resampler
            design and the trigger lag
        analysis: the analysis group with the measurement spec of the trigger, or
            None to reserve no tail for alignment

    Returns:
        ``(lead, tail)`` counts of samples at the source rate ``fs_sdr`` of the
        resampler design, each non-negative

    Raises:
        ValueError: if ``setup.signal_trigger`` names a measurement that `analysis`
            does not enable
    """

    from .analyze import get_trigger_from_spec

    trigger = get_trigger_from_spec(setup, analysis)
    radio = setup.radio_context(capture)
    max_trigger_lag = _get_max_trigger_lag(setup, capture, radio, trigger)
    return _get_resampler_overlaps(capture, setup, min_overlap=max_trigger_lag)


def _get_resampler_overlaps(
    capture: specs.SensorCapture, setup: specs.Source, min_overlap: int = 0
) -> tuple[int, int]:
    """return the source-rate overlap that resampling and filtering consume.

    Args:
        min_overlap: tail (in source-rate samples) reserved beyond the filter
            transient for a trigger shift

    Returns:
        ``(lead, tail)`` at the source rate: `_get_oaresample_overlaps` when the
        oaresample path resamples `capture`, otherwise `_get_resample_overlap`
    """
    design = design_resampler(capture, setup.master_clock_rate)
    if USE_OARESAMPLE and needs_resample(design, capture):
        return _get_oaresample_overlaps(capture, setup.master_clock_rate, min_overlap)
    else:
        return _get_resample_overlap(capture, setup, min_overlap)


def radio_frequency_offsets(
    capture: specs.SoapyCapture, master_clock_rate: float
) -> tuple[float, ...]:
    """return the signed frequency (Hz) from each port's RF band to its external LO.

    The value for a port is ``lo - (center_frequency - lo_offset)``. `lo` is the
    `external_lo_frequency` of the port, or 0 for None, and `lo_offset` is the
    `lo_offset` of the resampler design. The value is positive for an
    `external_lo_frequency` above ``center_frequency - lo_offset``.

    Args:
        capture: the capture with the per-port `center_frequency` and
            `external_lo_frequency`
        master_clock_rate: the master clock rate (S/s) of the source, an input of
            the resampler design

    Returns:
        one value per port, in the order of `capture.port`
    """
    lo_offset = design_resampler(capture, master_clock_rate)['lo_offset']
    return tuple(
        cast(float, c.external_lo_frequency or 0.0)
        - (cast(float, c.center_frequency) - lo_offset)
        for c in specs.captures.split_capture_ports(capture)
    )


def radio_frequencies(
    capture: specs.SoapyCapture, master_clock_rate: float
) -> tuple[float, ...]:
    """return the frequency (Hz) requested from the radio for each port of `capture`.

    Args:
        capture: the capture with the per-port `center_frequency` and
            `external_lo_frequency`
        master_clock_rate: the master clock rate (S/s) of the source, an input of
            the resampler design

    Returns:
        the magnitude of each `radio_frequency_offsets` value, in the order of
        `capture.port`
    """
    return tuple(abs(f) for f in radio_frequency_offsets(capture, master_clock_rate))


def needs_resample(
    analysis_filter: sw.ResamplerDesign, capture: specs.SensorCapture
) -> bool:
    """return whether `capture.host_resample` is set and `analysis_filter` resamples."""
    if not capture.host_resample:
        return False

    is_resample = analysis_filter['nfft'] != analysis_filter['nfft_out']
    return is_resample and capture.host_resample


# %% compute resampling parameters based on a given capture and MCR
def design_resampler(
    capture: specs.SensorCapture,
    master_clock_rate: float,
    backend_sample_rate: float | None = None,
    **kwargs: Unpack[ResamplerKws],
) -> sw.ResamplerDesign:
    """design the resampler from the source sample rate to `capture.sample_rate`.

    The source sample rate `fs_sdr` is `capture.backend_sample_rate` when that field
    is set, otherwise `backend_sample_rate`. With `capture.host_resample` False, the
    design is a pass-through at `capture.sample_rate`.

    Args:
        capture: the capture with the `sample_rate`, `analysis_bandwidth`,
            `lo_shift`, `host_resample`, and `backend_sample_rate` of the design
        master_clock_rate: the base sample rate (S/s) of the source, an integer
            multiple of `fs_sdr`; None selects `capture.backend_sample_rate`
        backend_sample_rate: the source sample rate (S/s); None selects
            `master_clock_rate` for a `FileCapture`, and otherwise the rate
            selected by `striqt.waveform.fourier.design_cola_resampler`

    Returns:
        the design returned by `striqt.waveform.fourier.design_cola_resampler`

    Raises:
        ValueError: if `analysis_bandwidth` is finite and above `sample_rate`, or
            if `host_resample` is False with an `lo_shift` or with a `sample_rate`
            above `master_clock_rate`
        TypeError: if `master_clock_rate` and `capture.backend_sample_rate` are
            both None
    """
    kwargs.setdefault('bw_lo', 0.25e6)
    kwargs.setdefault('min_oversampling', 1.1)
    kwargs.setdefault('min_fft_size', MIN_OARESAMPLE_FFT_SIZE)

    if USE_OARESAMPLE:
        kwargs['min_fft_size'] = MIN_OARESAMPLE_FFT_SIZE
        kwargs.setdefault('window', OARESAMPLE_COLA_WINDOW)
    else:
        kwargs['min_fft_size'] = 256
        kwargs.setdefault('window', RESAMPLE_COLA_WINDOW)

    if str(capture.lo_shift).lower() == 'none':
        lo_shift = False
    else:
        lo_shift = capture.lo_shift

    if (
        capture.analysis_bandwidth != float('inf')
        and capture.analysis_bandwidth > capture.sample_rate
    ):
        projected = sa.specs.helpers.convert_spec_cached(capture, specs.SensorCapture)
        raise ValueError(
            f'analysis bandwidth must be smaller than sample rate in {projected}'
        )

    if master_clock_rate is not None:
        mcr = master_clock_rate
    elif capture.backend_sample_rate is not None:
        mcr = capture.backend_sample_rate
    else:
        raise TypeError(
            'must specify source.master_clock_rate or capture.backend_sample_rate'
        )

    if capture.backend_sample_rate is not None:
        fs_sdr = capture.backend_sample_rate
    elif backend_sample_rate is None and isinstance(capture, specs.FileCapture):
        # `TDMSSource` and `ZarrIQSource` require a `master_clock_rate` equal to the
        # sample rate of the file
        fs_sdr = mcr
    else:
        fs_sdr = backend_sample_rate

    if capture.host_resample:
        # use GPU DSP to resample from integer divisor of the MCR
        design = sw.fourier.design_cola_resampler(
            fs_base=mcr,
            fs_target=capture.sample_rate,
            bw=capture.analysis_bandwidth,
            shift=lo_shift,
            fs_sdr=fs_sdr,
            **kwargs,
        )

        if 'window' in kwargs:
            design['window'] = kwargs['window']

        return design

    elif lo_shift:
        raise ValueError('lo_shift requires host_resample=True')
    elif mcr < capture.sample_rate:
        raise ValueError('upsampling requires host_resample=True')
    else:
        # use the SDR firmware to implement the desired sample rate
        return sw.fourier.design_cola_resampler(
            fs_base=capture.sample_rate,
            fs_target=capture.sample_rate,
            bw=capture.analysis_bandwidth,
            shift=False,
        )


def validate_fir_band(capture: specs.SensorCapture) -> None:
    """raise unless the analysis FIR of `capture` has a positive passband below Nyquist.

    The transition band is `FIR_TRANSITION_BW` (Hz) wide and centered on
    ``analysis_bandwidth / 2``. The band must lie strictly inside
    ``(0, sample_rate / 2)``.

    Raises:
        ValueError: if the passband below the transition band is empty, or if the
            transition band reaches ``sample_rate / 2``
    """
    bw = capture.analysis_bandwidth
    fs = capture.sample_rate
    transition = sw.units.format_quantity(FIR_TRANSITION_BW, 'Hz')
    bw_text = sw.units.format_quantity(bw, 'Hz')

    if not bw / 2 - FIR_TRANSITION_BW / 2 > 0:
        raise ValueError(
            f'analysis_bandwidth {bw_text} leaves no passband below the '
            f'{transition} FIR transition band'
        )
    if not bw / 2 + FIR_TRANSITION_BW / 2 < fs / 2:
        raise ValueError(
            f'analysis_bandwidth {bw_text} leaves no room for the {transition} FIR '
            f'transition band below the {sw.units.format_quantity(fs, "S/s")} '
            'sample_rate'
        )


def validate_oaresample_shift(design: sw.ResamplerDesign) -> None:
    """raise unless `striqt.waveform.oaresample` accepts the ``lo_offset`` of `design`.

    A zero ``lo_offset`` is accepted.

    Raises:
        ValueError: if ``lo_offset`` is nonzero while upsampling, is not a multiple
            of the FFT bin spacing ``fs_sdr / nfft`` (Hz) of the resampler, or shifts
            the output passband outside the source bandwidth
    """
    shift = design['lo_offset']
    nfft = design['nfft']
    nfft_out = design['nfft_out']
    bin_size = design['fs_sdr'] / nfft

    if shift == 0:
        return
    if nfft < nfft_out:
        raise ValueError('lo_shift is only supported when downsampling')
    shift_text = sw.units.format_quantity(shift, 'Hz')
    if not sw.isroundmod(shift, bin_size):
        raise ValueError(
            f'the LO offset {shift_text} is not a multiple of the '
            f'{sw.units.format_quantity(bin_size, "Hz")} resampler bin'
        )

    edge_low = nfft // 2 - nfft_out // 2 + round(shift / bin_size)
    if edge_low < 0 or edge_low + nfft_out > nfft:
        raise ValueError(
            f'the LO offset {shift_text} shifts the passband outside the source '
            'bandwidth'
        )


def _apply_trigger_shifts(x: Array, shifts: Array, size_out: int) -> Array:
    if x.shape[1] < shifts.max() + size_out:
        raise ValueError('waveform is too short to align')

    if shifts.shape[0] == 1 or len(set(shifts.tolist())) == 1:
        # one shared offset selects a view instead of a copy
        return x[:, shifts[0] : shifts[0] + size_out]

    else:
        xp = sw.array_namespace(x)
        out = xp.empty((x.shape[0], size_out), dtype=x.dtype)
        for i in range(x.shape[0]):
            out[i, :] = x[i, shifts[i] : shifts[i] + size_out]
        return out


def _apply_conj(
    x: Array, do_conj: tuple[bool | None, ...], overwrite_x: bool = False
) -> Array:
    assert isinstance(do_conj, tuple)
    xp = sw.array_namespace(x)

    if not any(do_conj):
        return x
    if len(do_conj) != x.shape[-2]:
        raise ValueError(
            'conjugate size mismatch in internal API: this should never happen'
        )
    if not overwrite_x:
        x = x.copy()

    for port, port_conj in enumerate(do_conj):
        if port_conj:
            sub = x[..., port, :]
            xp.conj(sub, out=sub)

    return x


def _scale_only(
    iq: specs.AcquiredIQ, overwrite_x: bool, min_overlap: int, axis: int
) -> tuple[Array, int | None]:
    x = iq.x
    xp = sw.array_namespace(x)
    source_spec = iq.source_spec
    capture = _sensor_capture(iq)

    vscale = iq.voltage_scale
    if not isinstance(iq.voltage_scale, (int, float)):
        if iq.voltage_scale.ndim == 1:
            vscale = iq.voltage_scale[:, None]
    elif iq.voltage_scale == 1:
        vscale = None

    if vscale is not None:
        x = xp.multiply(x, vscale, out=x if overwrite_x else None)
    overlap = _get_resample_overlap(capture, source_spec, min_overlap)[0]

    return x, overlap


def _resample(
    iq: specs.AcquiredIQ, overwrite_x: bool, min_overlap: int, axis: int
) -> tuple[Array, int | None]:
    """return `iq.x` resampled to `capture.sample_rate`, with the lead pad.

    The resampled waveform is shifted in frequency by the `lo_offset` of
    `iq.resampler`. `iq.x` is consumed in place when `overwrite_x` is set.

    Returns:
        the resampled waveform and the lead pad of that waveform (in output samples)

    Raises:
        ValueError: if `iq.x` does not resample to a whole number of output samples,
            or the `lo_offset` of `iq.resampler` is not a whole number of DFT bins
            of `iq.x` at the source sample rate
    """
    x = iq.x
    source_spec = iq.source_spec
    fs = iq.resampler['fs_sdr']
    lo_offset = iq.resampler['lo_offset']
    capture = _sensor_capture(iq)

    if not sw.isroundmod(x.shape[1] * capture.sample_rate, fs):
        raise ValueError(
            f'{x.shape[1]} samples at {fs} S/s do not resample to a whole number '
            f'of samples at {capture.sample_rate} S/s'
        )
    if not sw.isroundmod(lo_offset * x.shape[axis], fs):
        raise ValueError(
            f'the lo_shift offset {sw.units.format_quantity(lo_offset, "Hz")} is not a '
            f'whole number of bins of the {x.shape[axis]}-sample record at '
            f'{sw.units.format_quantity(fs, "S/s")}'
        )
    ny = round(x.shape[1] * capture.sample_rate / fs)
    shift = round(lo_offset * x.shape[axis] / fs)
    padx = _get_resample_overlap(capture, source_spec, min_overlap)[0]
    pady = round(padx * capture.sample_rate / fs)
    scale = 1 if iq.voltage_scale is None else iq.voltage_scale
    y = sw.resample(x, ny, overwrite_x=overwrite_x, axis=axis, scale=scale, shift=shift)

    return y, pady


def _oaresample(
    iq: specs.AcquiredIQ, overwrite_x: bool, min_overlap: int, axis: int
) -> tuple[Array, int | None]:
    """return `iq.x` resampled in one STFT pass and the lead pad in output samples.

    The returned waveform begins with the lead pad and ends with the resampled tail
    pad, at `capture.sample_rate`. The waveform is low-passed to `analysis_bandwidth`
    when finite and shifted by the `lo_offset` of the resampler design. Under
    `overwrite_x`, `iq.x` is consumed in place. The returned waveform is then a view
    of the buffer of `iq.x` when the design downsamples and `iq.x` is C-contiguous.

    Raises:
        ValueError: if the acquisition is shorter than the capture plus the pads of
            `_get_oaresample_overlaps` for `min_overlap`
    """
    x = iq.x
    source_spec = iq.source_spec
    design = iq.resampler
    fs = design['fs_sdr']
    capture = _sensor_capture(iq)

    lead, tail = _get_oaresample_overlaps(
        capture, source_spec.master_clock_rate, min_overlap
    )
    size_in = lead + source_record_size(capture, design) + tail
    if x.shape[axis] < size_in:
        raise ValueError(
            f'{x.shape[axis]} samples at {fs} S/s are fewer than the {size_in} needed '
            f'to resample {capture.duration} s with ({lead}, {tail}) overlaps'
        )

    downsamples = design['nfft_out'] <= design['nfft']
    reuse_buffer = overwrite_x and downsamples and bool(x.flags.c_contiguous)
    y = sw.oaresample(
        x,
        up=design['nfft_out'],
        down=design['nfft'],
        fs=fs,
        window=design['window'],
        overwrite_x=overwrite_x,
        axis=axis,
        frequency_shift=design['lo_offset'],
        filter_bandwidth=capture.analysis_bandwidth,
        transition_bandwidth=FIR_TRANSITION_BW,
        scale=1 if iq.voltage_scale is None else iq.voltage_scale,
        out=x if reuse_buffer else None,
    )

    return y, round(lead * design['nfft_out'] / design['nfft'])


def _get_filter_overlap(capture: specs.SensorCapture) -> int:
    """return the output-rate sample count of the analysis FIR transient at each end.

    The count is 0 when `analysis_bandwidth` is infinite.
    """
    if isfinite(capture.analysis_bandwidth):
        return FILTER_SIZE // 2 + 1
    else:
        return 0


def _get_max_trigger_lag(
    setup: specs.Source,
    capture: specs.SensorCapture,
    radio: sa.specs.RadioContext,
    trigger: sa.Trigger | None = None,
) -> int:
    if trigger is None:
        return 0

    max_lag = trigger.max_lag(capture, radio)
    lag_pad = ceil(setup.master_clock_rate * max_lag)

    return lag_pad


def _get_oaresample_overlaps(
    capture: specs.SensorCapture, master_clock_rate: float, min_overlap: int = 0
) -> tuple[int, int]:
    """return the (lead, tail) pads, in source samples, required by `_oaresample`.

    Each pad covers one STFT overlap: the span at either end of the `sw.oaresample`
    output reached by fewer than the full count of COLA windows. No pad is reserved
    for a filter transient. The lead is a whole number of output samples after
    resampling. The tail includes `min_overlap` source samples for the trigger lag,
    plus the samples that make the padded acquisition a whole number of STFT hops.
    """
    design = design_resampler(capture, master_clock_rate)
    nfft = design['nfft']
    nfft_out = design['nfft_out']

    # only the COLA overlap fraction is read from design_oafilter. The array_size
    # argument sets only the zero pad, so nfft is passed in place of the record size
    overlap_scale = sw.fourier.design_oafilter(
        nfft, window=design['window'], nfft_out=nfft_out, nfft=nfft, extend=True
    )[2]
    noverlap = round(nfft * overlap_scale)
    hop = nfft - noverlap

    # resampling by nfft_out / nfft maps only multiples of lead_step onto whole output
    # samples
    lead_step = nfft // gcd(nfft, nfft_out)
    lead = sw.util.ceildiv(noverlap, lead_step) * lead_step

    tail = noverlap + min_overlap
    tail += (nfft - (lead + source_record_size(capture, design) + tail)) % hop

    return lead, tail


def source_record_size(capture: specs.SensorCapture, design: sw.ResamplerDesign) -> int:
    """return the source-rate sample count of `capture.duration` under `design`.

    The count is the output sample count ``round(duration * sample_rate)`` scaled by
    the exact ``nfft / nfft_out`` ratio of `design`, in integer arithmetic, with a
    half sample rounded up.
    """
    samples_out = round(capture.duration * capture.sample_rate)
    nfft, nfft_out = design['nfft'], design['nfft_out']
    # integer round-half-up, because the float product duration * fs_sdr falls below
    # the half sample when both factors are inexact and round() then rounds down
    return (2 * samples_out * nfft + nfft_out) // (2 * nfft_out)


def _get_resample_overlap(
    capture: specs.SensorCapture, setup: specs.Source, min_overlap: int = 0
) -> tuple[int, int]:
    """return the (lead, tail) source-rate pad around the record of `capture`.

    The padded record is a whole number of blocks, with a block count that is a fast
    FFT length for `setup.array_backend`. A block is a whole number of resampler
    FFTs. The lead is a whole number of output
    samples after resampling. The FIR transient is counted at `capture.sample_rate`
    and converted to source-rate samples through the ``nfft / nfft_out`` ratio of
    the resampler.

    Args:
        min_overlap: tail (in source-rate samples) reserved beyond the FIR
            transient for a trigger shift

    Returns:
        ``(lead, tail)`` at the source rate, with the lead at least the converted
        transient and the tail at least the converted transient plus `min_overlap`
    """
    design = design_resampler(capture, setup.master_clock_rate)
    nfft = design['nfft']
    nfft_out = design['nfft_out']
    analysis_size = source_record_size(capture, design)

    filter_pad = sw.util.ceildiv(_get_filter_overlap(capture) * nfft, nfft_out)
    lead_min = filter_pad
    tail_min = filter_pad + min_overlap

    block_size = nfft * max(1, sw.util.ceildiv(filter_pad, nfft))
    # a lead that is a multiple of q is a whole number of output samples after
    # resampling
    q = nfft // gcd(nfft, nfft_out)

    min_blocks = sw.util.ceildiv(analysis_size + lead_min + tail_min, block_size)
    while True:
        pad_blocks = _get_next_fast_len(min_blocks, array_backend=setup.array_backend)
        pad_end = pad_blocks * block_size - analysis_size
        slack = pad_end - lead_min - tail_min

        lead = (lead_min + slack // 2) // q * q
        if lead < lead_min:
            lead = sw.util.ceildiv(lead_min, q) * q
        tail = pad_end - lead
        if tail >= tail_min:
            return (lead, tail)

        # rounding the lead up to a multiple of q leaves the tail short by less than
        # q samples, but one more block adds at least q samples
        min_blocks = pad_blocks + 1


@sa.util.lru_cache()
def _get_next_fast_len(n, array_backend: specs.types.ArrayBackend) -> int:
    if array_backend == 'cupy':
        from cupyx.scipy import fft  # type: ignore
    elif array_backend == 'numpy':
        from scipy import fft
    else:
        raise TypeError(f'invalid array_backend {array_backend}')

    size = fft.next_fast_len(n)
    assert size is not None, ValueError('failed to determine fft size')
    return size
