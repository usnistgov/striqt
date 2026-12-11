from __future__ import annotations as __

import math
import typing
from typing import Any, Literal

import striqt.waveform as sw

from .. import register, specs
from . import shared

if typing.TYPE_CHECKING:
    from striqt.waveform.lib.typing import ArrayBackend

    from ..lib.dataarrays import AcquiredIQ
    from ..lib.typing import Array, Measurement


# %% iq_waveform
@typing.overload
def _get_start_stop_index(
    capture: specs.Capture, spec: specs.IQWaveform, allow_none: Literal[False]
) -> tuple[int, int]: ...


@typing.overload
def _get_start_stop_index(
    capture: specs.Capture, spec: specs.IQWaveform, allow_none: Literal[True] = ...
) -> tuple[int | None, int | None]: ...


def _get_start_stop_index(
    capture: specs.Capture,
    spec: specs.IQWaveform,
    allow_none: bool = True,
) -> tuple[int | None, int | None]:
    # numpy clips an out-of-range slice silently. Each index is clamped to the
    # capture, so `iq_index` returns the length of ``x[:, start:stop]``.
    size = round(capture.duration * capture.sample_rate)

    if spec.start_time_sec is None:
        if allow_none:
            start = None
        else:
            start = 0
    else:
        start = min(max(int(spec.start_time_sec * capture.sample_rate), 0), size)

    if spec.stop_time_sec is None:
        if allow_none:
            stop = None
        else:
            stop = size
    else:
        stop = min(max(int(spec.stop_time_sec * capture.sample_rate), 0), size)

    return start, stop


def iq_waveform_tolerance(
    capture: specs.Capture,
    spec: specs.IQWaveform,
    *,
    array_backend: ArrayBackend = 'numpy',
    input_error: float = 0.0,
) -> specs.Tolerance:
    """bound the error (in dB) of the IQ sample magnitudes.

    `input_error` is the only error term.

    Args:
        input_error: relative rms error of the IQ amplitude (linear, unitless)
        array_backend: has no effect on this bound

    Returns:
        the `specs.Tolerance` in dB over the sliced samples
    """
    start, stop = _get_start_stop_index(capture, spec, allow_none=False)
    # peak_factor takes a log, which is undefined for an empty slice
    size = max(stop - start, 1)
    return shared.level_tolerance(
        amplitude_rms=input_error,
        size=size,
        power_rtol=0.0,
        log_tol={'rtol': 0.0, 'atol': 0.0},
    )


def iq_waveform_mantissa_bits(
    spec: specs.IQWaveform, dynamic_range_dB: float
) -> int | None:
    """return the number of float32 mantissa bits kept in the `iq_waveform` output.

    The rounding SNR with `count` kept mantissa bits is at least
    ``6.02 * count + 10.79`` dB. The returned count is the smallest count with a
    rounding SNR bound that exceeds `dynamic_range_dB` by the `resolution_margin`
    (in dB) of `spec`.

    Args:
        spec: the measurement parameters; a `resolution_margin` of None selects no
            rounding
        dynamic_range_dB: the ratio (dB) of the largest sample power of the
            acquisition to the noise power in the capture bandwidth

    Returns:
        the kept mantissa bits, from 1 to 22, or None when the values are not rounded
    """
    if spec.resolution_margin is None:
        return None
    keepbits = math.ceil((dynamic_range_dB + spec.resolution_margin - 10.79) / 6.02)
    if keepbits >= 23:
        return None
    return max(keepbits, 1)


class IQWaveformHooks(register.MeasurementHooks):
    """measurement hooks with an output rounded to a limited count of float32
    mantissa bits."""

    def output(
        self,
        iq: Array | AcquiredIQ,
        spec: specs.Analysis,
        data: Array,
        attrs: dict[str, Any],
    ) -> tuple[Array, dict[str, Any]]:
        """return `data` rounded to the count of mantissa bits returned by
        `iq_waveform_mantissa_bits`.

        For a count that is not None, the returned attrs are a copy of `attrs` with
        the `mantissa_bits` key set to the count.
        `data` and `attrs` are returned unchanged when `iq` is an array, when the
        `dynamic_range_dB` of `iq` is None, or when `iq_waveform_mantissa_bits`
        returns None.

        Args:
            iq: the array or the `AcquiredIQ` passed to the measurement wrapper
            spec: the `specs.IQWaveform` of the measurement call
            data: the IQ samples returned by `iq_waveform`
            attrs: the attrs returned by `iq_waveform`
        """
        from ..lib.dataarrays import AcquiredIQ

        if not isinstance(iq, AcquiredIQ) or iq.dynamic_range_dB is None:
            return data, attrs
        keepbits = iq_waveform_mantissa_bits(
            typing.cast('specs.IQWaveform', spec), iq.dynamic_range_dB
        )
        if keepbits is None:
            return data, attrs
        return sw.round_mantissa(data, keepbits), {**attrs, 'mantissa_bits': keepbits}

    def rounds_output(self, spec: specs.Analysis) -> bool:
        """return whether the rounding of the IQ samples by `output` is enabled for
        `spec`.

        The return value is False for a `resolution_margin` of None.
        """
        return typing.cast('specs.IQWaveform', spec).resolution_margin is not None


_IQ_WAVEFORM_HOOKS = IQWaveformHooks(compressible=False)


@register.dimension
def iq_index(capture: specs.Capture, spec: specs.IQWaveform) -> int:
    """return the number of IQ samples from `start_time_sec` to `stop_time_sec`."""
    start, stop = _get_start_stop_index(capture, spec, allow_none=False)
    return max(stop - start, 0)


@register.hint_keywords(specs.IQWaveform)
@register.measurement(
    coord_factories=[iq_index],
    spec_type=specs.IQWaveform,
    dtype='complex64',
    standard_name='IQ waveform',
    long_name='IQ waveform',
    units=sw.units.AMPLITUDE,
    hooks=_IQ_WAVEFORM_HOOKS,
    tolerance=iq_waveform_tolerance,
)
def iq_waveform(x: Array, capture: specs.Capture, **kwargs: Any) -> Measurement:
    """return the IQ samples between `start_time_sec` and `stop_time_sec`.

    A None time bound selects the start or the end of the capture. A bound outside
    the capture is clamped to the capture. The first IQ sample of the output is
    the IQ sample at `start_time_sec`. The noise bandwidth of the values is the
    `analysis_bandwidth` of the capture, or `sample_rate` where `analysis_bandwidth`
    is infinite.

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Attributes: {attrs}

    Args:
    {args}
    """

    spec = specs.IQWaveform.from_dict(kwargs)

    # the noise bandwidth is omitted from the attrs because an attr is written once per
    # store and the analysis_bandwidth (or sample_rate) of the capture varies between
    # the captures of one sweep
    metadata = spec.to_dict()

    start, stop = _get_start_stop_index(capture, spec)

    return x[:, start:stop], metadata
