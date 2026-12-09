from __future__ import annotations as __

import typing
from typing import Any, Literal

import striqt.waveform as sw

from .. import register, specs
from . import shared

if typing.TYPE_CHECKING:
    from striqt.waveform.lib.typing import ArrayBackend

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
    store_compressed=False,
    tolerance=iq_waveform_tolerance,
)
def iq_waveform(x: Array, capture: specs.Capture, **kwargs: Any) -> Measurement:
    """return the IQ samples between `start_time_sec` and `stop_time_sec`.

    A None time bound selects the start or the end of the capture. A bound outside
    the capture is clamped to the capture. The first IQ sample of the output is
    the IQ sample at `start_time_sec`. The noise bandwidth of the values is the
    `analysis_bandwidth` of the capture, or `sample_rate` where `analysis_bandwidth`
    is infinite. Each real and imaginary part is rounded to a limited number of
    float32 mantissa bits when the acquisition gives the resolution of its
    converter and `resolution_margin` is not None.

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Attributes: {attrs}
          * `mantissa_bits`: the number of float32 mantissa bits kept in each real
            and imaginary part, from `resolution_margin` and the resolution of the
            acquisition; set only when the values are rounded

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
