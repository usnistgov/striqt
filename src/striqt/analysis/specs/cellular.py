"""the measurement parameters that follow from a 5G NR subcarrier spacing."""

from __future__ import annotations as __

from collections.abc import Callable
from fractions import Fraction
from typing import Any

from . import structs

# the OFDM symbol grid of a normal cyclic prefix slot has 14 symbols per slot. At SCS/2
# resolution the STFT windows overlap by 13/28 and the weighting fills 15/28 of each
# window, so one hop is one symbol with its cyclic prefix
SYMBOL_FRACTIONAL_OVERLAP = Fraction(13, 28)
SYMBOL_WINDOW_FILL = Fraction(15, 28)
FRAME_PERIOD = 10e-3
SYMBOLS_PER_SLOT = 14


def symbol_period(subcarrier_spacing: float) -> Fraction:
    """return the duration (in s) of one OFDM symbol at `subcarrier_spacing` (Hz).

    The duration is the slot period divided by the 14 symbols of a normal cyclic prefix
    slot (3GPP TS 38.211 §4.3.2).
    """
    slots_per_frame = round(10 * subcarrier_spacing / 15e3)
    return Fraction(1, 100 * slots_per_frame * SYMBOLS_PER_SLOT)


def _resource_block(scs: float) -> float:
    return 12 * scs


def _same(scs: float) -> float:
    return scs


def _half(scs: float) -> float:
    return scs / 2


def _frame(scs: float) -> float:
    return FRAME_PERIOD


def _spacings(scs: float) -> tuple[float, ...]:
    return (scs,)


# the spectrogram parameters that place the bins on the OFDM symbol grid
_GRID: dict[str, Callable[[float], Any]] = {
    'frequency_resolution': _half,
    'fractional_overlap': lambda scs: SYMBOL_FRACTIONAL_OVERLAP,
    'window_fill': lambda scs: SYMBOL_WINDOW_FILL,
}

# `FIXED[name]` maps each parameter of the measurement `name` that is set from the
# subcarrier spacing to the function that computes the value. A resource block is 12
# subcarriers (3GPP TS 38.211 §4.4.4.1).
FIXED: dict[str, dict[str, Callable[[float], Any]]] = {
    'spectrogram': {**_GRID, 'integration_bandwidth': _resource_block},
    'power_spectral_density': {**_GRID, 'integration_bandwidth': _same},
    'cellular_resource_power_histogram': {'subcarrier_spacing': _same},
    'cellular_5g_pss_correlation': {'subcarrier_spacing': _same},
    'cellular_5g_pss_sync': {'subcarrier_spacing': _same},
    'cellular_5g_ssb_spectrogram': {'subcarrier_spacing': _same},
    'cyclic_channel_power': {'cyclic_period': _frame, 'detector_period': symbol_period},
    'cellular_cyclic_autocorrelation': {'subcarrier_spacings': _spacings},
}

# `DEFAULTED[name]` maps each Optional settings field of the measurement `name` to a
# function of the subcarrier spacing. `cellular_parameters` calls the function when
# the value of the field is None.
DEFAULTED: dict[str, dict[str, Callable[[float], Any]]] = {
    'channel_power_time_series': {'detector_period': symbol_period},
    'channel_power_histogram': {'detector_period': symbol_period},
}


def cellular_parameters(
    analysis: structs.Cellular5GNRAnalysis, subcarrier_spacing: float
) -> dict[str, dict[str, Any]]:
    """return the measurement parameters of `analysis` at `subcarrier_spacing`.

    The parameters of a measurement are the fields of the `analysis` entry with the
    parameters derived from `subcarrier_spacing` added. A measurement parameter
    absent from both keeps the default of the measurement spec.

    Args:
        analysis: the settings of each enabled measurement
        subcarrier_spacing: the subcarrier spacing (Hz) of the channel

    Returns:
        a dict of keyword dicts, keyed by the name of each enabled measurement
    """
    result: dict[str, dict[str, Any]] = {}
    for name in type(analysis).__struct_fields__:
        settings = getattr(analysis, name)
        if settings is None:
            continue
        kws = settings.to_dict()
        for key, fn in DEFAULTED.get(name, {}).items():
            if kws[key] is None:
                kws[key] = fn(subcarrier_spacing)
        kws.update({
            key: fn(subcarrier_spacing) for key, fn in FIXED.get(name, {}).items()
        })
        result[name] = kws
    return result
