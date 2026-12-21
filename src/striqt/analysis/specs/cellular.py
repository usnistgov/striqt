"""the measurement parameters that follow from a 5G NR subcarrier spacing."""

from __future__ import annotations as __

from fractions import Fraction
from typing import Any, Literal

from striqt.waveform.lib import util

from . import structs

# the OFDM symbol grid of a normal cyclic prefix slot has 14 symbols per slot. At SCS/2
# resolution the STFT windows overlap by 13/28 and the weighting fills 15/28 of each
# window, so one hop is one symbol with its cyclic prefix
SYMBOL_FRACTIONAL_OVERLAP = Fraction(13, 28)
SYMBOL_WINDOW_FILL = Fraction(15, 28)
# an extended cyclic prefix slot has 12 symbols (3GPP TS 38.211 §4.3.2)
EXTENDED_SYMBOL_FRACTIONAL_OVERLAP = Fraction(3, 8)
EXTENDED_SYMBOL_WINDOW_FILL = Fraction(5, 8)
FRAME_PERIOD = 10e-3
SYMBOLS_PER_SLOT = 14


def symbol_period(subcarrier_spacing: float) -> Fraction:
    """return the duration (in s) of one OFDM symbol at `subcarrier_spacing` (Hz).

    The duration is the slot period divided by the 14 symbols of a normal cyclic prefix
    slot (3GPP TS 38.211 §4.3.2).
    """
    slots_per_frame = round(10 * subcarrier_spacing / 15e3)
    return Fraction(1, 100 * slots_per_frame * SYMBOLS_PER_SLOT)


def symbol_stft_fields(
    subcarrier_spacing: float,
    integration_bandwidth: float,
    cyclic_prefix: Literal['normal', 'extended'] = 'normal',
) -> dict[str, Any]:
    """return the `Spectrogram` fields of an STFT with one hop per OFDM symbol.

    Args:
        subcarrier_spacing: the subcarrier spacing (Hz) of the channel
        integration_bandwidth: the bandwidth (Hz) of each output frequency bin
        cyclic_prefix: ``'normal'`` selects the 14-symbol slot and ``'extended'`` the
            12-symbol slot

    Returns:
        a dict with the keys ``'frequency_resolution'`` (Hz, half of
        `subcarrier_spacing`), ``'fractional_overlap'``, ``'window_fill'``, and
        ``'integration_bandwidth'`` (Hz)
    """
    if cyclic_prefix == 'normal':
        fractional_overlap = SYMBOL_FRACTIONAL_OVERLAP
        window_fill = SYMBOL_WINDOW_FILL
    else:
        fractional_overlap = EXTENDED_SYMBOL_FRACTIONAL_OVERLAP
        window_fill = EXTENDED_SYMBOL_WINDOW_FILL
    return {
        'frequency_resolution': subcarrier_spacing / 2,
        'fractional_overlap': fractional_overlap,
        'window_fill': window_fill,
        'integration_bandwidth': integration_bandwidth,
    }


@util.lru_cache()
def _spectrogram(
    spec: structs.CellularSpectrogram, subcarrier_spacing: float
) -> structs.Spectrogram:
    # a resource block is 12 subcarriers (3GPP TS 38.211 §4.4.4.1)
    fields = symbol_stft_fields(subcarrier_spacing, 12 * subcarrier_spacing)
    return structs.Spectrogram.from_spec(spec, **fields)


def convert_spectrogram(
    spec: structs.CellularSpectrogram, radio: structs.CellularContext
) -> structs.Spectrogram:
    """return the `Spectrogram` spec built from `spec` at `radio.subcarrier_spacing`.

    Returns:
        a `Spectrogram` with the field values in `spec` and the `STFTBase` field
        values that `symbol_stft_fields` returns for frequency bins 12 subcarriers
        wide
    """
    return _spectrogram(spec, radio.subcarrier_spacing)


@util.lru_cache()
def _power_spectral_density(
    spec: structs.CellularPowerSpectralDensity, subcarrier_spacing: float
) -> structs.PowerSpectralDensity:
    fields = symbol_stft_fields(subcarrier_spacing, subcarrier_spacing)
    return structs.PowerSpectralDensity.from_spec(spec, **fields)


def convert_power_spectral_density(
    spec: structs.CellularPowerSpectralDensity, radio: structs.CellularContext
) -> structs.PowerSpectralDensity:
    """return the `PowerSpectralDensity` spec built from `spec` at `radio.subcarrier_spacing`.

    Returns:
        a `PowerSpectralDensity` with the field values in `spec` and the `STFTBase`
        field values that `symbol_stft_fields` returns for frequency bins one
        subcarrier wide
    """
    return _power_spectral_density(spec, radio.subcarrier_spacing)


@util.lru_cache()
def _cyclic_channel_power(
    spec: structs.CellularCyclicChannelPower, subcarrier_spacing: float
) -> structs.CyclicChannelPower:
    return structs.CyclicChannelPower.from_spec(
        spec,
        cyclic_period=FRAME_PERIOD,
        detector_period=symbol_period(subcarrier_spacing),
    )


def convert_cyclic_channel_power(
    spec: structs.CellularCyclicChannelPower, radio: structs.CellularContext
) -> structs.CyclicChannelPower:
    """return the `CyclicChannelPower` spec built from `spec` at `radio.subcarrier_spacing`.

    Returns:
        a `CyclicChannelPower` with the field values in `spec`, a `detector_period`
        of one OFDM symbol period, and a `cyclic_period` of one 10 ms radio frame
    """
    return _cyclic_channel_power(spec, radio.subcarrier_spacing)


def _detector_period(
    spec: structs.CellularChannelPowerTimeSeries
    | structs.CellularChannelPowerHistogram,
    subcarrier_spacing: float,
) -> float | Fraction:
    if spec.detector_period is None:
        return symbol_period(subcarrier_spacing)
    return spec.detector_period


@util.lru_cache()
def _channel_power_time_series(
    spec: structs.CellularChannelPowerTimeSeries, subcarrier_spacing: float
) -> structs.ChannelPowerTimeSeries:
    return structs.ChannelPowerTimeSeries.from_spec(
        spec, detector_period=_detector_period(spec, subcarrier_spacing)
    )


def convert_channel_power_time_series(
    spec: structs.CellularChannelPowerTimeSeries, radio: structs.CellularContext
) -> structs.ChannelPowerTimeSeries:
    """return the `ChannelPowerTimeSeries` spec built from `spec` at `radio.subcarrier_spacing`.

    Returns:
        a `ChannelPowerTimeSeries` with the field values in `spec`; a
        `detector_period` of None in `spec` selects one OFDM symbol period
    """
    return _channel_power_time_series(spec, radio.subcarrier_spacing)


@util.lru_cache()
def _channel_power_histogram(
    spec: structs.CellularChannelPowerHistogram, subcarrier_spacing: float
) -> structs.ChannelPowerHistogram:
    return structs.ChannelPowerHistogram.from_spec(
        spec, detector_period=_detector_period(spec, subcarrier_spacing)
    )


def convert_channel_power_histogram(
    spec: structs.CellularChannelPowerHistogram, radio: structs.CellularContext
) -> structs.ChannelPowerHistogram:
    """return the `ChannelPowerHistogram` spec built from `spec` at `radio.subcarrier_spacing`.

    Returns:
        a `ChannelPowerHistogram` with the field values in `spec`; a
        `detector_period` of None in `spec` selects one OFDM symbol period
    """
    return _channel_power_histogram(spec, radio.subcarrier_spacing)
