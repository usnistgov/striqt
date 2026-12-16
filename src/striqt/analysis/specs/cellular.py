"""the measurement parameters that follow from a 5G NR subcarrier spacing."""

from __future__ import annotations as __

from fractions import Fraction
from typing import Any, Literal, TypeVar

from . import structs

_TA = TypeVar('_TA', bound=structs.Analysis)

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


def _build(
    spec_type: type[_TA], settings: structs.SpecBase | None, **derived: Any
) -> _TA | None:
    """return a `spec_type` with the field values of `settings` and `derived`.

    The return value is None when `settings` is None. A field in both `settings` and
    `derived` is set to the value in `derived`.
    """
    if settings is None:
        return None
    return spec_type.from_spec(settings, **derived)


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


def _detector_period(
    settings: structs.CellularChannelPowerTimeSeriesSettings
    | structs.CellularChannelPowerHistogramSettings
    | None,
    subcarrier_spacing: float,
) -> float | Fraction:
    if settings is None or settings.detector_period is None:
        return symbol_period(subcarrier_spacing)
    return settings.detector_period


def cellular_analyses(
    settings: structs.Cellular5GNRAnalysis,
    subcarrier_spacing: float,
) -> structs.BuiltinAnalyses:
    """return the measurement specs built from `settings` for one 5G NR channel.

    The STFT of `spectrogram` and `power_spectral_density` has a frequency resolution of half the
    subcarrier spacing and a hop of one OFDM symbol. The cyclic period of
    `cyclic_channel_power` is one 10 ms radio frame.

    Args:
        settings: the settings part of each measurement spec to build; an entry of
            None disables the measurement
        subcarrier_spacing: the subcarrier spacing (Hz) of the channel

    Returns:
        a `BuiltinAnalyses` with one spec for each enabled entry of `settings`
    """
    scs = subcarrier_spacing
    return structs.BuiltinAnalyses(
        # a resource block is 12 subcarriers (3GPP TS 38.211 §4.4.4.1)
        spectrogram=_build(
            structs.Spectrogram,
            settings.spectrogram,
            **symbol_stft_fields(scs, 12 * scs),
        ),
        power_spectral_density=_build(
            structs.PowerSpectralDensity,
            settings.power_spectral_density,
            **symbol_stft_fields(scs, scs),
        ),
        cellular_resource_power_histogram=_build(
            structs.CellularResourcePowerHistogram,
            settings.cellular_resource_power_histogram,
            subcarrier_spacing=scs,
        ),
        cellular_5g_pss_correlation=_build(
            structs.Cellular5GNRPSSCorrelator,
            settings.cellular_5g_pss_correlation,
            subcarrier_spacing=scs,
        ),
        cellular_5g_pss_sync=_build(
            structs.Cellular5GNPSSSync,
            settings.cellular_5g_pss_sync,
            subcarrier_spacing=scs,
        ),
        cellular_5g_ssb_spectrogram=_build(
            structs.Cellular5GNRSSBSpectrogram,
            settings.cellular_5g_ssb_spectrogram,
            subcarrier_spacing=scs,
        ),
        cyclic_channel_power=_build(
            structs.CyclicChannelPower,
            settings.cyclic_channel_power,
            cyclic_period=FRAME_PERIOD,
            detector_period=symbol_period(scs),
        ),
        channel_power_time_series=_build(
            structs.ChannelPowerTimeSeries,
            settings.channel_power_time_series,
            detector_period=_detector_period(settings.channel_power_time_series, scs),
        ),
        channel_power_histogram=_build(
            structs.ChannelPowerHistogram,
            settings.channel_power_histogram,
            detector_period=_detector_period(settings.channel_power_histogram, scs),
        ),
        cellular_cyclic_autocorrelation=_build(
            structs.CellularCyclicAutocorrelator,
            settings.cellular_cyclic_autocorrelation,
            subcarrier_spacings=(scs,),
        ),
        iq_waveform=settings.iq_waveform,
    )
