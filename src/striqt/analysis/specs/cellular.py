"""the measurement parameters that follow from a 5G NR subcarrier spacing."""

from __future__ import annotations as __

from fractions import Fraction
from typing import TypeVar

from . import structs

_TA = TypeVar('_TA', bound=structs.Analysis)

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


def _build(
    spec_type: type[_TA], settings: structs.SpecBase | None, base: structs.Analysis
) -> _TA | None:
    """return a `spec_type` with the field values of `settings` and `base`.

    The return value is None when `settings` is None. A field declared by both
    `settings` and `base` is set to the value in `base`.
    """
    if settings is None:
        return None
    return spec_type.from_dict({**settings.to_dict(), **base.to_dict()})


def _stft_base(
    subcarrier_spacing: float, integration_bandwidth: float
) -> structs.STFTBase:
    return structs.STFTBase(
        frequency_resolution=subcarrier_spacing / 2,
        fractional_overlap=SYMBOL_FRACTIONAL_OVERLAP,
        window_fill=SYMBOL_WINDOW_FILL,
        integration_bandwidth=integration_bandwidth,
    )


def _detector_base(
    settings: structs.CellularChannelPowerTimeSeriesSettings
    | structs.CellularChannelPowerHistogramSettings
    | None,
    subcarrier_spacing: float,
) -> structs.DetectorBase:
    period = None if settings is None else settings.detector_period
    if period is None:
        period = symbol_period(subcarrier_spacing)
    return structs.DetectorBase(detector_period=period)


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
    ssb = structs.SSBBase(subcarrier_spacing=scs)
    ssb_correlator = structs.SSBCorrelatorBase(subcarrier_spacing=scs)
    return structs.BuiltinAnalyses(
        # a resource block is 12 subcarriers (3GPP TS 38.211 §4.4.4.1)
        spectrogram=_build(
            structs.Spectrogram, settings.spectrogram, _stft_base(scs, 12 * scs)
        ),
        power_spectral_density=_build(
            structs.PowerSpectralDensity,
            settings.power_spectral_density,
            _stft_base(scs, scs),
        ),
        cellular_resource_power_histogram=_build(
            structs.CellularResourcePowerHistogram,
            settings.cellular_resource_power_histogram,
            structs.CellularResourcePowerHistogramBase(subcarrier_spacing=scs),
        ),
        cellular_5g_pss_correlation=_build(
            structs.Cellular5GNRPSSCorrelator,
            settings.cellular_5g_pss_correlation,
            ssb_correlator,
        ),
        cellular_5g_pss_sync=_build(
            structs.Cellular5GNPSSSync, settings.cellular_5g_pss_sync, ssb_correlator
        ),
        cellular_5g_ssb_spectrogram=_build(
            structs.Cellular5GNRSSBSpectrogram,
            settings.cellular_5g_ssb_spectrogram,
            ssb,
        ),
        cyclic_channel_power=_build(
            structs.CyclicChannelPower,
            settings.cyclic_channel_power,
            structs.CyclicChannelPowerBase(
                cyclic_period=FRAME_PERIOD, detector_period=symbol_period(scs)
            ),
        ),
        channel_power_time_series=_build(
            structs.ChannelPowerTimeSeries,
            settings.channel_power_time_series,
            _detector_base(settings.channel_power_time_series, scs),
        ),
        channel_power_histogram=_build(
            structs.ChannelPowerHistogram,
            settings.channel_power_histogram,
            _detector_base(settings.channel_power_histogram, scs),
        ),
        cellular_cyclic_autocorrelation=_build(
            structs.CellularCyclicAutocorrelator,
            settings.cellular_cyclic_autocorrelation,
            structs.CellularCyclicAutocorrelatorBase(subcarrier_spacings=(scs,)),
        ),
        iq_waveform=settings.iq_waveform,
    )
