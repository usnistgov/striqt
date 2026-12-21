"""tests of the measurement parameters derived from a 5G NR subcarrier spacing"""

from __future__ import annotations

import typing
from fractions import Fraction

import pytest

import striqt.analysis as sa

cellular = sa.specs.cellular

# TS 38.211 §4.3.2: 14 symbols per slot with a normal cyclic prefix, 2**mu slots per
# 1 ms subframe, so 280 symbols per 10 ms frame at 30 kHz (mu = 1)
SYMBOL_30K = Fraction(1, 28000)


# %% symbol_period


@pytest.mark.parametrize(
    'scs, period',
    [(30e3, SYMBOL_30K), (15e3, Fraction(1, 14000))],
    ids=['30kHz', '15kHz'],
)
def test_symbol_period_is_the_frame_over_its_symbol_count(scs, period):
    assert cellular.symbol_period(scs) == period


# %% symbol_stft_fields


@pytest.mark.parametrize(
    'cyclic_prefix, symbols_per_slot',
    [('normal', 14), ('extended', 12)],
    ids=['normal', 'extended'],
)
def test_symbol_stft_fields_hop_one_symbol_per_window(
    cyclic_prefix: typing.Literal['normal', 'extended'], symbols_per_slot: int
) -> None:
    # A slot at a subcarrier spacing of 30 kHz is 0.5 ms (3GPP TS 38.211 §4.3.2). A
    # DFT window at a frequency resolution of 15 kHz is 1/15000 s. The hop is
    # `window_fill` times the DFT window, so the hop equals the slot divided by the
    # number of OFDM symbols in the slot.
    fields = cellular.symbol_stft_fields(30e3, 360e3, cyclic_prefix)

    assert fields['frequency_resolution'] == 15e3
    assert fields['integration_bandwidth'] == 360e3
    assert fields['window_fill'] * Fraction(1, 15000) == Fraction(
        1, 2000 * symbols_per_slot
    )
    assert fields['fractional_overlap'] == 1 - fields['window_fill']


# %% cellular_analyses

S = sa.specs
# A DFT window at a frequency resolution of 15 kHz spans 2 subcarrier periods at a
# subcarrier spacing of 30 kHz. A hop of 15/28 of that DFT window is one OFDM symbol
# period with a normal cyclic prefix.
GRID_30K = {
    'frequency_resolution': 15e3,
    'fractional_overlap': Fraction(13, 28),
    'window_fill': Fraction(15, 28),
}
EVERY_SETTING = S.Cellular5GNRAnalysis(
    spectrogram=S.SpectrogramSettings(window='hann', time_aperture=1e-3),
    power_spectral_density=S.PowerSpectralDensitySettings(window='hann'),
    cellular_resource_power_histogram=S.CellularResourcePowerHistogramSettings(
        window='hann', power_low=-100, power_high=0, power_resolution=1
    ),
    cellular_5g_pss_correlation=S.Cellular5GNRSSBCorrelatorSettings(),
    cellular_5g_pss_sync=S.Cellular5GNRSSBSyncSettings(max_beams=4),
    cellular_5g_ssb_spectrogram=S.Cellular5GNRSSBSpectrogramSettings(),
    cyclic_channel_power=S.CyclicChannelPowerSettings(),
    channel_power_time_series=S.CellularChannelPowerTimeSeriesSettings(),
    channel_power_histogram=S.CellularChannelPowerHistogramSettings(
        power_low=-100, power_high=0, power_resolution=1, detector_period=1e-3
    ),
    cellular_cyclic_autocorrelation=S.CellularCyclicAutocorrelatorSettings(),
    iq_waveform=S.IQWaveform(stop_time_sec=1e-3),
)
SSB = {'subcarrier_spacing': 30e3}
# A resource block is 12 subcarriers (TS 38.211 §4.4.4.1). A radio frame is 10 ms
# (TS 38.211 §4.3.1).
FILLED = {
    'spectrogram': {**GRID_30K, 'integration_bandwidth': 360e3},
    'power_spectral_density': {**GRID_30K, 'integration_bandwidth': 30e3},
    'cellular_resource_power_histogram': {'subcarrier_spacing': 30e3},
    'cellular_5g_pss_correlation': SSB,
    'cellular_5g_pss_sync': SSB,
    'cellular_5g_ssb_spectrogram': SSB,
    'cyclic_channel_power': {'cyclic_period': 10e-3, 'detector_period': SYMBOL_30K},
    'channel_power_time_series': {'detector_period': SYMBOL_30K},
    'channel_power_histogram': {'detector_period': Fraction(1, 1000)},
    'cellular_cyclic_autocorrelation': {'subcarrier_spacings': (30e3,)},
    'iq_waveform': {},
}


@pytest.mark.parametrize('name', list(FILLED))
def test_cellular_analyses_fills_the_spacing_fields_of_the_settings(name):
    analyses = cellular.cellular_analyses(EVERY_SETTING, 30e3)
    spec = getattr(analyses, name)
    settings = getattr(EVERY_SETTING, name)

    assert {k: getattr(spec, k) for k in FILLED[name]} == FILLED[name]
    kept = set(sa.specs.helpers.field_names(settings)) - set(FILLED[name])
    assert {k: getattr(spec, k) for k in kept} == {
        k: getattr(settings, k) for k in kept
    }


def test_cellular_analyses_enables_only_the_measurements_with_settings():
    settings = S.Cellular5GNRAnalysis(iq_waveform=S.IQWaveform())
    analyses = cellular.cellular_analyses(settings, 30e3)
    assert analyses == S.BuiltinAnalyses(iq_waveform=S.IQWaveform())


def test_cellular_analyses_is_a_valid_group():
    analyses = cellular.cellular_analyses(EVERY_SETTING, 30e3)
    assert S.BuiltinAnalyses.from_dict(analyses.to_dict()) == analyses


def test_cellular_analyses_leaves_the_channel_parameters_to_the_context() -> None:
    analyses = cellular.cellular_analyses(EVERY_SETTING, 30e3)
    channel = set(sa.specs.helpers.field_names(S.CellularContext)) - set(
        sa.specs.helpers.field_names(S.RadioContext)
    )
    channel.remove('subcarrier_spacing')

    for name in FILLED:
        fields = set(sa.specs.helpers.field_names(getattr(analyses, name)))
        assert not channel & fields, name


# %% the settings parts


def _optional_inner(field: sa.specs.helpers.SpecField) -> type:
    (inner,) = set(typing.get_args(field.type)) - {type(None)}
    return inner


MEASUREMENT_TYPES = {
    f.name: _optional_inner(f)
    for f in sa.specs.helpers.spec_fields(sa.specs.BuiltinAnalyses)
}
SETTINGS_TYPES = {
    f.name: _optional_inner(f)
    for f in sa.specs.helpers.spec_fields(sa.specs.Cellular5GNRAnalysis)
}
# the settings fields that are Optional where the measurement field is required
WIDENED = {
    'channel_power_time_series': {'detector_period'},
    'channel_power_histogram': {'detector_period'},
}


@pytest.mark.parametrize('name', list(SETTINGS_TYPES))
def test_cellular_settings_fields_are_those_of_the_measurement(name):
    spec_fields = {
        f.name: f for f in sa.specs.helpers.spec_fields(MEASUREMENT_TYPES[name])
    }
    settings = {f.name: f for f in sa.specs.helpers.spec_fields(SETTINGS_TYPES[name])}

    assert set(settings) <= set(spec_fields)
    for key, field in settings.items():
        ref = spec_fields[key]
        if key in WIDENED.get(name, ()):
            assert field.default is None
            assert set(typing.get_args(field.type)) == {ref.type, type(None)}
        else:
            assert (field.type, field.default) == (ref.type, ref.default)
