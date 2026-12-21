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


# %% the convert functions of the remapped measurement specs

S = sa.specs
SYMBOL_15K = Fraction(1, 14000)
# A DFT window at a frequency resolution of half the subcarrier spacing spans 2
# subcarrier periods. A hop of 15/28 of that DFT window is one OFDM symbol period with
# a normal cyclic prefix.
SYMBOL_GRID = {
    'fractional_overlap': Fraction(13, 28),
    'window_fill': Fraction(15, 28),
}
BINS = {'power_low': -100, 'power_high': 0, 'power_resolution': 1}
# a row is (convert function, cellular spec, the type of the return value, the fields
# set from the subcarrier spacing at 15 kHz and at 30 kHz). A resource block is 12
# subcarriers (TS 38.211 §4.4.4.1). A radio frame is 10 ms (TS 38.211 §4.3.1).
CONVERTED = {
    'spectrogram': (
        cellular.convert_spectrogram,
        S.CellularSpectrogram(window='hann', time_aperture=1e-3),
        S.Spectrogram,
        {
            15e3: {
                **SYMBOL_GRID,
                'frequency_resolution': 7.5e3,
                'integration_bandwidth': 180e3,
            },
            30e3: {
                **SYMBOL_GRID,
                'frequency_resolution': 15e3,
                'integration_bandwidth': 360e3,
            },
        },
    ),
    'power_spectral_density': (
        cellular.convert_power_spectral_density,
        S.CellularPowerSpectralDensity(window='hann', time_statistic=('max',)),
        S.PowerSpectralDensity,
        {
            15e3: {
                **SYMBOL_GRID,
                'frequency_resolution': 7.5e3,
                'integration_bandwidth': 15e3,
            },
            30e3: {
                **SYMBOL_GRID,
                'frequency_resolution': 15e3,
                'integration_bandwidth': 30e3,
            },
        },
    ),
    'cyclic_channel_power': (
        cellular.convert_cyclic_channel_power,
        S.CellularCyclicChannelPower(cyclic_statistics=('mean',)),
        S.CyclicChannelPower,
        {
            15e3: {'cyclic_period': 10e-3, 'detector_period': SYMBOL_15K},
            30e3: {'cyclic_period': 10e-3, 'detector_period': SYMBOL_30K},
        },
    ),
    'channel_power_time_series': (
        cellular.convert_channel_power_time_series,
        S.CellularChannelPowerTimeSeries(power_detectors=('rms',)),
        S.ChannelPowerTimeSeries,
        {15e3: {'detector_period': SYMBOL_15K}, 30e3: {'detector_period': SYMBOL_30K}},
    ),
    'channel_power_time_series_with_a_detector_period': (
        cellular.convert_channel_power_time_series,
        S.CellularChannelPowerTimeSeries(detector_period=1e-3),
        S.ChannelPowerTimeSeries,
        {
            15e3: {'detector_period': Fraction(1, 1000)},
            30e3: {'detector_period': Fraction(1, 1000)},
        },
    ),
    'channel_power_histogram': (
        cellular.convert_channel_power_histogram,
        S.CellularChannelPowerHistogram(**BINS),
        S.ChannelPowerHistogram,
        {15e3: {'detector_period': SYMBOL_15K}, 30e3: {'detector_period': SYMBOL_30K}},
    ),
    'channel_power_histogram_with_a_detector_period': (
        cellular.convert_channel_power_histogram,
        S.CellularChannelPowerHistogram(detector_period=1e-3, **BINS),
        S.ChannelPowerHistogram,
        {
            15e3: {'detector_period': Fraction(1, 1000)},
            30e3: {'detector_period': Fraction(1, 1000)},
        },
    ),
}


@pytest.mark.parametrize('scs', [15e3, 30e3], ids=['15kHz', '30kHz'])
@pytest.mark.parametrize('case', list(CONVERTED))
def test_convert_sets_the_fields_that_follow_from_the_spacing_of_the_context(
    case: str, scs: float
) -> None:
    convert, spec, converted_type, derived = CONVERTED[case]

    converted = convert(spec, S.CellularContext(subcarrier_spacing=scs))

    assert type(converted) is converted_type
    assert {k: getattr(converted, k) for k in derived[scs]} == derived[scs]
    kept = set(sa.specs.helpers.field_names(spec)) - set(derived[scs])
    assert {k: getattr(converted, k) for k in kept} == {
        k: getattr(spec, k) for k in kept
    }


# %% Cellular5GNRAnalysis


def _optional_inner(field: sa.specs.helpers.SpecField) -> type:
    (inner,) = set(typing.get_args(field.type)) - {type(None)}
    return inner


MEASUREMENT_TYPES = {
    f.name: _optional_inner(f)
    for f in sa.specs.helpers.spec_fields(sa.specs.BuiltinAnalyses)
}
CELLULAR_TYPES = {
    f.name: _optional_inner(f)
    for f in sa.specs.helpers.spec_fields(sa.specs.Cellular5GNRAnalysis)
}
# the cellular spec fields that are Optional where the measurement field is required
WIDENED = {
    'channel_power_time_series': {'detector_period'},
    'channel_power_histogram': {'detector_period'},
}


@pytest.mark.parametrize('name', list(CELLULAR_TYPES))
def test_cellular_spec_fields_are_those_of_the_measurement(name: str) -> None:
    spec_fields = {
        f.name: f for f in sa.specs.helpers.spec_fields(MEASUREMENT_TYPES[name])
    }
    cellular_fields = {
        f.name: f for f in sa.specs.helpers.spec_fields(CELLULAR_TYPES[name])
    }

    assert set(cellular_fields) <= set(spec_fields)
    for key, field in cellular_fields.items():
        ref = spec_fields[key]
        if key in WIDENED.get(name, ()):
            assert field.default is None
            assert set(typing.get_args(field.type)) == {ref.type, type(None)}
        else:
            assert (field.type, field.default) == (ref.type, ref.default)


@pytest.mark.parametrize('name', list(CELLULAR_TYPES))
def test_cellular_specs_leave_the_channel_parameters_to_the_context(name: str) -> None:
    channel = set(sa.specs.helpers.field_names(S.CellularContext)) - set(
        sa.specs.helpers.field_names(S.RadioContext)
    )

    fields = set(sa.specs.helpers.field_names(CELLULAR_TYPES[name]))
    assert not channel & fields


def test_cellular_analysis_round_trips_the_enabled_measurements() -> None:
    group = S.Cellular5GNRAnalysis(
        spectrogram=S.CellularSpectrogram(window='hann'),
        cellular_5g_pss_sync=S.Cellular5GNPSSSync(max_beams=4),
        channel_power_histogram=S.CellularChannelPowerHistogram(**BINS),
    )

    as_dict = group.to_dict()

    assert set(as_dict) == {
        'spectrogram',
        'cellular_5g_pss_sync',
        'channel_power_histogram',
    }
    assert S.Cellular5GNRAnalysis.from_dict(as_dict) == group
