"""tests of the measurement parameters derived from a 5G NR subcarrier spacing"""

from __future__ import annotations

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


# %% cellular_parameters


def test_cellular_parameters_fill_a_spec_for_each_enabled_measurement():
    analysis = sa.specs.Cellular5GNRAnalysis(
        spectrogram=sa.specs.SpectrogramSettings(window='hann'),
        channel_power_time_series=sa.specs.CellularChannelPowerTimeSeriesSettings(),
        channel_power_histogram=sa.specs.CellularChannelPowerHistogramSettings(
            power_low=-100, power_high=0, power_resolution=1, detector_period=1e-3
        ),
    )

    kws = cellular.cellular_parameters(analysis, 30e3)

    assert set(kws) == {
        'spectrogram',
        'channel_power_time_series',
        'channel_power_histogram',
    }
    built = sa.specs.BuiltinAnalyses.from_dict(kws)
    assert built.spectrogram == sa.specs.Spectrogram(
        window='hann',
        frequency_resolution=15e3,
        fractional_overlap=Fraction(13, 28),
        window_fill=Fraction(15, 28),
        integration_bandwidth=360e3,
    )
    assert built.channel_power_time_series.detector_period == SYMBOL_30K
    assert built.channel_power_histogram.detector_period == Fraction(1, 1000)
