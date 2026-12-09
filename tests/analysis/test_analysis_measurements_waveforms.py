"""striqt.analysis.measurements.waveforms: the IQ pass-through measurement.

The tests cover what the measurement wrapping adds to a slice of the corrected IQ:
the conversion of the time bounds to sample indices, the index coordinate, and the
registered tolerance. The tolerance passes `input_error` through unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest
from analysis_strategies import DURATION, FS, capture, tolerance

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis import testing

SIZE = round(DURATION * FS)


# %% iq_waveform


class TestIqWaveform:
    @staticmethod
    def waveform(duration=DURATION):
        return testing.single_tone(duration, FS, frequency_offset=1e5, snr=10)

    @pytest.mark.parametrize(
        ('start_time_sec', 'stop_time_sec', 'start', 'stop'),
        [
            (None, None, 0, SIZE),
            (2e-5, 6e-5, 20, 60),
            (None, 2.5e-5, 0, 25),
            (9.6e-5, None, 96, SIZE),
            (None, 2 * DURATION, 0, SIZE),
            (None, DURATION, 0, SIZE),
            (2 * DURATION, None, SIZE, SIZE),
            (2 * DURATION, 3 * DURATION, SIZE, SIZE),
        ],
        ids=[
            'unbounded',
            'both_bounds',
            'stop_only',
            'start_only',
            'stop_past_end',
            'stop_at_end',
            'start_past_end',
            'both_past_end',
        ],
    )
    def test_time_bounds_slice_by_sample_index(
        self, start_time_sec, stop_time_sec, start, stop
    ):
        iq = self.waveform()
        da = sa.measurements.iq_waveform(
            iq, capture(), start_time_sec=start_time_sec, stop_time_sec=stop_time_sec
        )

        assert da.sizes['iq_index'] == stop - start
        assert np.array_equal(da.values, iq[:, start:stop])
        assert 'iq_index' not in da.coords

    @pytest.mark.parametrize(
        ('input_resolution_bits', 'spec_kws'),
        [
            ('bare', {}),
            (None, {}),
            (12, {'resolution_margin': None}),
        ],
        ids=['bare_array', 'no_input_resolution', 'no_margin'],
    )
    def test_values_are_exact_without_a_resolution_or_a_margin(
        self, input_resolution_bits, spec_kws
    ):
        x = self.waveform()
        if input_resolution_bits == 'bare':
            iq = x
        else:
            iq = sa.AcquiredIQ(
                x=x,
                capture=capture(),
                power_units='a.u.',
                input_resolution_bits=input_resolution_bits,
            )
        da = sa.measurements.iq_waveform(
            iq, capture(), start_time_sec=2e-5, stop_time_sec=6e-5, **spec_kws
        )

        assert np.array_equal(da.values, x[:, 20:60])
        assert 'mantissa_bits' not in da.attrs

    def test_a_12_bit_acquisition_is_rounded_to_14_mantissa_bits(self):
        x = self.waveform()
        iq = sa.AcquiredIQ(
            x=x, capture=capture(), power_units='a.u.', input_resolution_bits=12
        )
        da = sa.measurements.iq_waveform(
            iq, capture(), start_time_sec=2e-5, stop_time_sec=6e-5
        )
        expected = x[:, 20:60]

        assert da.attrs['mantissa_bits'] == 14
        assert da.dtype == np.complex64
        assert np.array_equal(da.values, sw.round_mantissa(expected, 14))
        assert not np.array_equal(da.values, expected)

        error = da.values.astype('complex128') - expected.astype('complex128')
        signal = np.mean(np.abs(expected.astype('complex128')) ** 2)
        snr_dB = 10 * np.log10(signal / np.mean(np.abs(error) ** 2))
        assert snr_dB >= 6.02 * 12 + 1.76 + 20

    def test_reversed_window_is_empty(self):
        iq = self.waveform()
        da = sa.measurements.iq_waveform(
            iq, capture(), start_time_sec=6e-5, stop_time_sec=2e-5
        )

        assert da.sizes['iq_index'] == 0

    def test_tolerance_is_the_input_error_on_the_envelope_level(self):
        """the slice adds no error, so exact IQ passes through with a zero budget. An
        rms amplitude error `r` in the IQ is an rms error of ``20*log10(1 + r)`` dB on
        the envelope level ``20*log10|iq|``."""
        exact = tolerance(sa.specs.IQWaveform())
        assert exact == sa.specs.Tolerance(
            units='dB', rtol=0.0, on_peak=sa.specs.ErrorBound(rms=0.0, peak=0.0)
        )

        r = 1e-4
        noisy = tolerance(sa.specs.IQWaveform(), input_error=r)
        assert noisy.units == 'dB'
        assert noisy.rtol == 0.0
        assert noisy.on_peak.rms == pytest.approx(
            sw.power_analysis.level_tolerance_dB(r)
        )
