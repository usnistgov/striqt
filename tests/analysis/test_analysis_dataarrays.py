"""striqt.analysis.lib.dataarrays: the result containers that `EvaluationOptions`
selects when an analysis group is evaluated on a waveform.

The input is a 1000-sample tone through the IQ passthrough and the channel power
detectors, which run without a window design or a resampler. The power-units tests
run a 10 ms tone at 1.92 MS/s through one group with an output in each form of a
power unit (dB, amplitude, linear power, and a power-bin coordinate), once per power
unit in a module-scoped fixture.
"""

from __future__ import annotations

import dataclasses
import gc
import weakref
from typing import Any, Callable, ClassVar, Optional

import numpy as np
import pytest
import xarray as xr
from analysis_strategies import POWER_BINS, RecordingIQ
from conftest import error_locs

import striqt.analysis as sa
from striqt.analysis.lib.dataarrays import DelayedDataArray
from striqt.analysis.lib.register import cache_context, registry as analysis_registry

CAPTURE = sa.specs.Capture(duration=1e-3, sample_rate=1e6)
GROUP = sa.specs.BuiltinAnalyses.from_dict({
    'channel_power_time_series': {'detector_period': 1e-4},
    'iq_waveform': {},
})


@pytest.fixture(scope='module')
def iq() -> np.ndarray:
    return sa.testing.tone(CAPTURE.duration, CAPTURE.sample_rate, ports=2)


def raw_measurement(iq: np.ndarray, name: str) -> np.ndarray:
    """return the array that the measurement registered as `name` returns for `iq`
    with ``as_xarray=False``."""
    spec = getattr(GROUP, name)
    data, _ = analysis_registry.measurements[type(spec)].func(
        iq, CAPTURE, as_xarray=False, **spec.to_dict()
    )
    return data


# %% Preprocessor


def test_the_base_preprocessor_returns_x_for_every_preference() -> None:
    x = np.zeros((2, 8), dtype='complex64')
    iq = sa.AcquiredIQ(x=x, capture=None, power_units='a.u.', dynamic_range_dB=None)
    for prefer_filtered in (True, False):
        for prefer_aligned in (True, False):
            out = iq.preprocess(
                prefer_filtered=prefer_filtered, prefer_aligned=prefer_aligned
            )
            assert out is x, (prefer_filtered, prefer_aligned)


def test_a_preprocessor_outliving_its_acquisition_raises() -> None:
    iq = sa.AcquiredIQ(
        x=np.zeros((2, 8), dtype='complex64'),
        capture=None,
        power_units='a.u.',
        dynamic_range_dB=None,
    )
    preprocess = iq.preprocess
    del iq
    gc.collect()
    with pytest.raises(RuntimeError):
        preprocess()


# %% evaluate_by_spec


class ToySpec(sa.specs.Analysis):
    nfft: int = 8


class ToyGroup(sa.specs.AnalysisGroup):
    toy: Optional[ToySpec] = None


def test_raw_and_delayed_results_are_the_registered_arrays(iq: np.ndarray) -> None:
    """``as_xarray=False`` returns the raw array of each measurement of the group in
    group order, ``'delayed'`` returns a `DelayedDataArray` with that array as the
    result, and `analyze_by_spec` dispatches to the same results."""
    raw = sa.dataarrays.evaluate_by_spec(
        iq, GROUP, CAPTURE, sa.EvaluationOptions(as_xarray=False)
    )
    delayed = sa.dataarrays.evaluate_by_spec(
        iq, GROUP, CAPTURE, sa.EvaluationOptions(as_xarray='delayed')
    )
    dispatched = sa.analyze_by_spec(
        iq, GROUP, CAPTURE, sa.EvaluationOptions(as_xarray=False)
    )

    assert isinstance(raw, dict)
    assert list(raw) == list(delayed) == list(dispatched) == list(GROUP.to_dict())
    for name in raw:
        expected = raw_measurement(iq, name)
        assert isinstance(raw[name], np.ndarray)
        assert np.array_equal(raw[name], expected)
        assert isinstance(delayed[name], DelayedDataArray)
        assert np.array_equal(delayed[name].result, expected)
        assert np.array_equal(dispatched[name], expected)


def test_block_each_false_returns_the_results_of_block_each_true(
    iq: np.ndarray,
) -> None:
    each, deferred = (
        sa.dataarrays.evaluate_by_spec(
            iq,
            GROUP,
            CAPTURE,
            sa.EvaluationOptions(as_xarray='delayed', block_each=block_each),
        )
        for block_each in (True, False)
    )

    assert list(deferred) == list(each)
    for name in each:
        assert isinstance(deferred[name], DelayedDataArray)
        assert np.array_equal(deferred[name].result, each[name].result)


def test_evaluate_by_spec_hands_the_acquisition_to_the_measurement() -> None:
    """the body of a measurement run on an `AcquiredIQ` receives the array returned by
    `preprocess` for the preferences registered with the measurement."""
    capture = sa.specs.Capture(duration=16e-6, sample_rate=1e6)
    x = np.arange(32, dtype='complex64').reshape(2, 16)
    iq = RecordingIQ(x=x, capture=capture, power_units='a.u.', dynamic_range_dB=None)
    spec = sa.specs.BuiltinAnalyses(iq_waveform=sa.specs.IQWaveform())
    options = sa.EvaluationOptions(as_xarray='delayed')

    results = sa.analyze_by_spec(iq, spec, capture, options)

    assert np.array_equal(results['iq_waveform'].result, x + 1)
    assert iq.preprocess.calls == [(True, True)]


class CountedSpec(sa.specs.Analysis):
    nfft: int = 8
    built: ClassVar[int] = 0

    def __init__(self, **data: Any) -> None:
        type(self).built += 1
        super().__init__(**data)


class OtherCountedSpec(sa.specs.Analysis):
    nfft: int = 8
    scale: float = 1.0


class CountedGroup(sa.specs.AnalysisGroup):
    counted: Optional[CountedSpec] = None
    other_counted: Optional[OtherCountedSpec] = None


def register_counted_measurements(
    body: Optional[Callable[..., Any]] = None,
) -> tuple[sa.register.KwArgCache, list[int]]:
    """register `counted` and `other_counted`, 2 measurements that call the same
    cached helper keyed on `nfft`.

    Args:
        body: called as ``body(x, capture, **kwargs)`` by `counted` after the
            helper; None selects no call

    Returns:
        the cache and the list of the `nfft` of each helper call
    """
    cache = sa.register.KwArgCache(['nfft'])
    helper_calls: list[int] = []

    @sa.register.dimension
    def counted_bin(capture: sa.specs.Capture, spec: sa.specs.Analysis) -> int:
        return 2

    @cache.apply
    def helper(x: np.ndarray, capture: sa.specs.Capture, *, nfft: int) -> np.ndarray:
        helper_calls.append(nfft)
        return np.zeros((1, 2), dtype='float32')

    @sa.register.measurement(
        CountedSpec,
        dtype='float32',
        standard_name='Counted',
        long_name='Counted',
        coord_factories=[counted_bin],
        caches=cache,
    )
    def counted(x: np.ndarray, capture: sa.specs.Capture, **kwargs: Any) -> np.ndarray:
        ret = helper(x, capture, nfft=kwargs['nfft'])
        if body is not None:
            body(x, capture, **kwargs)
        return ret

    @sa.register.measurement(
        OtherCountedSpec,
        dtype='float32',
        standard_name='Other counted',
        long_name='Other counted',
        coord_factories=[counted_bin],
        caches=cache,
    )
    def other_counted(
        x: np.ndarray, capture: sa.specs.Capture, **kwargs: Any
    ) -> np.ndarray:
        return helper(x, capture, nfft=kwargs['nfft'])

    return cache, helper_calls


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_evaluate_by_spec_builds_no_spec_of_the_measurement_type() -> None:
    register_counted_measurements()
    x = np.zeros((1, 100), dtype='complex64')
    group = CountedGroup(counted=CountedSpec(nfft=16))
    info = analysis_registry.measurements[CountedSpec]
    built = CountedSpec.built

    sa.dataarrays.evaluate_by_spec(
        x, group, CAPTURE, sa.EvaluationOptions(as_xarray=False)
    )
    after_evaluate = CountedSpec.built
    info.func(x, CAPTURE, as_xarray=False, nfft=16)

    assert after_evaluate == built
    assert CountedSpec.built == built + 1


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_evaluate_by_spec_raises_the_error_loc_of_the_wrapper() -> None:
    def validate(capture: sa.specs.Capture, spec: ToySpec) -> None:
        raise ValueError('nfft too large')

    @sa.register.dimension
    def toy_bin(capture: sa.specs.Capture, spec: ToySpec) -> int:
        return 2

    @sa.register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_bin],
        validate=validate,
    )
    def toy(x: np.ndarray, capture: sa.specs.Capture, **kwargs: Any) -> np.ndarray:
        return np.zeros((1, 2), dtype='float32')

    x = np.zeros((1, 100), dtype='complex64')
    with pytest.raises(sa.specs.ValidationError) as from_wrapper:
        toy(x, CAPTURE, as_xarray=False)
    with pytest.raises(sa.specs.ValidationError) as from_group:
        sa.dataarrays.evaluate_by_spec(
            x, ToyGroup(toy=ToySpec()), CAPTURE, sa.EvaluationOptions(as_xarray=False)
        )

    assert error_locs(from_group) == error_locs(from_wrapper) == [('toy',)]


@pytest.mark.parametrize(
    'evaluate', [sa.dataarrays.evaluate_by_spec, sa.analyze_by_spec], ids=repr
)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_direct_evaluation_computes_a_shared_intermediate_once(
    evaluate: Callable[..., Any],
) -> None:
    cache, helper_calls = register_counted_measurements()
    x = np.zeros((1, 100), dtype='complex64')
    ref = weakref.ref(x)
    group = CountedGroup(
        counted=CountedSpec(nfft=16), other_counted=OtherCountedSpec(nfft=16)
    )

    results = evaluate(x, group, CAPTURE, sa.EvaluationOptions(as_xarray='delayed'))
    del x

    assert list(results) == ['counted', 'other_counted']
    assert helper_calls == [16]
    assert not cache.enabled
    assert ref() is None


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_direct_evaluation_inside_a_cache_context_leaves_the_entries() -> None:
    cache, helper_calls = register_counted_measurements()
    x = np.zeros((1, 100), dtype='complex64')
    group = CountedGroup(counted=CountedSpec(nfft=16))
    options = sa.EvaluationOptions(as_xarray=False)
    seen = []

    def callback(cache: Any, capture: Any, result: Any, **kwargs: Any) -> None:
        seen.append((capture, kwargs))

    with cache_context(CAPTURE, callback):
        sa.analyze_by_spec(x, group, CAPTURE, options)
        assert cache.enabled
        sa.analyze_by_spec(x, group, CAPTURE, options)

    assert helper_calls == [16]
    assert seen == [(CAPTURE, {'nfft': 16})]
    assert not cache.enabled


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_direct_evaluation_that_raises_releases_the_input_array() -> None:
    def body(x: np.ndarray, capture: sa.specs.Capture, **kwargs: Any) -> None:
        raise RuntimeError

    cache, helper_calls = register_counted_measurements(body)
    x = np.zeros((1, 100), dtype='complex64')
    ref = weakref.ref(x)
    group = CountedGroup(counted=CountedSpec(nfft=16))

    with pytest.raises(RuntimeError):
        sa.analyze_by_spec(x, group, CAPTURE, sa.EvaluationOptions(as_xarray=False))
    del x

    assert helper_calls == [16]
    assert not cache.enabled
    assert ref() is None


# %% analyze_by_spec


def test_default_options_build_a_dataset_over_port(iq: np.ndarray) -> None:
    ds = sa.analyze_by_spec(iq, GROUP, CAPTURE)
    explicit = sa.analyze_by_spec(
        iq, GROUP, CAPTURE, sa.EvaluationOptions(as_xarray=True)
    )

    assert isinstance(ds, xr.Dataset)
    assert set(ds.data_vars) == set(GROUP.to_dict())
    assert ds.sizes['port'] == iq.shape[0]
    assert ds.iq_waveform.dims[0] == 'port'
    assert ds.identical(explicit)


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_analyze_by_spec_passes_the_radio_context_of_the_options() -> None:
    radio = sa.specs.RadioContext(center_frequency=3.5e9, trigger_strobe=20e-3)
    seen = []

    @sa.register.dimension
    def toy_bin(capture: sa.specs.Capture, spec: ToySpec) -> int:
        return 2

    def validate(
        capture: sa.specs.Capture, spec: ToySpec, radio: sa.specs.RadioContext
    ) -> None:
        seen.append(('validate', radio))

    @sa.register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_bin],
        validate=validate,
        radio_context=sa.specs.RadioContext,
    )
    def toy(
        x: np.ndarray,
        capture: sa.specs.Capture,
        radio: sa.specs.RadioContext,
        **kwargs: Any,
    ) -> np.ndarray:
        seen.append(('body', radio))
        return np.zeros((1, 2), dtype='float32')

    sa.analyze_by_spec(
        np.zeros((1, 100), dtype='complex64'),
        ToyGroup(toy=ToySpec()),
        CAPTURE,
        sa.EvaluationOptions(as_xarray=False, radio=radio),
    )

    assert seen == [('validate', radio), ('body', radio)]


# %% power units

POWER_UNITS_CAPTURE = sa.specs.Capture(duration=10e-3, sample_rate=1.92e6)
_STFT = {'window': 'hamming', 'frequency_resolution': 30e3}
POWER_UNITS_GROUP = sa.specs.BuiltinAnalyses.from_dict({
    'channel_power_time_series': {'detector_period': 1e-3},
    'iq_waveform': {},
    'spectrogram': _STFT,
    'spectrogram_histogram': {**_STFT, **POWER_BINS},
    'spectrogram_ratio_histogram': {**_STFT, **POWER_BINS},
    'cellular_cyclic_autocorrelation': {'subcarrier_spacings': 15e3},
})

# the units attrs of the outputs and power-bin coordinates of POWER_UNITS_GROUP for
# each power unit of the acquisition. The registry declares the mW row.
POWER_UNITS_EXPECTED = {
    'mW': {
        'channel_power_time_series': 'dBm',
        'spectrogram': 'dBm',
        'iq_waveform': '√mW',
        'cellular_cyclic_autocorrelation': 'mW',
        'spectrogram_power_bin': 'dBm',
        'spectrogram_ratio_power_bin': 'dB',
    },
    'FS': {
        'channel_power_time_series': 'dBFS',
        'spectrogram': 'dBFS',
        'iq_waveform': '√FS',
        'cellular_cyclic_autocorrelation': 'FS',
        'spectrogram_power_bin': 'dBFS',
        'spectrogram_ratio_power_bin': 'dB',
    },
    'a.u.': {
        'channel_power_time_series': 'dB(a.u.)',
        'spectrogram': 'dB(a.u.)',
        'iq_waveform': '√a.u.',
        'cellular_cyclic_autocorrelation': 'a.u.',
        'spectrogram_power_bin': 'dB(a.u.)',
        'spectrogram_ratio_power_bin': 'dB',
    },
}


@pytest.fixture(scope='module')
def power_units_x() -> np.ndarray:
    return sa.testing.tone(
        POWER_UNITS_CAPTURE.duration, POWER_UNITS_CAPTURE.sample_rate, ports=2
    )


def units_of(iq: np.ndarray | sa.AcquiredIQ) -> dict[str, str]:
    """return the `units` attr of each variable and power-bin coordinate of
    `POWER_UNITS_GROUP` evaluated on `iq`, keyed by name."""
    ds = sa.analyze_by_spec(iq, POWER_UNITS_GROUP, POWER_UNITS_CAPTURE)
    return {
        str(name): ds[name].attrs['units']
        for name in ds.variables
        if name in ds.data_vars or str(name).endswith('_power_bin')
        if 'units' in ds[name].attrs
    }


@pytest.fixture(scope='module')
def units_by_power_units(power_units_x: np.ndarray) -> dict[str, dict[str, str]]:
    """return the `units_of` result for an acquisition in each power unit, evaluated
    in the order FS, a.u., mW, and then for the bare array under ``'bare'``."""
    results = {}
    for power_units in ('FS', 'a.u.', 'mW'):
        iq = sa.AcquiredIQ(
            power_units_x,
            POWER_UNITS_CAPTURE,
            power_units=power_units,
            dynamic_range_dB=None,
        )
        results[power_units] = units_of(iq)
    results['bare'] = units_of(power_units_x)
    return results


@pytest.mark.parametrize(
    ('power_units', 'expected'),
    [*POWER_UNITS_EXPECTED.items(), ('bare', POWER_UNITS_EXPECTED['a.u.'])],
    ids=[*POWER_UNITS_EXPECTED, 'bare'],
)
def test_power_units_of_the_acquisition_label_every_power_output(
    units_by_power_units: dict[str, dict[str, str]],
    power_units: str,
    expected: dict[str, str],
) -> None:
    """the dB, amplitude, and linear power outputs and the power-bin coordinate take
    the family of `AcquiredIQ.power_units`, and the ratio coordinate stays in dB."""
    assert units_by_power_units[power_units] == expected


def test_power_units_leave_the_registered_and_cached_attrs_in_mW(
    units_by_power_units: dict[str, dict[str, str]],
) -> None:
    """the `units` of the registered attrs and of the cached coordinate factory result
    equal `sa.units.DB_POWER` after the fixture evaluates the group in FS and a.u."""
    info = analysis_registry.measurements[sa.specs.ChannelPowerTimeSeries]
    assert info.attrs['units'] == sa.units.DB_POWER
    info = analysis_registry.measurements[sa.specs.SpectrogramHistogram]
    spec = POWER_UNITS_GROUP.spectrogram_histogram
    assert spec is not None
    coords = sa.dataarrays.measurement_coords(info, POWER_UNITS_CAPTURE, spec)
    assert coords['spectrogram_power_bin'][1]['units'] == sa.units.DB_POWER


def test_to_xarray_leaves_the_delayed_attrs_as_the_form(
    power_units_x: np.ndarray,
) -> None:
    """the attrs that a measurement body returns keep the form token after the
    DataArray is built in a family."""
    iq = sa.AcquiredIQ(
        power_units_x, POWER_UNITS_CAPTURE, power_units='FS', dynamic_range_dB=None
    )
    results = sa.analyze_by_spec(
        iq,
        POWER_UNITS_GROUP,
        POWER_UNITS_CAPTURE,
        sa.EvaluationOptions(as_xarray='delayed'),
    )
    delayed = results['spectrogram']

    da = delayed.to_xarray(expand_dims=('port',))

    assert da.attrs['units'] == 'dBFS'
    assert delayed.attrs['units'] == sa.units.DB_POWER


# %% build_dataarray and DelayedDataArray.compute


def test_the_dataarray_of_iq_waveform_does_not_share_memory_with_the_input(
    iq: np.ndarray,
) -> None:
    ds = sa.analyze_by_spec(iq, GROUP, CAPTURE)

    assert np.array_equal(ds.iq_waveform.values, iq)
    assert not np.shares_memory(ds.iq_waveform.values, iq)


class BuildSpec(sa.specs.Analysis):
    count: int = 2


def register_build_toy() -> Callable[..., Any]:
    """register a `BuildSpec` measurement with 3 coordinates."""

    @sa.register.coordinates('uint16', standard_name='Build index')
    def build_index(capture: sa.specs.Capture, spec: BuildSpec) -> np.ndarray:
        return np.arange(spec.count)

    @sa.register.coordinates('uint8', standard_name='Build aux', dims='build_label')
    def build_aux(capture: sa.specs.Capture, spec: BuildSpec) -> list[int]:
        return [7, 8, 9]

    @sa.register.coordinates('str', standard_name='Build label')
    def build_label(capture: sa.specs.Capture, spec: BuildSpec) -> list[str]:
        return ['a', 'bc', 'def']

    @sa.register.measurement(
        BuildSpec,
        dtype='float32',
        standard_name='Build toy',
        long_name='Build toy',
        coord_factories=[build_index, build_aux, build_label],
    )
    def build_toy(
        x: np.ndarray, capture: sa.specs.Capture, **kwargs: Any
    ) -> np.ndarray:
        return np.arange(6.0).reshape(1, 2, 3)

    return build_toy


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_build_dataarray_takes_the_registered_dtypes_and_indexes_the_dims() -> None:
    toy = register_build_toy()

    da = toy(np.zeros((1, 100), dtype='complex64'), CAPTURE)

    assert da.dtype == np.dtype('float32')
    assert da.dims == ('port', 'build_index', 'build_label')
    assert da.values.tolist() == [[[0, 1, 2], [3, 4, 5]]]
    assert da.build_index.dtype == np.dtype('uint16')
    assert da.build_aux.dtype == np.dtype('uint8')
    assert da.build_aux.dims == ('build_label',)
    assert da.build_label.values.tolist() == ['a', 'bc', 'def']
    assert set(da.indexes) == {'build_index', 'build_label'}
    assert da.sel(build_index=1, build_label='bc').item() == 4


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_build_dataarray_rejects_coordinate_values_of_another_length() -> None:
    toy = register_build_toy()

    with pytest.raises(ValueError):
        toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, count=3)


def test_compute_replaces_only_the_result(iq: np.ndarray) -> None:
    acquired = sa.AcquiredIQ(iq, CAPTURE, power_units='FS', dynamic_range_dB=None)
    delayed = sa.channel_power_time_series(
        acquired, CAPTURE, as_xarray='delayed', detector_period=1e-4
    )

    computed = delayed.compute()

    assert computed is not delayed
    assert computed.result is delayed.result
    for field in dataclasses.fields(delayed):
        assert getattr(computed, field.name) is getattr(delayed, field.name)
    assert computed.power_units == 'FS'


# %% measurement_attrs


def test_measurement_attrs_layers_and_resolves_the_form():
    """`measurement_attrs` merges the registered attrs, the spec fields, and the body
    attrs in that order, and resolves a power form in `units` into `power_units`."""
    info = analysis_registry.measurements[sa.specs.ChannelPowerTimeSeries]
    spec = sa.specs.ChannelPowerTimeSeries(detector_period=1e-3)
    attrs = sa.dataarrays.measurement_attrs(
        info, spec, {'units': sa.units.AMPLITUDE, 'extra': 1}, 'FS'
    )
    assert attrs['units'] == '√FS'
    assert attrs['detector_period'] == '1/1000'
    assert attrs['extra'] == 1
    assert attrs['standard_name'] == info.attrs['standard_name']
    assert info.attrs['units'] == sa.units.DB_POWER, 'the registration is untouched'
