"""striqt.analysis.lib.register: the registration decorators, the validation and
tolerance walks over an analysis group, and the dtype, dims, coords, and attrs that
every registered measurement sets on the returned DataArray.

A test that registers a toy measurement runs under `isolated_analysis_registry`.
"""

from __future__ import annotations

import weakref
from fractions import Fraction
from typing import ClassVar, Optional

import msgspec
import numpy as np
import pytest
from analysis_strategies import (
    POWER_BINS,
    VALIDATOR_DOMAINS,
    RecordingIQ,
    capture_of,
    registered_tolerance,
)
from hypothesis import given, settings, strategies as st

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib import dataarrays, register
from striqt.analysis.specs.helpers import SpecValidationError

CAPTURE = sa.specs.Capture(duration=1e-4, sample_rate=1e6)


class ToySpec(sa.specs.Analysis, frozen=True, kw_only=True):
    nfft: int = 8


class OtherToySpec(sa.specs.Analysis, frozen=True, kw_only=True):
    scale: float = 1.0


class ToyGroup(sa.specs.AnalysisGroup, frozen=True, kw_only=True, omit_defaults=True):
    toy: Optional[ToySpec] = None
    other_toy: Optional[OtherToySpec] = None


def toy_dimension(name='toy', size=2):
    """register a dimension `name` of length `size` without a coordinate, and return
    the dimension function."""

    def length(capture, spec):
        return size

    length.__name__ = name
    return register.dimension(length)


def build_registry(validate=None, *, spec_type=ToySpec, calls=None, tolerance=None):
    """register one measurement of `spec_type`, and return the registry and the
    wrapped measurement.

    Args:
        calls: a list to which the measurement body appends
            ``('body', capture, kwargs)`` on each run
    """
    registry = register.registry

    @register.measurement(
        spec_type,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dimension()],
        validate=validate,
        tolerance=tolerance,
    )
    def toy(iq, capture, **kwargs):
        if calls is not None:
            calls.append(('body', capture, kwargs))
        return np.zeros((1, 2), dtype='float32')

    return registry, toy


# %% hooks= on measurement registration: the input selected from an acquisition


def build_preference_registry(**preferences: bool):
    """register one `ToySpec` measurement with `preferences`, and return the registry,
    the wrapped measurement, and the list of arrays passed to the body."""
    registry = register.registry
    received = []

    @register.measurement(
        ToySpec,
        dtype='complex64',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dimension(size=8)],
        hooks=register.MeasurementHooks(**preferences),
    )
    def toy(x, capture, **kwargs):
        received.append(x)
        return x

    return registry, toy, received


@pytest.mark.parametrize(
    ('preferences', 'expected'),
    [
        ({}, (True, True)),
        ({'prefer_filtered': False, 'prefer_aligned': False}, (False, False)),
    ],
    ids=['default', 'explicit'],
)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_registration_records_the_preferences(preferences, expected):
    registry, _, _ = build_preference_registry(**preferences)
    hooks = registry.measurements[ToySpec].hooks
    assert (hooks.prefer_filtered, hooks.prefer_aligned) == expected


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_registration_without_hooks_has_the_default_hooks():
    registry, _ = build_registry()
    assert registry.measurements[ToySpec].hooks is register.DEFAULT_HOOKS


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('DEFAULT_HOOKS', (True, True)),
        ('UNFILTERED_HOOKS', (False, True)),
        ('UNALIGNED_HOOKS', (True, False)),
        ('MINIMUM_HOOKS', (False, False)),
    ],
)
def test_the_named_hooks_select_the_input_of_their_name(name, expected):
    hooks = getattr(register, name)
    assert (hooks.prefer_filtered, hooks.prefer_aligned) == expected
    assert hooks.compressible
    assert type(hooks) is register.MeasurementHooks


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_the_wrapper_hands_the_body_the_preprocessed_array():
    _, toy, received = build_preference_registry(
        prefer_filtered=False, prefer_aligned=True
    )
    x = np.arange(8, dtype='complex64').reshape(1, 8)
    iq = RecordingIQ(x=x, capture=CAPTURE, power_units='a.u.', dynamic_range_dB=None)

    toy(iq, CAPTURE, as_xarray=False)

    assert iq.preprocess.calls == [(False, True)]
    (body_input,) = received
    assert np.array_equal(body_input, x + 1)


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_the_wrapper_passes_a_bare_array_through():
    _, toy, received = build_preference_registry(prefer_filtered=False)
    x = np.arange(8, dtype='complex64').reshape(1, 8)

    toy(x, CAPTURE, as_xarray=False)

    (body_input,) = received
    assert body_input is x


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_signal_trigger_rejects_a_measurement_that_prefers_aligned_input():
    registry, toy, _ = build_preference_registry(prefer_aligned=True)

    def lag(capture, spec):
        return np.arange(2)

    with pytest.raises(ValueError, match='prefer_aligned=False'):
        register.signal_trigger(ToySpec, lag_coord_func=lag)(toy)
    assert 'toy' not in registry.signal_trigger


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_signal_trigger_accepts_a_measurement_that_prefers_unaligned_input():
    registry, toy, _ = build_preference_registry(prefer_aligned=False)

    def lag(capture, spec):
        return np.arange(2)

    register.signal_trigger(ToySpec, lag_coord_func=lag)(toy)
    assert registry.signal_trigger[toy].meas_spec_type is ToySpec


# %% validate= on measurement registration


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_validate_receives_the_projected_capture_and_the_decoded_spec():
    seen = []

    def validate(capture, spec):
        seen.append((capture, spec))

    _, toy = build_registry(validate)
    toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, as_xarray=False, nfft=16)

    ((capture, spec),) = seen
    assert type(capture) is sa.specs.Capture
    assert capture == sa.specs.helpers.convert_spec_cached(sa.specs.Capture, CAPTURE)
    assert spec == ToySpec(nfft=16)


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_validate_runs_before_the_measurement_body():
    calls = []

    def validate(capture, spec):
        calls.append(('validate', capture, spec))

    _, toy = build_registry(validate, calls=calls)
    toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, as_xarray=False)

    assert [name for name, *_ in calls] == ['validate', 'body']


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_validator_failure_skips_the_measurement_body():
    calls = []

    def validate(capture, spec):
        raise ValueError('no')

    _, toy = build_registry(validate, calls=calls)
    with pytest.raises(SpecValidationError):
        toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, as_xarray=False)

    assert calls == []


@pytest.mark.parametrize(
    'raised',
    [
        ValueError('nfft too large'),
        TypeError('nfft too large'),
        SpecValidationError('nfft too large', ('.nfft',)),
    ],
    ids=['value_error', 'type_error', 'spec_validation_error'],
)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_validator_failure_is_annotated_with_the_measurement_name(raised):
    def validate(capture, spec):
        raise raised

    _, toy = build_registry(validate)
    with pytest.raises(SpecValidationError) as excinfo:
        toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, as_xarray=False)

    assert excinfo.value.path[0] == '.toy'
    assert str(excinfo.value).startswith('$.toy')
    assert str(excinfo.value).endswith(': nfft too large')


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_validate_defaults_to_none_and_the_measurement_still_runs():
    registry, toy = build_registry()
    assert registry.measurements[ToySpec].validate is None

    data, _ = toy(
        np.zeros((1, 100), dtype='complex64'), CAPTURE, as_xarray=False, nfft=16
    )
    assert data.shape == (1, 2)


# %% radio_context= on registration

RADIO = sa.specs.RadioContext(center_frequency=3.5e9, trigger_strobe=20e-3)


def build_radio_registry(
    seen, radio_context=sa.specs.RadioContext, coord_context=sa.specs.RadioContext
):
    """register a `ToySpec` measurement, a validator, and a coordinate that take the
    radio context, and return the wrapped measurement.

    Each of the 3 functions appends a label and the radio context to `seen`.
    """

    @register.coordinates('float32', standard_name='Toy', radio_context=coord_context)
    def toy_coord(capture, spec, radio):
        seen.append(('coord', radio))
        return np.arange(2, dtype='float32')

    def validate(capture, spec, radio):
        seen.append(('validate', radio))

    @register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_coord],
        validate=validate,
        radio_context=radio_context,
    )
    def toy(x, capture, radio, **kwargs):
        seen.append(('body', radio))
        return np.zeros((1, 2), dtype='float32')

    return toy


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_radio_context_reaches_the_validator_the_body_and_the_coordinate():
    seen = []
    toy = build_radio_registry(seen)

    toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, radio=RADIO)

    assert seen == [('validate', RADIO), ('body', RADIO), ('coord', RADIO)]


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_radio_context_defaults_to_unknown_settings():
    seen = []
    toy = build_radio_registry(seen)

    toy(np.zeros((1, 100), dtype='complex64'), CAPTURE)

    assert {radio for _, radio in seen} == {sa.specs.RadioContext()}


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_delayed_result_evaluates_its_coordinates_with_the_radio_context():
    seen = []
    toy = build_radio_registry(seen)

    delayed = toy(
        np.zeros((1, 100), dtype='complex64'), CAPTURE, as_xarray='delayed', radio=RADIO
    )
    assert delayed.compute().radio == RADIO
    assert [name for name, _ in seen] == ['validate', 'body']

    delayed.to_xarray(expand_dims=('port',))
    assert seen[-1] == ('coord', RADIO)


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_validate_group_passes_the_radio_context():
    seen = []
    build_radio_registry(seen)

    register.validate_group(CAPTURE, ToyGroup(toy=ToySpec()), RADIO)

    assert seen == [('validate', RADIO)]


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_analyze_by_spec_passes_the_radio_context_of_the_options():
    seen = []
    build_radio_registry(seen)
    options = sa.EvaluationOptions(as_xarray=False, radio=RADIO)

    sa.analyze_by_spec(
        np.zeros((1, 100), dtype='complex64'), ToyGroup(toy=ToySpec()), CAPTURE, options
    )

    assert seen == [('validate', RADIO), ('body', RADIO)]


CELL_RADIO = sa.specs.CellularContext(ssb_frequency_offset=30e3, ssb_case='c')


@pytest.mark.parametrize(
    ('radio', 'context_type', 'expected'),
    [
        (None, sa.specs.RadioContext, sa.specs.RadioContext()),
        (None, sa.specs.CellularContext, sa.specs.CellularContext()),
        (RADIO, sa.specs.RadioContext, RADIO),
        (CELL_RADIO, sa.specs.CellularContext, CELL_RADIO),
        (CELL_RADIO, sa.specs.RadioContext, CELL_RADIO),
    ],
    ids=[
        'none_as_base',
        'none_as_subclass',
        'base_as_base',
        'subclass_as_subclass',
        'subclass_as_base',
    ],
)
def test_as_radio_context_returns_an_instance_of_the_context_type(
    radio, context_type, expected
):
    context = register.as_radio_context(radio, context_type)

    assert context == expected
    assert isinstance(context, context_type)
    if radio is not None:
        assert context is radio


def test_as_radio_context_rejects_an_instance_of_another_type():
    with pytest.raises(TypeError, match=r'CellularContext.*\bRadioContext'):
        register.as_radio_context(RADIO, sa.specs.CellularContext)


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_registered_context_type_reaches_every_function_and_the_delayed_result():
    seen = []
    toy = build_radio_registry(
        seen,
        radio_context=sa.specs.CellularContext,
        coord_context=sa.specs.CellularContext,
    )
    iq = np.zeros((1, 100), dtype='complex64')

    delayed = toy(iq, CAPTURE, as_xarray='delayed', radio=CELL_RADIO)
    assert delayed.radio is CELL_RADIO
    delayed.to_xarray(expand_dims=('port',))
    register.validate_group(CAPTURE, ToyGroup(toy=ToySpec()), CELL_RADIO)
    info = register.registry.measurements[ToySpec]
    dataarrays.measurement_shape(info, CAPTURE, ToySpec(), radio=CELL_RADIO)

    assert seen == [
        ('validate', CELL_RADIO),
        ('body', CELL_RADIO),
        ('coord', CELL_RADIO),
        ('validate', CELL_RADIO),
        ('coord', CELL_RADIO),
    ]
    assert info.radio_context is sa.specs.CellularContext
    (coord,) = info.coord_factories
    assert (
        register.registry.coordinates[coord].radio_context is sa.specs.CellularContext
    )


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_context_of_another_type_is_rejected_before_the_measurement_runs():
    seen = []
    toy = build_radio_registry(
        seen,
        radio_context=sa.specs.CellularContext,
        coord_context=sa.specs.CellularContext,
    )
    info = register.registry.measurements[ToySpec]

    with pytest.raises(TypeError, match='CellularContext'):
        toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, radio=RADIO)
    with pytest.raises(TypeError, match='CellularContext'):
        dataarrays.measurement_coords(info, CAPTURE, ToySpec(), radio=RADIO)

    assert seen == []


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_validate_group_locates_a_context_of_another_type_at_the_measurement():
    seen = []
    build_radio_registry(seen, radio_context=sa.specs.CellularContext)

    with pytest.raises(SpecValidationError, match='CellularContext') as excinfo:
        register.validate_group(CAPTURE, ToyGroup(toy=ToySpec()), RADIO)

    assert excinfo.value.path == ('.analysis', '.toy')
    assert seen == []


@pytest.mark.parametrize(
    'radio_context', [None, sa.specs.RadioContext], ids=['none', 'base_type']
)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_measurement_requires_the_context_type_of_each_coordinate_factory(
    radio_context,
):
    with pytest.raises(TypeError, match=r'toy_coord.*CellularContext'):
        build_radio_registry(
            [], radio_context=radio_context, coord_context=sa.specs.CellularContext
        )

    assert ToySpec not in register.registry.measurements


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_measurement_without_radio_context_keeps_its_call_forms():
    calls = []
    _, toy = build_registry(lambda capture, spec: calls.append('validate'), calls=calls)

    toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, as_xarray=False, radio=RADIO)

    assert [call if isinstance(call, str) else call[0] for call in calls] == [
        'validate',
        'body',
    ]


# %% validate_group


def build_group_registry(*validators, tolerances=(None, None)):
    """register one measurement for each of `ToySpec` and `OtherToySpec`, with the
    entries of `validators` and `tolerances` in that order, and return the registry."""
    registry = register.registry
    toy_validate, other_validate = validators
    toy_tolerance, other_tolerance = tolerances

    @register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dimension()],
        validate=toy_validate,
        tolerance=toy_tolerance,
    )
    def toy(iq, capture, **kwargs):
        return np.zeros((1, 2), dtype='float32')

    @register.measurement(
        OtherToySpec,
        dtype='float32',
        standard_name='Other toy',
        long_name='Other toy',
        coord_factories=[toy_dimension('other')],
        validate=other_validate,
        tolerance=other_tolerance,
    )
    def other_toy(iq, capture, **kwargs):
        return np.zeros((1, 2), dtype='float32')

    return registry


@pytest.mark.parametrize(
    ('toy_has_validator', 'group'),
    [
        (True, ToyGroup(other_toy=OtherToySpec())),
        (False, ToyGroup(toy=ToySpec(), other_toy=OtherToySpec())),
    ],
    ids=['toy_not_in_group', 'toy_without_validator'],
)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_registry_validate_runs_the_validators_of_the_group_on_the_projected_capture(
    toy_has_validator, group
):
    seen = []

    def recorder(name):
        return lambda capture, spec: seen.append((name, capture))

    build_group_registry(
        recorder('toy') if toy_has_validator else None, recorder('other_toy')
    )

    register.validate_group(CAPTURE, group)
    assert seen == [
        ('other_toy', sa.specs.helpers.convert_spec_cached(sa.specs.Capture, CAPTURE))
    ]


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_registry_validate_annotates_the_analysis_field_path():
    def validate(capture, spec):
        raise SpecValidationError('nfft must be even', ('.nfft',))

    build_group_registry(validate, None)
    group = ToyGroup(toy=ToySpec())

    with pytest.raises(SpecValidationError) as excinfo:
        register.validate_group(CAPTURE, group)

    assert excinfo.value.path == ('.analysis', '.toy', '.nfft')
    assert str(excinfo.value) == '$.analysis.toy.nfft: nfft must be even'


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_validator_errors_are_msgspec_validation_errors():
    """`validate_group` raises a `msgspec.ValidationError`, the exception type of a
    sweep decode failure, for a `ValueError` raised by a validator."""
    build_group_registry(
        lambda capture, spec: (_ for _ in ()).throw(ValueError('nope')), None
    )
    group = ToyGroup(toy=ToySpec())

    with pytest.raises(msgspec.ValidationError):
        register.validate_group(CAPTURE, group)


# %% tolerance= on measurement registration

TOY_TOLERANCE = sa.specs.Tolerance(
    units='dB', rtol=1e-6, on_peak=sa.specs.ErrorBound(rms=1e-3, peak=1e-2)
)


def recording_tolerance(seen):
    def tolerance(capture, spec, **kwargs):
        seen.append((capture, spec, kwargs))
        return TOY_TOLERANCE

    return tolerance


@pytest.mark.parametrize(
    ('declared', 'group', 'expected'),
    [
        ((False, False), ToyGroup(toy=ToySpec(), other_toy=OtherToySpec()), {}),
        (
            (False, True),
            ToyGroup(toy=ToySpec(), other_toy=OtherToySpec()),
            {'other_toy': TOY_TOLERANCE},
        ),
        ((True, True), ToyGroup(toy=ToySpec()), {'toy': TOY_TOLERANCE}),
    ],
    ids=['none_declared', 'one_declared', 'other_toy_not_in_group'],
)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_registry_tolerances_maps_the_declared_measurements_of_the_group(
    declared, group, expected
):
    tolerances = tuple(recording_tolerance([]) if d else None for d in declared)
    build_group_registry(None, None, tolerances=tolerances)

    assert register.group_tolerances(CAPTURE, group) == expected


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_registry_tolerances_pass_the_projected_capture_spec_and_keywords():
    seen = []
    build_group_registry(None, None, tolerances=(recording_tolerance(seen), None))
    group = ToyGroup(toy=ToySpec(nfft=4))

    register.group_tolerances(CAPTURE, group)
    register.group_tolerances(CAPTURE, group, array_backend='cupy', input_error=1e-4)

    projected = sa.specs.helpers.convert_spec_cached(sa.specs.Capture, CAPTURE)
    assert [(capture, spec) for capture, spec, _ in seen] == [
        (projected, ToySpec(nfft=4))
    ] * 2
    assert [kws for *_, kws in seen] == [
        {'array_backend': 'numpy', 'input_error': 0.0},
        {'array_backend': 'cupy', 'input_error': 1e-4},
    ]


# %% a validator that passes means the measurement runs

VALIDATED = [
    info
    for info in register.registry.measurements.values()
    if info.validate is not None
]
VALIDATED_IDS = [info.name for info in VALIDATED]
# the SSS correlators share the PSS validator and search all 1008 cell ids per
# accepted example, so the PSS measurements alone draw from the shared domain
OTHERS = [info for info in VALIDATED if 'sss' not in info.name]


def test_every_validated_measurement_has_a_strategy():
    """every measurement with a validator has a domain in `VALIDATOR_DOMAINS`, and no
    domain names a measurement without a validator."""
    assert set(VALIDATOR_DOMAINS) == set(VALIDATED_IDS)


def check_accepted_pair_runs(info, data):
    """draw a (capture, spec) pair for `info`, with a radio context for a cellular
    measurement, and fail the test when the validator accepts the draw but the
    measurement raises on white noise.

    `Sweep.__post_init__` runs the validators on every capture before acquisition, so
    the measurement must not raise `ValueError`, `IndexError`, or `TypeError` for an
    accepted pair. The function returns without a check when the validator rejects
    the pair.
    """
    capture, spec, *context = data.draw(VALIDATOR_DOMAINS[info.name], label=info.name)
    radio = context[0] if context else None
    group = sa.specs.BuiltinAnalyses(**{info.name: spec})
    try:
        register.validate_group(capture, group, radio)
    except SpecValidationError:
        return

    ports = 2 if isinstance(spec, sa.specs.SpectrogramHistogramRatio) else 1
    iq = sa.testing.circular_awgn(
        capture.duration, capture.sample_rate, power=1.0, ports=ports
    )
    try:
        info.func(iq, capture, as_xarray=False, radio=radio, **spec.to_dict())
    except (ValueError, IndexError, TypeError) as ex:
        pytest.fail(
            f'{info.name} accepted {capture!r} with {spec!r} and {radio!r} but '
            f'raised {ex!r}'
        )


@pytest.mark.parametrize('info', OTHERS, ids=[i.name for i in OTHERS])
@given(data=st.data())
# the domains are finite `sampled_from` draws that 20 examples per measurement cover;
# 50 cost 0.9 s over the 12 measurements
@settings(max_examples=20)
def test_a_validator_that_passes_means_the_measurement_runs(info, data):
    check_accepted_pair_runs(info, data)


FS = 1.024e6
NFFT = 8
SAMPLES = 64
SPG = {'window': 'boxcar', 'frequency_resolution': FS / NFFT}

# (capture, spec, the spec or capture field that the message must name). Every
# registered validator raises a bare ValueError, which `validation_path` replaces in
# `validate_group` by a `SpecValidationError` at the measurement key. One row names a
# capture field and one a spec field. The per-measurement rejection tables are in the
# test_analysis_measurements_* modules.
REJECTED = {
    'spectrogram_shorter_than_nfft': (
        capture_of(NFFT - 1, FS),
        sa.specs.Spectrogram(**SPG),
        'duration',
    ),
    'psd_unknown_statistic': (
        capture_of(SAMPLES, FS),
        sa.specs.PowerSpectralDensity(**SPG, time_statistic=('mean', 'bogus')),
        'time_statistic',
    ),
}


@pytest.mark.parametrize('case', list(REJECTED), ids=list(REJECTED))
def test_validator_rejects_at_the_analysis_path_naming_the_field(case):
    """for a pair rejected by the registered validator, the path of the
    `SpecValidationError` starts with the measurement key under `$.analysis`, and the
    message names the rejected spec or capture field."""
    capture, spec, field = REJECTED[case]
    name = register.registry.measurements[type(spec)].name
    group = sa.specs.BuiltinAnalyses(**{name: spec})

    with pytest.raises(SpecValidationError) as excinfo:
        register.validate_group(capture, group)

    assert excinfo.value.path[:2] == ('.analysis', f'.{name}')
    assert str(excinfo.value).startswith(f'$.analysis.{name}')
    assert field in excinfo.value.message


# %% the contract shared by every measurement

CONTRACT_FS = 210e3
CONTRACT_SCS = 15e3
CONTRACT_DETECTOR_PERIOD = Fraction(1, 10000)
CONTRACT_CAPTURE = sa.specs.Capture(
    duration=4e-3, sample_rate=CONTRACT_FS, analysis_bandwidth=150e3
)

# 4 ms at 210 kHz is 1 discovery period of 56 symbols at 15 kHz subcarriers and a
# whole number of detector and cyclic periods. The first 28 symbols are the SSB burst
# set.
CONTRACT_SPECS = (
    sa.specs.Spectrogram(window='hamming', frequency_resolution=7.5e3),
    sa.specs.PowerSpectralDensity(window='hamming', frequency_resolution=7.5e3),
    sa.specs.Cellular5GNRSSBSpectrogram(
        subcarrier_spacing=CONTRACT_SCS,
        sample_rate=CONTRACT_FS / 2,
        discovery_periodicity=CONTRACT_CAPTURE.duration,
    ),
    sa.specs.ChannelPowerTimeSeries(detector_period=CONTRACT_DETECTOR_PERIOD),
    sa.specs.CyclicChannelPower(
        cyclic_period=1e-3, detector_period=CONTRACT_DETECTOR_PERIOD
    ),
    sa.specs.IQWaveform(),
    sa.specs.ChannelPowerHistogram(
        detector_period=CONTRACT_DETECTOR_PERIOD, **POWER_BINS
    ),
    sa.specs.SpectrogramHistogram(
        window='hamming', frequency_resolution=7.5e3, **POWER_BINS
    ),
    sa.specs.SpectrogramHistogramRatio(
        window='hamming', frequency_resolution=7.5e3, **POWER_BINS
    ),
    sa.specs.CellularResourcePowerHistogram(
        window='hamming', subcarrier_spacing=CONTRACT_SCS, **POWER_BINS
    ),
)

SPEC_IDS = [type(spec).__name__ for spec in CONTRACT_SPECS]


def measure(spec, as_xarray):
    """return the `AnalysisInfo` registered for `type(spec)` and the value that the
    measurement returns for a unit tone over `CONTRACT_CAPTURE`, acquired in mW."""
    info = register.registry.measurements[type(spec)]
    ports = 2 if isinstance(spec, sa.specs.SpectrogramHistogramRatio) else 1
    x = sa.testing.tone(
        CONTRACT_CAPTURE.duration, CONTRACT_CAPTURE.sample_rate, ports=ports
    )
    iq = sa.AcquiredIQ(x, CONTRACT_CAPTURE, power_units='mW', dynamic_range_dB=None)
    return info, info.func(iq, CONTRACT_CAPTURE, as_xarray=as_xarray, **spec.to_dict())


@pytest.mark.parametrize('spec', CONTRACT_SPECS, ids=SPEC_IDS)
def test_measurement_dtype_and_dims(spec):
    info, da = measure(spec, as_xarray=True)

    assert da.dtype == info.dtype
    assert da.dims == ('port',) + info.dims
    uncoordinated = {
        register.registry.dimensions[func].name for func in info.dimension_funcs
    }
    assert set(da.coords) == set(info.dims) - uncoordinated


@pytest.mark.parametrize('spec', CONTRACT_SPECS, ids=SPEC_IDS)
def test_measurement_attrs(spec):
    """the registered attrs and every spec field reach the DataArray attrs. A saved
    zarr store identifies a measurement through those attrs."""
    info, da = measure(spec, as_xarray=True)

    for name, value in info.attrs.items():
        if name == 'units':
            value = sw.units.resolve_power_units(value, 'mW')
        assert da.attrs[name] == value

    # the wrapper decodes the keywords into a spec before calling, so the attrs are
    # the validated field values rather than the ones passed in
    for name, value in spec.validate().to_dict().items():
        assert da.attrs[name] == value


@pytest.mark.parametrize('spec', CONTRACT_SPECS, ids=SPEC_IDS)
def test_registered_power_units_are_form_tokens(spec):
    """a registered or returned `units` that resolves to a power family is declared
    as a form token, never as a literal family."""
    info, (_, body_attrs) = measure(spec, as_xarray=False)
    for attrs, what in [(info.attrs, info.name), (body_attrs, f'{info.name} body')]:
        units = attrs.get('units')
        if not isinstance(units, str):
            continue
        resolved = sw.units.resolve_power_units(units, 'mW')
        if sw.units.power_family(resolved) is not None:
            assert sw.units.has_power_form(units), what
    for factory in info.coord_factories:
        coord_info = register.registry.coordinates[factory]
        units = coord_info.attrs.get('units')
        if isinstance(units, str) and sw.units.power_family(units) is not None:
            raise AssertionError(f'{coord_info.name} declares the literal {units!r}')


@pytest.mark.parametrize('spec', CONTRACT_SPECS, ids=SPEC_IDS)
def test_absolute_power_outputs_name_their_noise_bandwidth(spec):
    """every output and power-bin coordinate in a power family (`power_family` is not
    None) has a `noise_bandwidth` (Hz), `units` without a bandwidth, and a
    `standard_name` without a parenthesized suffix. The outputs with the
    per-capture `analysis_bandwidth` as noise bandwidth set no `noise_bandwidth`.
    Ratios in dB set no `noise_bandwidth`."""
    info, da = measure(spec, as_xarray=True)

    def check(attrs, what):
        units = attrs.get('units')
        if str(what) in sa.lib.io._CAPTURE_BANDWIDTH_NAMES:
            assert 'noise_bandwidth' not in attrs, what
        elif isinstance(units, str) and sw.units.power_family(units) is not None:
            assert isinstance(attrs.get('noise_bandwidth'), float), what
            assert attrs['noise_bandwidth'] > 0, what
            assert 'dBm/' not in units, what
            assert '(' not in attrs.get('standard_name', ''), what
        elif units == 'dB':
            assert 'noise_bandwidth' not in attrs, what

    check(da.attrs, info.name)
    for name in da.coords:
        if str(name).endswith('_power_bin'):
            check(da[name].attrs, name)
            assert ('noise_bandwidth' in da[name].attrs) == (
                'noise_bandwidth' in da.attrs
            ), name


@pytest.mark.parametrize('spec', CONTRACT_SPECS, ids=SPEC_IDS)
def test_measurement_geometry_matches_the_measured_dataarray(spec):
    """the dims, shape, coordinate values, and coordinate attrs that a sink computes
    from ``(capture, spec)`` before any acquisition equal those of the measured
    DataArray."""
    info, da = measure(spec, as_xarray=True)
    spec = spec.validate()

    assert dataarrays.measurement_dims(info) == da.dims[1:]
    assert dataarrays.measurement_shape(info, CONTRACT_CAPTURE, spec) == da.shape[1:]

    coords = dataarrays.measurement_coords(info, CONTRACT_CAPTURE, spec, 'mW')
    assert set(coords) == set(da.coords)
    for name, (values, attrs) in coords.items():
        assert values.dtype == da[name].dtype, name
        assert np.array_equal(
            values, da[name].values, equal_nan=values.dtype.kind in 'fc'
        ), name
        assert attrs == da[name].attrs, name


# the only measurement without a validator: iq_waveform clamps the start/stop bounds
# into the capture rather than rejecting an out-of-range bound
NO_VALIDATOR = {'iq_waveform'}


def test_every_measurement_has_a_validator():
    """`validate_group` does not check a measurement registered without `validate=`,
    so every registered measurement has a validator or is named in `NO_VALIDATOR`."""
    missing = {
        info.name
        for info in register.registry.measurements.values()
        if info.validate is None
    } - NO_VALIDATOR

    assert missing == set()
    assert NO_VALIDATOR <= {
        info.name for info in register.registry.measurements.values()
    }


CONTRACT_TOLERANCE_SPECS = [
    s
    for s in CONTRACT_SPECS
    if register.registry.measurements[type(s)].tolerance is not None
]
CONTRACT_TOLERANCE_IDS = [type(spec).__name__ for spec in CONTRACT_TOLERANCE_SPECS]


@pytest.mark.parametrize('spec', CONTRACT_TOLERANCE_SPECS, ids=CONTRACT_TOLERANCE_IDS)
def test_registered_tolerance_is_a_dB_budget_that_grows_with_input_error(spec):
    """the registered budget bounds a level in dB with a peak at or above the rms.
    An amplitude error in the IQ widens both."""
    exact = registered_tolerance(CONTRACT_CAPTURE, spec, input_error=0.0)
    assert isinstance(exact, sa.specs.Tolerance)
    assert exact.units == 'dB'
    # iq_waveform copies the input, so the exact-input bound of iq_waveform is 0
    assert exact.on_peak.peak >= exact.on_peak.rms >= 0

    perturbed = registered_tolerance(CONTRACT_CAPTURE, spec, input_error=1e-4)
    assert perturbed.on_peak.rms > exact.on_peak.rms
    assert perturbed.on_peak.peak > exact.on_peak.peak


# %% check_group_fields and check_group_registered


class SubsetGroup(
    sa.specs.AnalysisGroup, frozen=True, kw_only=True, omit_defaults=True
):
    toy: Optional[ToySpec] = None


class RenamedGroup(
    sa.specs.AnalysisGroup, frozen=True, kw_only=True, omit_defaults=True
):
    renamed: Optional[ToySpec] = None


class KeptDefaultsGroup(sa.specs.AnalysisGroup, frozen=True, kw_only=True):
    toy: Optional[ToySpec] = None
    other_toy: Optional[OtherToySpec] = None


class NotOptionalGroup(
    sa.specs.AnalysisGroup, frozen=True, kw_only=True, omit_defaults=True
):
    toy: ToySpec = ToySpec()
    other_toy: Optional[OtherToySpec] = None


TOY_FIELDS = {'toy': ToySpec, 'other_toy': OtherToySpec}


def check_fields(group, expected=TOY_FIELDS):
    return register.check_group_fields(group, expected)


def check_registered(group, *, both=True):
    """run `check_group_registered` on `group` with `ToySpec` registered, and
    `OtherToySpec` when `both`."""
    if both:
        build_group_registry(None, None)
    else:
        build_registry()
    return register.check_group_registered(group)


# (check, the TypeError message a rejection must match, or None when accepted). Only a
# group with ``omit_defaults=True`` omits the disabled measurements from `to_dict` and
# the saved attrs, so both checks reject a group without it.
GROUP_CHECKS = {
    'fields_match': (lambda: check_fields(ToyGroup), None),
    'fields_missing': (
        lambda: check_fields(ToyGroup, {**TOY_FIELDS, 'third': ToySpec}),
        r"missing fields \['third'\]",
    ),
    'fields_unregistered': (
        lambda: check_fields(ToyGroup, {'toy': ToySpec}),
        r"unregistered fields \['other_toy'\]",
    ),
    'fields_wrong_type': (
        lambda: check_fields(
            ToyGroup, {'toy': OtherToySpec, 'other_toy': OtherToySpec}
        ),
        r"wrong spec type \['toy'\]",
    ),
    'fields_not_optional': (lambda: check_fields(NotOptionalGroup), 'Optional'),
    'fields_without_omit_defaults': (
        lambda: check_fields(KeptDefaultsGroup),
        'omit_defaults',
    ),
    'registered_match': (lambda: check_registered(ToyGroup), None),
    'registered_subset': (lambda: check_registered(SubsetGroup), None),
    'registered_unregistered_type': (
        lambda: check_registered(ToyGroup, both=False),
        'other_toy: OtherToySpec is not a registered',
    ),
    'registered_renamed_field': (
        lambda: check_registered(RenamedGroup),
        "renamed must be named 'toy'",
    ),
    'registered_not_optional': (lambda: check_registered(NotOptionalGroup), 'Optional'),
    'registered_without_omit_defaults': (
        lambda: check_registered(KeptDefaultsGroup),
        'omit_defaults',
    ),
}


@pytest.mark.parametrize('case', list(GROUP_CHECKS), ids=list(GROUP_CHECKS))
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_group_checks_accept_matching_groups_and_name_the_rejected_field(case):
    check, match = GROUP_CHECKS[case]
    if match is None:
        assert check() is None
    else:
        with pytest.raises(TypeError, match=match):
            check()


def test_registry_and_any_analysis_agree():
    """the condition checked at the import of `striqt.analysis.measurements`: each
    registered measurement has a `BuiltinAnalyses` field with the same name and spec
    type, and `BuiltinAnalyses` has no other field."""
    expected = {
        info.name: spec_type
        for spec_type, info in register.registry.measurements.items()
    }
    register.check_group_fields(sa.specs.BuiltinAnalyses, expected)
    assert set(sa.specs.BuiltinAnalyses.__struct_fields__) == set(expected)


def test_trigger_registry_and_any_signal_trigger_agree():
    expected = {
        info.name: info.meas_spec_type
        for key, info in register.registry.signal_trigger.items()
        if isinstance(key, str)
    }
    register.check_group_fields(sa.specs.BuiltinTriggers, expected)
    triggers = set(sa.specs.BuiltinTriggers.__struct_fields__)
    assert triggers <= set(sa.specs.BuiltinAnalyses.__struct_fields__)


# %% KwArgCache


def build_counting_cache(maxsize=4):
    """return a `KwArgCache` keyed on `nfft`, the wrapped function, and the list of
    ``(id(iq), nfft)`` calls the function records."""
    cache = register.KwArgCache(['nfft'], maxsize=maxsize)
    calls = []

    @cache.apply
    def helper(iq, capture, *, nfft):
        calls.append((id(iq), nfft))
        return np.zeros(nfft)

    return cache, helper, calls


def test_kwargcache_hits_on_the_same_array_and_keywords():
    cache, helper, calls = build_counting_cache()
    x = np.ones((1, 4))

    with cache:
        first = helper(x, CAPTURE, nfft=8)
        second = helper(x, CAPTURE, nfft=8)

    assert second is first
    assert len(calls) == 1


def test_kwargcache_misses_on_a_different_array_with_the_same_keywords():
    cache, helper, calls = build_counting_cache()
    x = np.ones((1, 4))
    y = x.copy()

    with cache:
        helper(x, CAPTURE, nfft=8)
        helper(y, CAPTURE, nfft=8)

    assert [iq_id == id(y) for iq_id, _ in calls] == [False, True]


def test_kwargcache_holds_the_array_until_exit():
    cache, helper, _ = build_counting_cache()
    x = np.ones((1, 4))
    ref = weakref.ref(x)

    with cache:
        helper(x, CAPTURE, nfft=8)
        del x
        assert ref() is not None

    assert ref() is None


def test_kwargcache_holds_several_keyword_values():
    """results for 2 keyword values alternate without recomputation"""
    cache, helper, calls = build_counting_cache()
    x = np.ones((1, 4))

    with cache:
        first = helper(x, CAPTURE, nfft=8)
        helper(x, CAPTURE, nfft=16)
        assert helper(x, CAPTURE, nfft=8) is first

    assert [nfft for _, nfft in calls] == [8, 16]


def test_kwargcache_maxsize_evicts_the_oldest_entry():
    cache, helper, calls = build_counting_cache(maxsize=1)
    x = np.ones((1, 4))

    with cache:
        helper(x, CAPTURE, nfft=8)
        helper(x, CAPTURE, nfft=16)
        helper(x, CAPTURE, nfft=8)

    assert [nfft for _, nfft in calls] == [8, 16, 8]


# %% registration keywords


@pytest.mark.parametrize('given', ['standard_name', 'long_name'])
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_registration_requires_both_names(given):
    with pytest.raises(TypeError):
        register.measurement(ToySpec, dtype='float32', **{given: 'Toy'})  # ty: ignore[missing-argument]


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_registered_attrs_are_the_names_and_units():
    """the attrs of a registration are `standard_name` and `long_name`, with `units`
    only when `units` is given."""
    registry = register.registry

    @register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dimension()],
    )
    def toy(iq, capture, **kwargs):
        return np.zeros((1, 2), dtype='float32')

    @register.measurement(
        OtherToySpec,
        dtype='float32',
        standard_name='Other toy',
        long_name='Other toy',
        units=sa.units.DB_POWER,
        coord_factories=[toy_dimension('other')],
    )
    def other_toy(iq, capture, **kwargs):
        return np.zeros((1, 2), dtype='float32')

    assert registry.measurements[ToySpec].attrs == {
        'standard_name': 'Toy',
        'long_name': 'Toy',
    }
    assert registry.measurements[OtherToySpec].attrs == {
        'standard_name': 'Other toy',
        'long_name': 'Other toy',
        'units': sa.units.DB_POWER,
    }
    assert registry.measurements[ToySpec].name == 'toy'
    assert registry.measurements[OtherToySpec].name == 'other_toy'


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_coordinate_registration_names_itself_and_keeps_its_units():
    @register.coordinates(dtype='float64', standard_name='Toy lag', units='s')
    def toy_lag(capture, spec):
        return np.arange(2.0)

    info = register.registry.coordinates[toy_lag]
    assert info.name == 'toy_lag'
    assert info.dims == ('toy_lag',)
    assert info.attrs == {'standard_name': 'Toy lag', 'units': 's'}
    with pytest.raises(KeyError):
        register.coordinates(dtype='float64', standard_name='Again')(toy_lag)


# %% hooks= on measurement registration: the change applied to the output


class KeepBitsToySpec(sa.specs.Analysis, frozen=True, kw_only=True):
    keepbits: Optional[int] = 14


class MarginToySpec(sa.specs.Analysis, frozen=True, kw_only=True):
    resolution_margin: Optional[float] = 20


ROUNDING_X = ((np.arange(8) + 1) / 3 * (1 - 0.7j)).astype('complex64').reshape(1, 8)


class RecordingHooks(register.MeasurementHooks):
    """measurement hooks with a recording `output`."""

    calls: ClassVar[list] = []
    """the ``(iq, spec, data, attrs)`` arguments of each `output` call"""

    def output(self, iq, spec, data, attrs):
        """round `data` to ``spec.keepbits`` mantissa bits and set the `mantissa_bits`
        attr to that count, for a count that is not None."""
        self.calls.append((iq, spec, data, attrs))
        if spec.keepbits is None:
            return data, attrs
        rounded = sw.round_mantissa(data, spec.keepbits)
        return rounded, {**attrs, 'mantissa_bits': spec.keepbits}


@pytest.fixture
def recording_hooks():
    RecordingHooks.calls.clear()
    yield RecordingHooks()
    RecordingHooks.calls.clear()


def build_output_toy(spec_type, hooks=register.DEFAULT_HOOKS):
    body_attrs = {'extra': 1}

    @register.measurement(
        spec_type,
        dtype='complex64',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dimension(size=8)],
        hooks=hooks,
    )
    def toy(x, capture, **kwargs):
        return x, body_attrs

    return toy, body_attrs


def rounding_iq(dynamic_range_dB=74):
    return sa.AcquiredIQ(
        x=ROUNDING_X,
        capture=CAPTURE,
        power_units='a.u.',
        dynamic_range_dB=dynamic_range_dB,
    )


@pytest.mark.parametrize('as_xarray', [False, 'delayed', True], ids=repr)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_the_wrapper_returns_the_array_and_attrs_of_the_output_hook(
    as_xarray, recording_hooks
):
    toy, body_attrs = build_output_toy(KeepBitsToySpec, recording_hooks)
    iq = rounding_iq()

    ret = toy(iq, CAPTURE, as_xarray=as_xarray)

    if as_xarray is False:
        data, attrs = ret
    elif as_xarray == 'delayed':
        data, attrs = ret.result, ret.attrs
    else:
        data, attrs = ret.values, ret.attrs
    ((hook_iq, hook_spec, hook_data, hook_attrs),) = recording_hooks.calls
    assert hook_iq is iq
    assert hook_spec == KeepBitsToySpec()
    assert hook_data is ROUNDING_X
    assert hook_attrs == {'extra': 1}
    assert np.array_equal(data, sw.round_mantissa(ROUNDING_X, 14))
    assert not np.array_equal(data, ROUNDING_X)
    assert attrs['mantissa_bits'] == 14
    assert attrs['extra'] == 1
    assert body_attrs == {'extra': 1}


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_the_output_hook_receives_a_bare_array(recording_hooks):
    toy, _ = build_output_toy(KeepBitsToySpec, recording_hooks)

    data, attrs = toy(ROUNDING_X, CAPTURE, as_xarray=False, keepbits=None)

    ((hook_iq, _, _, _),) = recording_hooks.calls
    assert hook_iq is ROUNDING_X
    assert data is ROUNDING_X
    assert attrs == {'extra': 1}


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_the_default_hooks_return_the_output_of_the_function():
    toy, _ = build_output_toy(MarginToySpec)

    data, attrs = toy(rounding_iq(), CAPTURE, as_xarray=False)

    assert data is ROUNDING_X
    assert attrs == {'extra': 1}
    assert not register.DEFAULT_HOOKS.rounds_output(MarginToySpec())


# %% the output dims declared by coord_factories= on measurement registration


DIMS_DATA = np.arange(6, dtype='float32').reshape(1, 2, 3)


def register_half_steps(name='aa', dims=None):
    """register a coordinate factory `name` along `dims` with the values 0 s and
    0.5 s, and return the factory."""

    def half_steps(capture, spec):
        return 0.5 * np.arange(2.0)

    half_steps.__name__ = name
    return register.coordinates(
        dtype='float64', standard_name='Half steps', units='s', dims=dims
    )(half_steps)


def register_dims_toy(coord_factories, data=DIMS_DATA):
    """register a `ToySpec` measurement that returns `data`."""

    @register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=coord_factories,
    )
    def toy(iq, capture, **kwargs):
        return data

    return toy


@pytest.mark.parametrize('order', [('aa', 'bb'), ('bb', 'aa')], ids='_'.join)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_the_output_dims_follow_the_order_of_coord_factories(order):
    entries = {'aa': register_half_steps(), 'bb': toy_dimension('bb', size=3)}
    data = DIMS_DATA if order == ('aa', 'bb') else DIMS_DATA.transpose(0, 2, 1)
    toy = register_dims_toy([entries[name] for name in order], data)

    da = toy(np.zeros((1, 100), dtype='complex64'), CAPTURE)

    assert da.dims == ('port', *order)
    assert set(da.coords) == {'aa'}
    assert np.array_equal(da['aa'].values, [0.0, 0.5])
    assert np.array_equal(da.values, data)


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_registration_rejects_an_unregistered_coord_factories_entry():
    def unregistered(capture, spec):
        return 3

    with pytest.raises(TypeError):
        register_dims_toy([register_half_steps(), unregistered])


@pytest.mark.parametrize(
    'order',
    [('alias', 'bb'), ('bb', 'alias'), ('bb', 'bb')],
    ids=['after a coordinate', 'before a coordinate', 'listed twice'],
)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_registration_rejects_a_dimension_function_for_a_declared_dim(order):
    entries = {
        'alias': register_half_steps('alias', dims='bb'),
        'bb': toy_dimension('bb'),
    }

    with pytest.raises(ValueError, match="'bb'"):
        register_dims_toy([entries[name] for name in order])


@pytest.mark.parametrize(
    ('first', 'second'),
    [
        (register_half_steps, toy_dimension),
        (toy_dimension, toy_dimension),
        (toy_dimension, register_half_steps),
    ],
    ids=[
        'dimension after coordinate',
        'dimension after dimension',
        'coordinate after dimension',
    ],
)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_coordinate_and_a_dimension_cannot_share_a_name(first, second):
    first('aa')

    with pytest.raises(KeyError):
        second('aa')


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_dimension_registration_names_itself_and_returns_the_function():
    def toy_rows(capture, spec):
        return 3

    assert register.dimension(toy_rows) is toy_rows
    assert register.registry.dimensions[toy_rows].name == 'toy_rows'


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_dimension_lengths_come_from_the_capture_and_the_spec():
    """the length of a dimension without a coordinate is the return value of the
    dimension function for ``(capture, spec)``."""

    @register.dimension
    def bb(capture, spec):
        return spec.nfft + round(capture.duration * capture.sample_rate)

    register_dims_toy([register_half_steps(), bb])
    info = register.registry.measurements[ToySpec]
    capture = sa.specs.Capture(duration=4e-6, sample_rate=1e6)

    assert dataarrays.measurement_dim_sizes(info, capture, ToySpec(nfft=3)) == {'bb': 7}
    assert dataarrays.measurement_shape(info, capture, ToySpec(nfft=3)) == (2, 7)
    assert dataarrays.measurement_shape(info, capture, ToySpec(nfft=5)) == (2, 9)


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_body_that_returns_another_length_along_a_dimension_is_rejected():
    toy = register_dims_toy([register_half_steps(), toy_dimension('bb', size=4)])

    with pytest.raises(ValueError, match="'bb'"):
        toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, as_xarray=True)


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_coordinate_named_differently_from_its_dim_is_built():
    @register.coordinates(dtype='float64', standard_name='Alias', dims='aa')
    def alias(capture, spec):
        return 0.5 * np.arange(2.0)

    @register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[alias],
    )
    def toy(iq, capture, **kwargs):
        return DIMS_DATA[:, :, 0]

    da = toy(np.zeros((1, 100), dtype='complex64'), CAPTURE)

    assert da.dims == ('port', 'aa')
    assert da['alias'].dims == ('aa',)
    assert np.array_equal(da['alias'].values, [0.0, 0.5])


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_coordinate_with_2_dims_is_built():
    grid = np.arange(6.0).reshape(2, 3)

    @register.coordinates(dtype='float64', standard_name='Grid', dims=('aa', 'bb'))
    def grid_label(capture, spec):
        return grid

    toy = register_dims_toy([grid_label])
    da = toy(np.zeros((1, 100), dtype='complex64'), CAPTURE)

    assert da.dims == ('port', 'aa', 'bb')
    assert da['grid_label'].dims == ('aa', 'bb')
    assert np.array_equal(da['grid_label'].values, grid)


# %% generated docstrings

MEASUREMENT_DOC_TEMPLATE = """summary.

    Output:
        - Array dtype: {dtype}
        - Dimensions: {dims}
        - Coordinates: {coords}
        - Attributes: {attrs}
          * `noise_bandwidth`: a hand-written item after the generated ones

    A literal {dB} form field survives.

    Args:
    {args}
    """


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_measurement_docstring_fills_dims_and_coords_in_place():

    @register.coordinates(dtype='float64', standard_name='Toy lag', units='s')
    def toy_lag(capture, spec):
        """time from the start,
        in steps of `period`.

        Returns:
            attrs that the registry does not render
        """
        return np.arange(2.0)

    @register.coordinates(
        dtype='float32', standard_name='Bare axis', units=sa.units.DB_POWER
    )
    def bare(capture, spec):
        return np.arange(2.0, dtype='float32')

    def toy(iq, capture, **kwargs):
        return np.zeros((1, 2, 2, 2), dtype='float32')

    toy.__doc__ = MEASUREMENT_DOC_TEMPLATE
    wrapped = register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        units=sa.units.DB_POWER,
        coord_factories=[toy_lag, toy_dimension('depth'), bare],
    )(toy)
    doc = wrapped.__doc__

    for placeholder in ('{dtype}', '{dims}', '{coords}', '{attrs}', '{args}'):
        assert placeholder not in doc
    assert '- Array dtype: float32' in doc
    assert '- Dimensions: `port`, `toy_lag`, `depth`, `bare`' in doc
    # a dimension without a coordinate has no item in the coordinate list
    assert '* `depth`' not in doc
    # the first paragraph of the factory docstring, whitespace collapsed
    assert '* `toy_lag` (float64, s): time from the start, in steps of `period`' in doc
    # a factory without a docstring is rendered as its standard_name, and a power
    # form as the calibrated unit
    assert '* `bare` (float32, dBm when calibrated): Bare axis' in doc
    assert 'attrs that the registry does not render' not in doc
    units_item = '* `units`: power units based on acquisition (dBm when calibrated)'
    assert units_item in doc
    # the generated items precede the hand-written ones
    assert doc.index(units_item) < doc.index('* `noise_bandwidth`:')
    assert 'A literal {dB} form field survives.' in doc
    assert 'Args:' in doc
    assert 'iq (Array or AcquiredIQ)' in doc
    assert 'nfft (int)' in doc


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_measurement_docstring_with_a_dimension_and_no_coordinate_factories():

    def toy(iq, capture, **kwargs):
        return np.zeros((1, 2), dtype='float32')

    toy.__doc__ = (
        'summary.\n\n    - Dimensions: {dims}\n    - Coordinates: {coords}\n'
        '    - Attributes: {attrs}\n'
    )
    wrapped = register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dimension()],
    )(toy)

    assert '- Dimensions: `port`, `toy`' in wrapped.__doc__
    assert '- Coordinates: none' in wrapped.__doc__
    assert '- Attributes:' in wrapped.__doc__
    assert '{attrs}' not in wrapped.__doc__


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_measurement_without_a_docstring_gets_the_args_section():

    @register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dimension()],
    )
    def toy(iq, capture, **kwargs):
        return np.zeros((1, 2), dtype='float32')

    assert toy.__doc__.startswith('Args:')
    assert 'iq (Array or AcquiredIQ)' in toy.__doc__
    assert 'nfft (int)' in toy.__doc__


# %% striqt.analysis.register decorators
def test_register_decorators_write_to_the_default_registry(
    isolated_analysis_registry,
):
    """each `sa.register` decorator writes to `register.registry`, and
    `hint_keywords(ToySpec)` returns the decorated function unchanged"""
    registry = isolated_analysis_registry

    @sa.register.coordinates(dtype='float32', standard_name='Toy lag', units='s')
    def toy_lag(capture, spec):
        return np.arange(2, dtype='float32')

    @sa.register.signal_trigger(ToySpec, lag_coord_func=toy_lag)
    @sa.register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_lag],
        hooks=sa.register.UNALIGNED_HOOKS,
    )
    def toy(iq, capture, **kwargs):
        return np.zeros((1, 2), dtype='float32')

    assert registry is register.registry
    assert registry.coordinates[toy_lag].dims == ('toy_lag',)
    assert registry.measurements[ToySpec].name == 'toy'
    assert registry.signal_trigger['toy'].func is toy
    assert sa.register.hint_keywords(ToySpec)(toy) is toy

    trigger = sa.Trigger('toy', ToySpec())
    assert trigger.meas_info is registry.measurements[ToySpec]


def test_the_registry_object_is_not_in_the_public_namespace():
    assert sa.register.__name__ == 'striqt.analysis.register'
    assert not hasattr(sa, 'registry')
    for name in (
        'measurement',
        'coordinates',
        'dimension',
        'signal_trigger',
        'hint_keywords',
    ):
        assert getattr(sa.register, name) is getattr(register, name)
        assert getattr(sa.register, name).__name__ == name
    for name in (
        'KwArgCache',
        'MeasurementHooks',
        'DEFAULT_HOOKS',
        'UNFILTERED_HOOKS',
        'UNALIGNED_HOOKS',
        'MINIMUM_HOOKS',
    ):
        assert getattr(sa.register, name) is getattr(register, name)
