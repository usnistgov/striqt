"""striqt.analysis.lib.register: the registration decorators, the validation and
tolerance walks over an analysis group, and the dtype, dims, coords, and attrs that
every registered measurement sets on the returned DataArray.

A test that registers a toy measurement runs under `isolated_analysis_registry`.
"""

from __future__ import annotations

import weakref
from fractions import Fraction
from typing import ClassVar, Optional

import numpy as np
import pytest
from analysis_strategies import (
    CELL_FRAME,
    CELL_FS,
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


class ToySpec(sa.specs.Analysis):
    nfft: int = 8


class OtherToySpec(sa.specs.Analysis):
    scale: float = 1.0


class GainCapture(sa.specs.Capture):
    gain: float = 0.0


GAIN_CAPTURE = GainCapture(duration=1e-4, sample_rate=1e6, gain=10.0)


class ToyGroup(sa.specs.AnalysisGroup):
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
        ({'prefer_filtered': False, 'prefer_aligned': True}, (False, True)),
    ],
    ids=['default', 'unfiltered'],
)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_the_wrapper_hands_the_body_the_preprocessed_array(
    preferences: dict[str, bool], expected: tuple[bool, bool]
) -> None:
    _, toy, received = build_preference_registry(**preferences)
    x = np.arange(8, dtype='complex64').reshape(1, 8)
    iq = RecordingIQ(x=x, capture=CAPTURE, power_units='a.u.', dynamic_range_dB=None)

    toy(iq, CAPTURE, as_xarray=False)

    assert iq.preprocess.calls == [expected]
    (body_input,) = received
    assert np.array_equal(body_input, x + 1)


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_signal_trigger_rejects_a_measurement_that_prefers_aligned_input():
    registry, toy, _ = build_preference_registry(prefer_aligned=True)

    def lag(capture, spec):
        return np.arange(2)

    with pytest.raises(ValueError):
        register.signal_trigger(ToySpec, lag_coord_func=lag)(toy)
    assert 'toy' not in registry.signal_trigger


# %% registry contents under sw.util.snapshot_registries


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_registrations_removed_after_a_snapshot_can_be_registered_again() -> None:
    def lag(capture, spec):
        return np.arange(2)

    snapshot = sw.util.snapshot_registries()
    _, toy, _ = build_preference_registry(prefer_aligned=False)
    register.signal_trigger(ToySpec, lag_coord_func=lag)(toy)

    added = sw.util.added_to_registries(snapshot)
    assert added['analysis.measurements'] == [ToySpec]
    assert 'toy' in register.registry.names
    assert [func.__name__ for func in added['analysis.dimensions']] == ['toy']
    assert set(added['analysis.signal_trigger']) == {toy, 'toy'}

    sw.util.remove_from_registries(added)
    assert not any(sw.util.added_to_registries(snapshot).values())
    assert 'toy' not in register.registry.names

    # `register.signal_trigger` raises for a name that is still registered
    _, toy, _ = build_preference_registry(prefer_aligned=False)
    register.signal_trigger(ToySpec, lag_coord_func=lag)(toy)


# %% validate= on measurement registration


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_validate_receives_the_projected_capture_and_the_decoded_spec():
    seen = []

    def validate(capture, spec):
        seen.append((capture, spec))

    _, toy = build_registry(validate)
    x = np.zeros((1, 100), dtype='complex64')
    toy(x, GAIN_CAPTURE, as_xarray=False, nfft=16)

    ((capture, spec),) = seen
    assert type(capture) is sa.specs.Capture
    assert capture == sa.specs.Capture(duration=1e-4, sample_rate=1e6)
    assert spec == ToySpec(nfft=16)


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_validator_failure_skips_the_measurement_body():
    calls = []

    def validate(capture, spec):
        raise ValueError('no')

    _, toy = build_registry(validate, calls=calls)
    with pytest.raises(SpecValidationError):
        toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, as_xarray=False)

    assert calls == []


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_validator_failure_is_annotated_with_the_measurement_name() -> None:
    def validate(capture: sa.specs.Capture, spec: ToySpec) -> None:
        raise ValueError('nfft too large')

    _, toy = build_registry(validate)
    with pytest.raises(SpecValidationError) as excinfo:
        toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, as_xarray=False)

    assert excinfo.value.path == ('.toy',)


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


CELL_RADIO = sa.specs.CellularContext(ssb_frequency_offset=30e3, ssb_case='c')


@pytest.mark.parametrize(
    ('radio', 'context_type', 'expected'),
    [
        (None, sa.specs.CellularContext, sa.specs.CellularContext()),
        (CELL_RADIO, sa.specs.RadioContext, CELL_RADIO),
    ],
    ids=['none_as_subclass', 'subclass_as_base'],
)
def test_as_radio_context_returns_an_instance_of_the_context_type(
    radio, context_type, expected
):
    context = register.as_radio_context(radio, context_type)

    assert context == expected
    assert isinstance(context, context_type)
    if radio is not None:
        assert context is radio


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
    info = register.registry.measurements[ToySpec]
    dataarrays.measurement_shape(info, CAPTURE, ToySpec(), radio=CELL_RADIO)

    assert seen == [
        ('validate', CELL_RADIO),
        ('body', CELL_RADIO),
        ('coord', CELL_RADIO),
    ]


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_context_of_another_type_is_rejected_before_the_measurement_runs():
    seen = []
    toy = build_radio_registry(
        seen,
        radio_context=sa.specs.CellularContext,
        coord_context=sa.specs.CellularContext,
    )
    info = register.registry.measurements[ToySpec]

    with pytest.raises(TypeError):
        toy(np.zeros((1, 100), dtype='complex64'), CAPTURE, radio=RADIO)
    with pytest.raises(TypeError):
        dataarrays.measurement_coords(info, CAPTURE, ToySpec(), radio=RADIO)

    assert seen == []


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_validate_group_locates_a_context_of_another_type_at_the_measurement():
    seen = []
    build_radio_registry(seen, radio_context=sa.specs.CellularContext)

    with pytest.raises(SpecValidationError) as excinfo:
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
    with pytest.raises(TypeError):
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


# %% AnalysisInfo.evaluate


def build_attrs_toy(validate=None):
    body_kwargs = []

    @register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dimension()],
        validate=validate,
    )
    def toy(iq, capture, **kwargs):
        body_kwargs.append(kwargs)
        return np.full((1, 2), kwargs['nfft'], dtype='float32'), {
            'seen': kwargs['nfft']
        }

    return toy, register.registry.measurements[ToySpec], body_kwargs


@pytest.mark.parametrize('as_xarray', [False, 'delayed', True], ids=repr)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_evaluate_returns_the_result_of_the_wrapper_called_with_the_spec_fields(
    as_xarray,
):
    toy, info, body_kwargs = build_attrs_toy()
    x = np.zeros((1, 100), dtype='complex64')

    expected = toy(x, CAPTURE, as_xarray=as_xarray, nfft=16)
    actual = info.evaluate(x, CAPTURE, ToySpec(nfft=16), as_xarray)

    assert body_kwargs == [{'nfft': 16}, {'nfft': 16}]
    if as_xarray is True:
        assert actual.identical(expected)
    elif as_xarray == 'delayed':
        assert type(actual) is type(expected)
        assert np.array_equal(actual.result, expected.result)
        assert (actual.spec, actual.attrs, actual.info, actual.radio) == (
            expected.spec,
            expected.attrs,
            expected.info,
            expected.radio,
        )
    else:
        assert np.array_equal(actual[0], expected[0])
        assert actual[1] == expected[1] == {'seen': 16}


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_evaluate_rejects_what_the_wrapper_rejects():
    def validate(capture, spec):
        raise ValueError('nfft too large')

    toy, info, body_kwargs = build_attrs_toy(validate)
    x = np.zeros((1, 100), dtype='complex64')

    with pytest.raises(SpecValidationError) as from_wrapper:
        toy(x, CAPTURE, as_xarray=False)
    with pytest.raises(SpecValidationError) as from_evaluate:
        info.evaluate(x, CAPTURE, ToySpec(), False)
    with pytest.raises(ValueError) as from_as_xarray:
        info.evaluate(x, CAPTURE, ToySpec(), 'lazy')
    with pytest.raises(TypeError):
        info.evaluate(x, CAPTURE, ToySpec(), False, ToySpec())

    assert from_evaluate.value.path == from_wrapper.value.path == ('.toy',)
    # `SpecValidationError` is a subclass of `ValueError`
    assert type(from_as_xarray.value) is ValueError
    assert body_kwargs == []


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
def test_validate_group_runs_the_validators_of_the_group_on_the_projected_capture(
    toy_has_validator, group
):
    seen = []

    def recorder(name):
        return lambda capture, spec: seen.append((name, capture))

    build_group_registry(
        recorder('toy') if toy_has_validator else None, recorder('other_toy')
    )

    register.validate_group(GAIN_CAPTURE, group)

    ((name, capture),) = seen
    assert name == 'other_toy'
    assert type(capture) is sa.specs.Capture
    assert capture == sa.specs.Capture(duration=1e-4, sample_rate=1e6)


@pytest.mark.parametrize(
    ('raised', 'path'),
    [
        (ValueError('nfft must be even'), ('.analysis', '.toy')),
        (
            SpecValidationError('nfft must be even', ('.nfft',)),
            ('.analysis', '.toy', '.nfft'),
        ),
    ],
    ids=['value_error', 'located_error'],
)
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_validate_group_annotates_the_analysis_field_path(
    raised: ValueError, path: tuple[str, ...]
) -> None:
    def validate(capture: sa.specs.Capture, spec: ToySpec) -> None:
        raise raised

    build_group_registry(validate, None)
    group = ToyGroup(toy=ToySpec())

    with pytest.raises(sa.specs.ValidationError) as excinfo:
        register.validate_group(CAPTURE, group)

    assert excinfo.value.path == path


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
def test_group_tolerances_maps_the_declared_measurements_of_the_group(
    declared, group, expected
):
    tolerances = tuple(recording_tolerance([]) if d else None for d in declared)
    build_group_registry(None, None, tolerances=tolerances)

    assert register.group_tolerances(CAPTURE, group) == expected


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_group_tolerances_returns_a_dict_that_the_caller_may_change():
    build_group_registry(None, None, tolerances=(recording_tolerance([]), None))
    group = ToyGroup(toy=ToySpec(nfft=4))

    register.group_tolerances(CAPTURE, group).clear()

    assert register.group_tolerances(CAPTURE, group) == {'toy': TOY_TOLERANCE}


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_group_tolerances_pass_the_projected_capture_spec_and_keywords():
    seen = []
    build_group_registry(None, None, tolerances=(recording_tolerance(seen), None))
    group = ToyGroup(toy=ToySpec(nfft=4))

    register.group_tolerances(GAIN_CAPTURE, group)
    register.group_tolerances(
        GAIN_CAPTURE, group, array_backend='cupy', input_error=1e-4
    )

    projected = sa.specs.Capture(duration=1e-4, sample_rate=1e6)
    assert [type(capture) for capture, *_ in seen] == [sa.specs.Capture] * 2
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


def test_every_validated_measurement_has_a_strategy() -> None:
    assert set(VALIDATOR_DOMAINS) == set(VALIDATED_IDS)


def check_accepted_pair_runs(info, data):
    """draw a (capture, spec) pair for `info`, with a radio context for a cellular
    measurement, and fail the test when the validator accepts the draw but the
    measurement raises on white noise.

    The function returns without a check when the validator rejects the pair.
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


@pytest.mark.parametrize('info', VALIDATED, ids=VALIDATED_IDS)
@given(data=st.data())
# the domains are finite `sampled_from` draws that 20 examples per measurement cover;
# 50 cost 0.9 s over the 12 measurements
@settings(max_examples=20)
def test_a_validator_that_passes_means_the_measurement_runs(info, data):
    check_accepted_pair_runs(info, data)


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
    sa.specs.CellularResourcePowerHistogram(window='hamming', **POWER_BINS),
)

CONTRACT_FRAME_CAPTURE = capture_of(CELL_FRAME, CELL_FS)
CONTRACT_RADIO = sa.specs.CellularContext(subcarrier_spacing=CONTRACT_SCS)
CONTRACT_SSB = {
    'sample_rate': CELL_FS / 2,
    'discovery_periodicity': CONTRACT_FRAME_CAPTURE.duration,
}
CONTRACT_FRAME_SPECS = (
    sa.specs.Cellular5GNRPSSCorrelator(**CONTRACT_SSB),
    sa.specs.Cellular5GNPSSSync(**CONTRACT_SSB),
)
CONTRACT_SPECS += CONTRACT_FRAME_SPECS

SPEC_IDS = [type(spec).__name__ for spec in CONTRACT_SPECS]

# `cellular_cyclic_autocorrelation` has no entry in `CONTRACT_SPECS`, because the
# measurement returns `units` of mW without the `noise_bandwidth` attr required by
# `test_absolute_power_outputs_name_their_noise_bandwidth`.
NO_CONTRACT_SPEC = {'cellular_cyclic_autocorrelation'}


def test_contract_specs_span_the_registered_measurements() -> None:
    covered = {
        register.registry.measurements[type(spec)].name for spec in CONTRACT_SPECS
    }
    registered = {info.name for info in register.registry.measurements.values()}

    assert covered.isdisjoint(NO_CONTRACT_SPEC)
    assert covered | NO_CONTRACT_SPEC == registered


def contract_capture(spec: sa.specs.Analysis) -> sa.specs.Capture:
    if spec in CONTRACT_FRAME_SPECS:
        return CONTRACT_FRAME_CAPTURE
    return CONTRACT_CAPTURE


def measure(spec, as_xarray):
    info = register.registry.measurements[type(spec)]
    capture = contract_capture(spec)
    ports = 2 if isinstance(spec, sa.specs.SpectrogramHistogramRatio) else 1
    x = sa.testing.tone(capture.duration, capture.sample_rate, ports=ports)
    iq = sa.AcquiredIQ(x, capture, power_units='mW', dynamic_range_dB=None)
    radio = None if info.radio_context is None else CONTRACT_RADIO
    return info, info.func(
        iq, capture, as_xarray=as_xarray, radio=radio, **spec.to_dict()
    )


@pytest.mark.parametrize('spec', CONTRACT_SPECS, ids=SPEC_IDS)
def test_the_spec_decoded_by_the_wrapper_equals_the_spec_given_to_evaluate(spec):
    decoded = type(spec).from_dict(spec.to_dict())

    assert type(decoded) is type(spec)
    assert decoded == spec
    assert decoded.to_dict() == spec.to_dict()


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

    for name, value in spec.to_dict().items():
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

    assert dataarrays.measurement_dims(info) == da.dims[1:]
    capture = contract_capture(spec)
    radio = None if info.radio_context is None else CONTRACT_RADIO
    assert dataarrays.measurement_shape(info, capture, spec, radio) == da.shape[1:]

    coords = dataarrays.measurement_coords(info, capture, spec, 'mW', radio)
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
    capture = contract_capture(spec)
    exact = registered_tolerance(capture, spec, input_error=0.0, radio=CONTRACT_RADIO)
    assert isinstance(exact, sa.specs.Tolerance)
    assert exact.units == 'dB'
    # iq_waveform copies the input, so the exact-input bound of iq_waveform is 0
    assert exact.on_peak.peak >= exact.on_peak.rms >= 0

    perturbed = registered_tolerance(
        capture, spec, input_error=1e-4, radio=CONTRACT_RADIO
    )
    assert perturbed.on_peak.rms > exact.on_peak.rms
    assert perturbed.on_peak.peak > exact.on_peak.peak


# %% check_group_fields and check_group_registered


class SubsetGroup(sa.specs.AnalysisGroup):
    toy: Optional[ToySpec] = None


class RenamedGroup(sa.specs.AnalysisGroup):
    renamed: Optional[ToySpec] = None


class NotOptionalGroup(sa.specs.AnalysisGroup):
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


# (check, whether the check raises `TypeError`)
GROUP_CHECKS = {
    'fields_match': (lambda: check_fields(ToyGroup), False),
    'fields_wrong_type': (
        lambda: check_fields(
            ToyGroup, {'toy': OtherToySpec, 'other_toy': OtherToySpec}
        ),
        True,
    ),
    'fields_not_optional': (lambda: check_fields(NotOptionalGroup), True),
    'registered_subset': (lambda: check_registered(SubsetGroup), False),
    'registered_unregistered_type': (
        lambda: check_registered(ToyGroup, both=False),
        True,
    ),
    'registered_renamed_field': (lambda: check_registered(RenamedGroup), True),
}


@pytest.mark.parametrize('case', list(GROUP_CHECKS), ids=list(GROUP_CHECKS))
@pytest.mark.usefixtures('isolated_analysis_registry')
def test_group_checks_accept_matching_groups_and_reject_the_others(case: str) -> None:
    check, rejected = GROUP_CHECKS[case]
    if rejected:
        with pytest.raises(TypeError):
            check()
    else:
        assert check() is None


# %% measurements_by_name and spec_type_of


def test_measurements_by_name_follows_each_registration(
    isolated_analysis_registry,
) -> None:
    before = register.measurements_by_name()
    assert 'toy' not in before

    registry, _ = build_registry()

    by_name = register.measurements_by_name()
    assert by_name['toy'] is registry.measurements[ToySpec]
    assert by_name.keys() - before.keys() == {'toy'}
    assert 'toy' not in before


def test_spec_type_of_matches_the_wrapper_by_identity(
    isolated_analysis_registry,
) -> None:
    def unregistered(iq, capture, **kwargs):
        return np.zeros((1, 2), dtype='float32')

    _, toy = build_registry()

    assert register.spec_type_of(toy) is ToySpec
    assert register.spec_type_of(toy.__wrapped__) is None
    assert register.spec_type_of(unregistered) is None
    assert register.spec_type_of('toy') is None
    assert register.spec_type_of(sa.spectrogram) is sa.specs.Spectrogram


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
    cache, helper, calls = build_counting_cache()
    x = np.ones((1, 4))

    with cache:
        first = helper(x, CAPTURE, nfft=8)
        helper(x, CAPTURE, nfft=16)
        assert helper(x, CAPTURE, nfft=8) is first

    assert [nfft for _, nfft in calls] == [8, 16]


def test_kwargcache_keys_a_field_passed_by_position():
    cache = register.KwArgCache(['nfft'])

    @cache.apply
    def helper(iq, capture, nfft):
        return np.zeros(nfft)

    x = np.ones((1, 4))
    with cache:
        first = helper(x, CAPTURE, 8)
        assert helper(x, CAPTURE, 16).size == 16
        assert helper(x, CAPTURE, nfft=8) is first


def test_kwargcache_maxsize_evicts_the_oldest_entry():
    cache, helper, calls = build_counting_cache(maxsize=1)
    x = np.ones((1, 4))

    with cache:
        helper(x, CAPTURE, nfft=8)
        helper(x, CAPTURE, nfft=16)
        helper(x, CAPTURE, nfft=8)

    assert [nfft for _, nfft in calls] == [8, 16, 8]


def test_kwargcache_keeps_the_entries_until_the_outermost_exit():
    cache, helper, calls = build_counting_cache()
    x = np.ones((1, 4))
    ref = weakref.ref(x)

    with cache:
        helper(x, CAPTURE, nfft=8)
        with cache:
            helper(x, CAPTURE, nfft=8)
        assert cache.enabled
        helper(x, CAPTURE, nfft=8)
        del x
        assert ref() is not None

    assert len(calls) == 1
    assert not cache.enabled
    assert ref() is None


def test_kwargcache_is_cleared_when_an_exception_leaves_a_nested_entry():
    cache, helper, calls = build_counting_cache()
    x = np.ones((1, 4))
    ref = weakref.ref(x)

    def fail_in_nested_entry(x):
        with cache, cache:
            helper(x, CAPTURE, nfft=8)
            raise RuntimeError

    with pytest.raises(RuntimeError):
        fail_in_nested_entry(x)

    del x
    assert not cache.enabled
    assert ref() is None
    with cache:
        helper(np.ones((1, 4)), CAPTURE, nfft=8)
    assert len(calls) == 2


# %% cache_context


def register_cached_toy():
    cache, helper, calls = build_counting_cache()

    @register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dimension()],
        caches=cache,
    )
    def toy(iq, capture, **kwargs):
        helper(iq, capture, nfft=kwargs['nfft'])
        return np.zeros((1, 2), dtype='float32')

    return cache, helper, calls


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_nested_cache_context_leaves_the_entries_of_the_outer_context():
    cache, helper, calls = register_cached_toy()
    x = np.ones((1, 4))

    with register.cache_context(CAPTURE):
        helper(x, CAPTURE, nfft=8)
        with register.cache_context(CAPTURE):
            helper(x, CAPTURE, nfft=8)
            helper(x, CAPTURE, nfft=16)
        assert cache.enabled
        helper(x, CAPTURE, nfft=8)
        helper(x, CAPTURE, nfft=16)

    assert [nfft for _, nfft in calls] == [8, 16]
    assert not cache.enabled
    with cache:
        helper(x, CAPTURE, nfft=8)
    assert len(calls) == 3


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_nested_cache_context_restores_the_callback_of_the_outer_context():
    _, helper, _ = register_cached_toy()
    inner_capture = CAPTURE.replace(duration=2e-4)
    x = np.ones((1, 4))
    seen = []

    def callback(name):
        return lambda cache, capture, result, **kwargs: seen.append((
            name,
            capture,
            kwargs,
        ))

    with register.cache_context(CAPTURE, callback('outer')):
        helper(x, CAPTURE, nfft=1)
        with register.cache_context(inner_capture):
            helper(x, CAPTURE, nfft=2)
        with register.cache_context(inner_capture, callback('inner')):
            helper(x, CAPTURE, nfft=3)
        helper(x, CAPTURE, nfft=4)
    helper(x, CAPTURE, nfft=5)

    assert seen == [
        ('outer', CAPTURE, {'nfft': 1}),
        ('outer', CAPTURE, {'nfft': 2}),
        ('inner', inner_capture, {'nfft': 3}),
        ('outer', CAPTURE, {'nfft': 4}),
    ]


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_an_exception_in_a_nested_cache_context_clears_the_caches():
    cache, helper, _ = register_cached_toy()
    x = np.ones((1, 4))
    ref = weakref.ref(x)

    def fail_in_nested_context(x):
        outer = register.cache_context(CAPTURE, lambda **kwargs: None)
        with outer, register.cache_context(CAPTURE):
            helper(x, CAPTURE, nfft=8)
            raise RuntimeError

    with pytest.raises(RuntimeError):
        fail_in_nested_context(x)

    del x
    assert not cache.enabled
    assert cache._callback is None
    assert ref() is None


# %% hooks= on measurement registration: the change applied to the output


class KeepBitsToySpec(sa.specs.Analysis):
    keepbits: Optional[int] = 14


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
    assert da['aa'].attrs == {'standard_name': 'Half steps', 'units': 's'}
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

    with pytest.raises(ValueError):
        register_dims_toy([entries[name] for name in order])


@pytest.mark.parametrize(
    ('first', 'second'),
    [
        (register_half_steps, register_half_steps),
        (register_half_steps, toy_dimension),
        (toy_dimension, toy_dimension),
        (toy_dimension, register_half_steps),
    ],
    ids=[
        'coordinate after coordinate',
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
def test_dimension_lengths_come_from_the_capture_and_the_spec():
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
    assert registry.signal_trigger[toy].meas_spec_type is ToySpec
    assert sa.register.hint_keywords(ToySpec)(toy) is toy

    trigger = sa.Trigger('toy', ToySpec())
    assert trigger.meas_info is registry.measurements[ToySpec]

    x = np.zeros((1, 100), dtype='complex64')
    assert np.array_equal(trigger(x, CAPTURE), toy(x, CAPTURE, as_xarray=False)[0])


# %% remap


class SymbolToySpec(sa.specs.Analysis):
    strobes: int = 2


class SymbolToyGroup(sa.specs.AnalysisGroup):
    toy: Optional[SymbolToySpec] = None


def toy_from_strobes(spec, radio):
    # RADIO has a trigger strobe of 20 ms
    return ToySpec(nfft=round(spec.strobes * radio.trigger_strobe * 1e3))


def build_remap_registry(calls, validate=None, tolerance=None):
    """register a `ToySpec` measurement, and `SymbolToySpec` as a remap of that
    measurement, and return the wrapped measurement."""
    _, toy = build_registry(validate, calls=calls, tolerance=tolerance)
    remap = register.remap(SymbolToySpec, base=toy, radio_context=sa.specs.RadioContext)
    assert remap(toy_from_strobes) is toy_from_strobes
    return toy


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_remapped_spec_is_evaluated_as_the_base_measurement_with_the_converted_spec():
    calls = []
    build_remap_registry(calls)
    info = register.registry.measurements[SymbolToySpec]
    x = np.zeros((1, 100), dtype='complex64')

    delayed = info.evaluate(x, CAPTURE, SymbolToySpec(strobes=3), 'delayed', RADIO)

    assert [kwargs for _, _, kwargs in calls] == [{'nfft': 60}]
    assert delayed.spec == ToySpec(nfft=60)
    assert delayed.info is register.registry.measurements[ToySpec]


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_resolve_returns_the_base_registration_and_the_converted_spec():
    build_remap_registry([])
    measurements = register.registry.measurements
    base = measurements[ToySpec]

    resolved = register.resolve(measurements[SymbolToySpec], SymbolToySpec(), RADIO)

    assert resolved == (base, ToySpec(nfft=40))
    assert register.resolve(base, ToySpec(), RADIO) == (base, ToySpec())


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_remap_converter_runs_once_for_a_repeated_spec_and_radio():
    build_remap_registry([])
    info = register.registry.measurements[SymbolToySpec]

    _, first = register.resolve(info, SymbolToySpec(strobes=3), RADIO)
    _, repeated = register.resolve(info, SymbolToySpec(strobes=3), RADIO)
    _, other = register.resolve(info, SymbolToySpec(strobes=4), RADIO)
    sw.util.clear_caches()
    _, rebuilt = register.resolve(info, SymbolToySpec(strobes=3), RADIO)

    assert repeated is first
    assert other == ToySpec(nfft=80)
    assert rebuilt == first
    assert rebuilt is not first


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_group_of_remapped_specs_is_validated_and_budgeted_with_the_converted_spec():
    validated, budgeted = [], []
    build_remap_registry(
        [],
        validate=lambda capture, spec: validated.append(spec),
        tolerance=recording_tolerance(budgeted),
    )
    register.check_group_registered(SymbolToyGroup)
    group = SymbolToyGroup(toy=SymbolToySpec(strobes=1))

    register.validate_group(CAPTURE, group, RADIO)
    tolerances = register.group_tolerances(CAPTURE, group, radio=RADIO)

    assert validated == [ToySpec(nfft=20)]
    assert [spec for _, spec, _ in budgeted] == [ToySpec(nfft=20)]
    assert tolerances == {'toy': TOY_TOLERANCE}


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_a_remap_leaves_the_name_of_the_base_measurement_with_the_base_spec_type():
    build_remap_registry([])

    assert (
        register.measurements_by_name()['toy']
        is (register.registry.measurements[ToySpec])
    )


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_remap_rejects_a_registered_spec_type_and_an_unregistered_base():
    toy = build_remap_registry([])

    with pytest.raises(ValueError):
        register.remap(SymbolToySpec, base=toy, radio_context=sa.specs.RadioContext)
    with pytest.raises(TypeError):
        register.remap(
            OtherToySpec, base=toy_from_strobes, radio_context=sa.specs.RadioContext
        )


@pytest.mark.usefixtures('isolated_analysis_registry')
def test_the_tolerance_of_a_measurement_with_a_radio_context_receives_the_context():
    seen = []

    def tolerance(capture, spec, radio, **kwargs):
        seen.append(radio)
        return TOY_TOLERANCE

    @register.measurement(
        ToySpec,
        dtype='float32',
        standard_name='Toy',
        long_name='Toy',
        coord_factories=[toy_dimension()],
        tolerance=tolerance,
        radio_context=sa.specs.RadioContext,
    )
    def toy(x, capture, radio, **kwargs):
        return np.zeros((1, 2), dtype='float32')

    register.group_tolerances(CAPTURE, ToyGroup(toy=ToySpec()), radio=RADIO)
    register.group_tolerances(CAPTURE, ToyGroup(toy=ToySpec(nfft=4)))

    assert seen == [RADIO, sa.specs.RadioContext()]
