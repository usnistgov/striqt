"""striqt.sensor.lib.bindings: the tagged sweep union and binding registration"""

from __future__ import annotations

import dataclasses
import typing
from typing import Optional

import numpy as np
import pytest
from conftest import SWEEP_DIR, error_locs
from sweep_strategies import (
    SOURCE,
    QuickAnalyses,
    SweepCls,
    make_capture,
    make_cellular_sweep,
    make_sweep,
    make_sweep_kws,
    quick_binding,
)
from synthetic_sources import run_in_memory

import striqt.analysis as sa
import striqt.sensor as ss
import striqt.waveform as sw
from striqt.analysis.specs.helpers import SpecValidationError

TONE = ss.bindings.single_tone


def tone_sensor(**kws) -> ss.bindings.Implementation:
    return ss.bindings.Implementation(source_cls=TONE.implementation.source_cls, **kws)


def tone_schema(**kws) -> ss.bindings.Schema:
    return ss.bindings.Schema(
        source=TONE.schema.source,
        init_like=TONE.schema.source,
        capture=TONE.schema.capture,
        arm_like=TONE.schema.capture,
        peripherals=TONE.schema.peripherals,
        **kws,
    )


# %% registry and tagged sweep type


def test_tagged_union_arms_match_the_registry():
    arms = typing.get_args(ss.lib.bindings.get_tagged_sweep_type())
    registry = ss.lib.bindings.registry
    tags = {cls: sa.specs.helpers.tag_of(cls) for cls in arms}
    assert {tag[1] for tag in tags.values()} == set(registry)
    for cls, (field, tag) in tags.items():
        assert field == ss.specs.structs.BINDING_TAG_FIELD
        assert registry[tag].implementation.action_cls is cls


def test_unregister_removes_a_binding_and_the_mock_bindings_derived_from_it(
    isolated_bindings,
):
    origin = ss.bindings.bind_action('unregister_test', tone_sensor(), tone_schema())
    mock = isolated_bindings.mock_binding(origin, 'warmup')
    mock_key = sa.specs.helpers.tag_of(mock.implementation.action_cls)[1]
    assert {'unregister_test', mock_key} <= set(isolated_bindings.registry)

    isolated_bindings.unregister(['unregister_test', 'not_registered'])

    assert not {'unregister_test', mock_key} & set(isolated_bindings.registry)
    arms = typing.get_args(isolated_bindings.get_tagged_sweep_type())
    tags = [sa.specs.helpers.tag_of(cls)[1] for cls in arms]
    assert sorted(tags) == sorted(isolated_bindings.registry)

    # `bind_action` raises for a key that is still registered
    ss.bindings.bind_action('unregister_test', tone_sensor(), tone_schema())


class _MastSensor(ss.specs.SensorInfo):
    mast_height: Optional[float] = None


class _TupleSensor(ss.specs.SensorInfo):
    offsets: tuple[float, ...] = ()


def test_the_sensor_block_of_a_bound_spec_is_the_sensor_type_of_the_schema(
    isolated_bindings,
):
    bound = ss.bindings.bind_action(
        'sensor_type_test', tone_sensor(), tone_schema(sensor=_MastSensor)
    )
    spec_cls = bound.implementation.action_cls
    source = {'master_clock_rate': 125e6, 'num_rx_ports': 1}
    sensor = {'latitude': 40.0, 'mast_height': 12.0}
    spec = spec_cls.from_dict({'source': source, 'sensor': sensor})
    assert spec.sensor == _MastSensor(latitude=40.0, mast_height=12.0)
    assert isinstance(spec_cls.from_dict({'source': source}).sensor, _MastSensor)

    mock = isolated_bindings.mock_binding(bound, 'warmup')
    assert mock.schema.sensor is _MastSensor


def test_a_schema_with_a_tuple_sensor_field_is_not_bound(isolated_bindings):
    with pytest.raises(TypeError):
        ss.bindings.bind_action(
            'sensor_tuple_test', tone_sensor(), tone_schema(sensor=_TupleSensor)
        )
    assert 'sensor_tuple_test' not in isolated_bindings.registry


def test_a_mock_binding_opens_the_source_of_a_rebound_target(isolated_bindings):
    noise = ss.bindings.noise
    ss.bindings.bind_action('rebind_target', tone_sensor(), tone_schema())
    first = isolated_bindings.get_controller('dirac_delta', 'rebind_target')
    assert first.implementation.source_cls is TONE.implementation.source_cls

    isolated_bindings.unregister(['rebind_target'])
    ss.bindings.bind_action(
        'rebind_target',
        ss.bindings.Implementation(source_cls=noise.implementation.source_cls),
        ss.bindings.Schema(
            source=noise.schema.source,
            init_like=noise.schema.source,
            capture=noise.schema.capture,
            arm_like=noise.schema.capture,
            peripherals=noise.schema.peripherals,
        ),
    )
    second = isolated_bindings.get_controller('dirac_delta', 'rebind_target')

    assert second.implementation.source_cls is noise.implementation.source_cls
    mock_key = sa.specs.helpers.tag_of(second.implementation.action_cls)[1]
    assert isolated_bindings.registry[mock_key] is second


def test_a_mock_binding_is_bound_again_after_the_registries_are_restored():
    bindings = ss.lib.bindings
    for _ in range(2):
        with sw.util.registry_scope():
            mock = bindings.get_controller('dirac_delta', 'warmup')
            mock_key = sa.specs.helpers.tag_of(mock.implementation.action_cls)[1]
            assert bindings.registry[mock_key] is mock
        assert mock_key not in bindings.registry


def test_yaml_spec_decodes_into_the_tagged_class_of_its_binding(subtests):
    spec = ss.read_yaml_spec(SWEEP_DIR / 'air7101b.yaml')
    ctrl_cls = ss.bindings.air7101b
    cls = type(spec)

    with subtests.test(msg='schema types'):
        assert isinstance(spec.captures[0], ctrl_cls.schema.capture)
        assert isinstance(spec.peripherals, ctrl_cls.schema.peripherals)
        assert isinstance(spec.source, ctrl_cls.schema.source)
    with subtests.test(msg='tagged class'):
        assert cls is ctrl_cls.implementation.action_cls
        assert cls.__mro__[1] is ss.specs.Sweep, 'one bound class, no nesting'
        assert cls.sweep_cls is cls
    with subtests.test(msg='controller and binding'):
        assert ss.lib.bindings.get_controller(spec) is ctrl_cls
        assert cls.controller is ctrl_cls
        assert cls.implementation is ctrl_cls.implementation


# %% get_controller


def test_get_controller_resolves_the_sweep_derived_by_an_action():
    spec = make_cellular_sweep()
    sweep = ss.lib.actions.registry.lookup(spec)(spec).sweep
    assert type(sweep) is not type(spec)
    assert ss.lib.bindings.get_controller(sweep) is type(spec).controller


# %% bind_action: action selection and module

NOISE_DIODE = ss.specs.NoiseDiodeInfo(enr=15.0, ambient_temperature=290.0)


class TestBindAction:
    def test_a_schema_without_an_action_binds_a_sweep(self, isolated_bindings):
        ctrl_cls = ss.bindings.bind_action(
            'default_action_test', tone_sensor(), tone_schema(), register=False
        )
        sweep_cls = ctrl_cls.implementation.action_cls
        assert sweep_cls.__mro__[1] is ss.specs.Sweep
        assert sweep_cls.sweep_cls is sweep_cls

    @pytest.mark.parametrize(
        'action',
        [None, ss.specs.ManualYFactorCalibration],
        ids=['sweep', 'calibration'],
    )
    def test_the_deployed_class_carries_the_binding(self, isolated_bindings, action):
        ctrl_cls = ss.bindings.bind_action(
            'deployed_test', tone_sensor(), tone_schema(action=action), register=False
        )
        plan_cls = ctrl_cls.implementation.action_cls
        deployed_cls = ss.specs.deployed(plan_cls)

        assert deployed_cls.plan_cls is plan_cls
        assert deployed_cls.implementation is ctrl_cls.implementation
        assert deployed_cls.schema is ctrl_cls.schema
        assert deployed_cls.controller is ctrl_cls
        assert deployed_cls.sweep_cls is plan_cls.sweep_cls
        entry = {'captures': (make_capture(),), 'ports': 2 * (NOISE_DIODE,)}
        spec = deployed_cls(source=SOURCE, by_source={'beef': entry})
        assert ss.lib.bindings.get_controller(spec) is ctrl_cls

    def test_schema_action_selects_the_sweep_base(self, isolated_bindings):
        ctrl_cls = ss.bindings.bind_action(
            'action_test',
            tone_sensor(),
            tone_schema(action=ss.specs.ManualYFactorCalibration),
            register=False,
        )
        sweep_cls = ctrl_cls.implementation.action_cls
        assert issubclass(sweep_cls, ss.specs.ManualYFactorCalibration)
        assert sweep_cls.__name__ == 'action_test'
        assert 'calibration' in sa.specs.helpers.field_names(sweep_cls)

    def test_a_non_sweep_action_gets_a_companion_sweep_class(self, isolated_bindings):
        schema = tone_schema(action=ss.specs.ManualYFactorCalibration)
        ctrl_cls = ss.bindings.bind_action(
            'companion_test', tone_sensor(), schema, register=False
        )
        action_cls = ctrl_cls.implementation.action_cls
        companion = action_cls.sweep_cls
        assert companion is not action_cls
        assert issubclass(companion, ss.specs.Sweep)
        assert companion.schema is schema
        assert companion.implementation is ctrl_cls.implementation
        assert companion.controller is ctrl_cls
        assert companion.sweep_cls is companion
        assert 'companion_test.sweep' not in isolated_bindings.registry
        assert 'mock_source' in sa.specs.helpers.field_names(companion)

    def test_action_cls_still_selects_the_sweep_base(self, isolated_bindings):
        ctrl_cls = ss.bindings.bind_action(
            'legacy_test',
            tone_sensor(action_cls=ss.specs.ManualYFactorCalibration),
            tone_schema(),
            register=False,
        )
        assert issubclass(
            ctrl_cls.implementation.action_cls, ss.specs.ManualYFactorCalibration
        )

    def test_an_existing_binding_derives_through_schema_action(self, isolated_bindings):
        # `bind_action` reads the `action_cls` of a `BoundImplementation` as
        # `specs.ActionSpec`, so `schema.action` selects the base of the tagged class
        ctrl_cls = ss.bindings.bind_action(
            'derived_test',
            TONE.implementation,
            tone_schema(action=ss.specs.ManualYFactorCalibration),
            register=False,
        )
        sweep_cls = ctrl_cls.implementation.action_cls
        assert issubclass(sweep_cls, ss.specs.ManualYFactorCalibration)
        assert not issubclass(sweep_cls, TONE.implementation.action_cls)

    def test_conflicting_action_types_are_rejected(self, isolated_bindings):
        with pytest.raises(TypeError):
            ss.bindings.bind_action(
                'conflict_test',
                tone_sensor(action_cls=ss.specs.ManualYFactorCalibration),
                tone_schema(action=SweepCls),
                register=False,
            )

    def test_unregistered_binding_stays_out_of_the_union(self, isolated_bindings):
        union_before = isolated_bindings.get_tagged_sweep_type()
        ss.bindings.bind_action(
            'unregistered_test', tone_sensor(), tone_schema(), register=False
        )
        assert isolated_bindings.get_tagged_sweep_type() == union_before


def test_derived_calibration_binding_records_the_extension_module():
    import site_strategies as S

    assert S.EXT.site_single_tone_calibration.__module__ == S.EXT.__name__
    assert S.EXT.site_single_tone.__module__ == S.EXT.__name__


# %% cellular bindings and ActionSpec.check_schema

CELLULAR = ss.bindings.air7101b_cellular


class TestCellularBinding:
    @pytest.mark.parametrize('name', ['air7101b', 'air7201b', 'air8201b'])
    def test_cellular_binding_takes_the_source_spec_of_its_origin(self, name):
        origin = getattr(ss.bindings, name)
        cellular = getattr(ss.bindings, f'{name}_cellular')
        assert cellular.schema.source is origin.schema.source


class TestCheckSchema:
    def test_cellular_action_needs_a_cell_capture(self, isolated_bindings):
        schema = dataclasses.replace(
            tone_schema(action=ss.specs.Cellular5GNRSweep),
            capture=ss.specs.SoapyCapture,
        )
        with pytest.raises(TypeError, match='CellCapture'):
            ss.bindings.bind_action('probe', tone_sensor(), schema, register=False)

    def test_file_source_needs_a_file_capture(self, isolated_bindings):
        schema = dataclasses.replace(
            ss.bindings.zarr_iq.schema,
            capture=ss.specs.SoapyCapture,
            arm_like=ss.specs.SoapyCapture,
        )
        sensor = ss.bindings.Implementation(source_cls=ss.lib.sources.ZarrIQSource)
        with pytest.raises(TypeError, match='FileCapture'):
            ss.bindings.bind_action('probe', sensor, schema, register=False)

    def test_calibration_action_needs_channel_power_time_series(self):
        """the calibration generates a `channel_power_time_series` analysis"""
        with pytest.raises(TypeError, match='channel_power_time_series'):
            ss.bindings.bind_action(
                'probe',
                tone_sensor(),
                tone_schema(
                    action=ss.specs.ManualYFactorCalibration, analysis=SpectrogramOnly
                ),
                register=False,
            )

    @pytest.mark.parametrize('group', [QuickAnalyses, sa.specs.BuiltinAnalyses])
    def test_cellular_action_needs_a_cellular_analysis_group(self, group):
        schema = dataclasses.replace(CELLULAR.schema, analysis=group)
        with pytest.raises(TypeError, match=group.__name__):
            ss.specs.Cellular5GNRSweep.check_schema(schema)

    def test_cellular_action_accepts_a_subclass_of_the_cellular_group(self):
        class MoreCellular(sa.specs.Cellular5GNRAnalysis):
            pass

        schema = dataclasses.replace(CELLULAR.schema, analysis=MoreCellular)
        ctrl = ss.bindings.bind_action(
            'probe', CELLULAR.implementation, schema, register=False
        )
        action_cls = ctrl.implementation.action_cls
        assert action_cls.model_fields['analysis'].annotation is MoreCellular
        assert action_cls.sweep_cls.model_fields['analysis'].annotation is MoreCellular


# %% Schema.analysis and the bound analysis field


class SpectrogramOnly(sa.specs.AnalysisGroup):
    spectrogram: Optional[sa.specs.Spectrogram] = None


QUICK_ANALYSIS = {
    'channel_power_time_series': {'detector_period': 1e-4, 'power_detectors': ['rms']}
}
PSD_ANALYSIS = {
    'power_spectral_density': {'frequency_resolution': 1e4, 'window': 'hann'}
}


def analysis_field(cls) -> sa.specs.helpers.SpecField:
    return {f.name: f for f in sa.specs.helpers.spec_fields(cls)}['analysis']


class TestAnalysisSchema:
    def test_schema_rejects_a_type_that_is_not_an_analysis_group(self):
        with pytest.raises(AssertionError):
            tone_schema(analysis=ss.specs.Peripherals)

    def test_bound_sweep_annotates_analysis_with_the_group(self):
        cls = quick_binding().implementation.action_cls
        field = analysis_field(cls)
        assert field.type is QuickAnalyses
        assert field.default_factory is QuickAnalyses
        default_fields = sa.specs.helpers.field_names(SweepCls)
        assert sa.specs.helpers.field_names(cls) == default_fields
        assert cls.__mro__.index(ss.specs.Sweep) == 1

    def test_measurement_in_the_group_decodes_as_the_group(self):
        cls = quick_binding().implementation.action_cls
        kws = make_sweep_kws(captures=(make_capture(),), analysis=QUICK_ANALYSIS)
        sweep = cls(**kws)
        assert type(sweep.analysis) is QuickAnalyses
        assert set(sweep.analysis.to_dict()) == {'channel_power_time_series'}
        period = sweep.analysis.channel_power_time_series.detector_period
        assert period == pytest.approx(1e-4)

    @pytest.mark.parametrize(
        ('analysis', 'loc'),
        [
            (ss.specs.BuiltinAnalyses.from_dict(PSD_ANALYSIS), ('analysis',)),
            (PSD_ANALYSIS, ('analysis', 'power_spectral_density')),
        ],
        ids=['builtin_analyses_instance', 'dict'],
    )
    def test_measurement_outside_the_group_is_rejected(self, analysis, loc):
        cls = quick_binding().implementation.action_cls
        kws = make_sweep_kws(captures=(make_capture(),), analysis=analysis)
        with pytest.raises(SpecValidationError) as info:
            cls(**kws)
        assert error_locs(info) == [loc]

    def test_bind_action_rejects_an_unregistered_spec_type(self):
        class Unregistered(sa.specs.AnalysisGroup):
            capture: Optional[sa.specs.Capture] = None

        with pytest.raises(TypeError):
            ss.bindings.bind_action(
                'probe',
                tone_sensor(),
                tone_schema(analysis=Unregistered),
                register=False,
            )

    def test_bind_action_rejects_a_field_named_unlike_its_measurement(self):
        class Renamed(sa.specs.AnalysisGroup):
            psd: Optional[sa.specs.PowerSpectralDensity] = None

        with pytest.raises(TypeError):
            ss.bindings.bind_action(
                'probe', tone_sensor(), tone_schema(analysis=Renamed), register=False
            )

    def test_mock_binding_keeps_the_group_of_its_origin(self):
        mock = ss.lib.bindings.mock_binding(
            quick_binding(), ss.bindings.noise, register=False
        )
        assert mock.schema.analysis is QuickAnalyses
        assert analysis_field(mock.implementation.action_cls).type is QuickAnalyses

    def test_calibration_companion_sweep_carries_the_group(self):
        cal = quick_binding(ss.specs.ManualYFactorCalibration)
        assert (
            analysis_field(cal.implementation.action_cls.sweep_cls).type
            is QuickAnalyses
        )


# %% extension measurements


class ToyPower(sa.specs.Analysis):
    scale: float = 1.0


def test_an_extension_measurement_runs_from_the_analysis_block(
    isolated_analysis_registry, isolated_bindings
):
    """a measurement registered outside `striqt.analysis.measurements` runs from the
    ``analysis:`` block of a binding with a group that names the measurement. The
    output variable equals the `scale` set in the block."""

    @sa.register.measurement(
        ToyPower,
        dtype='float32',
        standard_name='Toy power',
        long_name='Toy power',
    )
    def toy_power(
        x: np.ndarray, capture: sa.specs.Capture, scale: float = 1.0
    ) -> np.ndarray:
        return np.full(x.shape[0], scale, dtype='float32')

    class ToyAnalyses(sa.specs.AnalysisGroup):
        toy_power: Optional[ToyPower] = None
        channel_power_time_series: Optional[sa.specs.ChannelPowerTimeSeries] = None

    ctrl = ss.bindings.bind_action(
        'toy_tone',
        TONE.implementation,
        dataclasses.replace(TONE.schema, analysis=ToyAnalyses),
    )
    tree = {
        'source': SOURCE.to_dict(),
        'captures': [make_capture(port=(0, 1)).to_dict()],
        'analysis': {'toy_power': {'scale': 3.0}},
        'sink': {'path': None},
    }
    sweep = ctrl.implementation.action_cls.from_dict(tree)
    assert type(sweep.analysis) is ToyAnalyses

    (ds,) = run_in_memory(sweep)
    assert ds['toy_power'].dims == ('capture', 'port')
    assert ds['toy_power'].values.tolist() == [[3.0, 3.0]]
    assert set(sweep.analysis.to_dict()) == {'toy_power'} <= set(ds.data_vars)


# %% BoundSweep.mock_source


class TestMockSource:
    def test_mock_source_must_be_a_registered_binding(self):
        with pytest.raises(TypeError):
            make_sweep(mock_source='bogus')
        assert make_sweep(mock_source='warmup').mock_source == 'warmup'
