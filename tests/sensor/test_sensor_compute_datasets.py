"""striqt.sensor.lib.compute.datasets: packaging delayed results into xarray datasets
and the looped-coordinate indexing helpers
"""

from __future__ import annotations

import dataclasses
import functools
import types
from concurrent.futures import Future
from typing import ClassVar, Optional

import numpy as np
import pytest
from sweep_strategies import (
    SOURCE,
    SOURCE_RATED,
)
from synthetic_sources import (
    ANALYSIS,
    IQ_ONLY,
    SCALE_ONLY,
    SPECTROGRAM,
    flat_rows,
    mixed_rate_sweep,
    outer_join,
    preset_capture,
    preset_sweep,
    toy_rows_sweep,
)

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.sensor.lib import compute
from striqt.sensor.lib.compute import datasets

OFFSETS = (1e6, 2e6)
LO_FREQUENCIES = (10e9, 10.5e9)
LOOPS = (ss.specs.Repeat(count=1), ss.specs.List(field='snr', values=(None,)))


def two_port_captures(**kws):
    fields = {**SCALE_ONLY, 'snr': None, 'external_lo_frequency': LO_FREQUENCIES}
    return tuple(
        preset_capture('single_tone', **fields, frequency_offset=f, **kws)
        for f in OFFSETS
    )


def delayed_results(sweep) -> list[compute.DelayedDataset]:
    with ss.open_resources(sweep, None) as res:
        sink = ss.sinks.NoSink(sweep)
        return [dd for dd in ss.iterate_sweep(res, sink=sink) if dd is not None]


@functools.lru_cache
def two_port_run() -> list[compute.DelayedDataset]:
    """return the delayed results of 2 captures (`frequency_offset`) x 2 ports, run once
    per module"""
    return delayed_results(
        preset_sweep('single_tone', two_port_captures(), analysis=IQ_ONLY, loops=LOOPS)
    )


@functools.lru_cache
def spectrogram_run() -> list:
    sweep = preset_sweep('single_tone', two_port_captures(), analysis=SPECTROGRAM)
    return [compute.from_delayed(dd) for dd in delayed_results(sweep)]


# %% from_delayed


def test_from_delayed_has_a_port_dimension_for_a_multi_port_sweep():
    """check the dims of one 2-port capture.

    The capture is one `capture` entry. The `port` index and the field set per
    port span `port`, but the fields with one value per capture span `capture`.
    """
    ds = compute.from_delayed(two_port_run()[1])
    assert ds.iq_waveform.dims == ('capture', 'port', 'iq_index')
    assert ds.sizes['capture'] == 1
    assert ds.port.dims == ('port',)
    assert ds.port.values.tolist() == [0, 1]
    assert ds.external_lo_frequency.dims == ('capture', 'port')
    assert ds.external_lo_frequency.values.tolist() == [list(LO_FREQUENCIES)]
    assert ds.frequency_offset.values.tolist() == [OFFSETS[1]]
    assert ds.capture_index.values.tolist() == [1]
    assert ds.sweep_index.values.tolist() == [0]


def test_from_delayed_has_one_capture_entry_per_port_for_a_single_port_sweep():
    """check that a sweep of single-port captures has no `port` dimension, with
    `port` and a port description as `capture` coordinates."""
    captures = tuple(
        c.replace(port=p, external_lo_frequency=None)
        for c in two_port_captures()
        for p in (0, 1)
    )
    sweep = preset_sweep('single_tone', captures, analysis=IQ_ONLY, ports=PORT_INFO)
    assert datasets.port_layout(sweep) is None
    results = [compute.from_delayed(dd) for dd in delayed_results(sweep)]
    assert [ds.iq_waveform.dims for ds in results] == [('capture', 'iq_index')] * 4
    assert [ds.port.values.tolist() for ds in results] == [[0], [1], [0], [1]]
    assert results[1].measurement_name.dims == ('capture',)
    assert results[1].measurement_name.values.tolist() == ['generator']


# %% port_layout


def test_port_layout_lists_the_ports_and_the_fields_set_per_port():
    sweep = two_port_run()[0].config.sweep_spec
    layout = datasets.port_layout(sweep)
    assert layout == datasets.PortLayout((0, 1), frozenset({'external_lo_frequency'}))

    uniform = tuple(c.replace(external_lo_frequency=None) for c in sweep.captures)
    assert datasets.port_layout(sweep.replace(captures=uniform)) == datasets.PortLayout(
        (0, 1), frozenset()
    )


def test_port_layout_follows_a_loop_over_port():
    sweep = two_port_run()[0].config.sweep_spec
    captures = tuple(c.replace(external_lo_frequency=None) for c in sweep.captures)
    sweep = sweep.replace(captures=captures)

    swapped = (*LOOPS, ss.specs.List(field='port', values=((1, 0),)))
    assert datasets.port_layout(sweep.replace(loops=swapped)).ports == (1, 0)

    cycled = (*LOOPS, ss.specs.List(field='port', values=(0, 1)))
    assert datasets.port_layout(sweep.replace(loops=cycled)) is None


def test_from_delayed_attrs_hold_the_sweep_but_not_the_coordinates():
    ds = compute.from_delayed(two_port_run()[0])
    assert ds.attrs['binding'] == 'single_tone'
    assert ds.attrs['loops'] == [loop.to_dict(frozen=False) for loop in LOOPS]
    assert set(ds.attrs).isdisjoint(ds.coords)


def test_from_delayed_broadcasts_extra_data_over_the_rows():
    dd = dataclasses.replace(
        two_port_run()[0],
        extra_data={'temperature': 21.5, 'per_port': np.array([1.0, 2.0])},
    )
    ds = compute.from_delayed(dd)
    assert ds.temperature.dims == ('capture',)
    assert ds.temperature.values.tolist() == [21.5]
    assert ds.per_port.dims == ('capture', 'port')
    assert ds.per_port.values.tolist() == [[1.0, 2.0]]


def test_from_delayed_joins_a_pending_peripheral_read():
    future: Future = Future()
    future.set_result({'temperature': 21.5})
    dd = dataclasses.replace(
        two_port_run()[0],
        pending_extra_data=ss.specs.PendingExtraData(future, {}),
    )
    ds = compute.from_delayed(dd)
    assert ds.temperature.values.tolist() == [21.5]


# %% refillable / refill


REPEATS = (ss.specs.Repeat(count=3),)
REFILL_ANALYSIS = ss.specs.BundledAnalysis.from_dict({
    'iq_waveform': {},
    'spectrogram': {'window': 'hann', 'frequency_resolution': 15e3},
    'channel_power_time_series': {
        'detector_period': 1 / 8000,
        'power_detectors': ('rms', 'peak'),
    },
})


@functools.lru_cache
def repeated_run(ports) -> list[compute.DelayedDataset]:
    """return 3 acquisitions of one noisy single-tone capture at `ports`.

    With a tuple of 2 ports, `external_lo_frequency` of the capture is set to one
    value per port.
    """
    fields = {**SCALE_ONLY, 'port': ports, 'snr': 20.0}
    if isinstance(ports, tuple):
        fields['external_lo_frequency'] = LO_FREQUENCIES
    capture = preset_capture('single_tone', **fields, frequency_offset=OFFSETS[0])
    sweep = preset_sweep(
        'single_tone', (capture,), analysis=REFILL_ANALYSIS, loops=REPEATS
    )
    return delayed_results(sweep)


def whole(ds):
    return ds


def plot_window(ds):
    ds = datasets.index_dataset(ds, ['port'])
    ds = ds.sel(spectrogram_time=slice(0, 5e-4))
    return ds.isel(capture=0) if 'port' in ds.dims else ds


def first_frequency_bins(ds):
    return ds.isel(spectrogram_baseband_frequency=slice(3, 40, 2), capture=0)


@pytest.mark.parametrize('select', [None, whole, plot_window, first_frequency_bins])
@pytest.mark.parametrize('ports', [0, (0, 1)], ids=['1_port', '2_ports'])
def test_refill_equals_the_selection_from_each_acquisition(ports, select):
    import xarray as xr

    first, *later = repeated_run(ports)
    target = datasets.refillable(first, select)
    assert target is not None
    assert set(first.delayed) <= set(target.positions)

    values = [np.array(target.dataset['spectrogram'].values)]
    for dd in later:
        ds = datasets.refill(target, dd)
        assert ds is target.dataset
        full = datasets.from_delayed(dd)
        xr.testing.assert_identical(ds, full if select is None else select(full))
        values.append(np.array(ds['spectrogram'].values))

    assert not np.array_equal(values[0], values[1])
    assert target.dataset.sweep_index.values.max() == 2


def test_refill_assigns_new_arrays_and_keeps_the_arrays_of_the_earlier_fill():
    first, second, _ = repeated_run((0, 1))
    target = datasets.refillable(first, plot_window)
    held = {name: target.dataset.variables[name].values for name in target.positions}
    copies = {name: np.array(values) for name, values in held.items()}

    datasets.refill(target, second)

    for name, values in held.items():
        assert target.dataset.variables[name].values is not values
        np.testing.assert_array_equal(values, copies[name])


def test_refill_follows_extra_data_that_changes_with_the_acquisition():
    import xarray as xr

    acquisitions = [
        dataclasses.replace(
            dd,
            extra_data={'temperature': 21.5 + i, 'per_port': np.array([1.0, 2.0]) * i},
        )
        for i, dd in enumerate(repeated_run((0, 1)))
    ]
    target = datasets.refillable(acquisitions[0], plot_window)

    for dd in acquisitions[1:]:
        ds = datasets.refill(target, dd)
        xr.testing.assert_identical(ds, plot_window(datasets.from_delayed(dd)))
    assert float(ds.temperature) == 23.5


def other_capture(dd):
    capture = dd.capture.replace(frequency_offset=OFFSETS[1])
    delayed = {
        name: dataclasses.replace(res, capture=capture)
        for name, res in dd.delayed.items()
    }
    return dataclasses.replace(dd, capture=capture, delayed=delayed)


def changed_variable(dd, changes):
    res = dd.delayed['spectrogram']
    replaced = dataclasses.replace(res, **changes(res))
    return dataclasses.replace(dd, delayed={**dd.delayed, 'spectrogram': replaced})


CHANGES = {
    'capture': other_capture,
    'analysis_spec': lambda dd: changed_variable(
        dd, lambda res: {'spec': res.spec.replace(window='blackman')}
    ),
    'attrs': lambda dd: changed_variable(
        dd, lambda res: {'attrs': {**res.attrs, 'added': 1}}
    ),
    'result_shape': lambda dd: changed_variable(
        dd, lambda res: {'result': np.asarray(res.result)[..., :-1]}
    ),
    'extra_data_keys': lambda dd: dataclasses.replace(dd, extra_data={'added': 1.0}),
    'extra_attrs': lambda dd: dataclasses.replace(
        dd, config=dataclasses.replace(dd.config, extra_attrs={'added': 1})
    ),
}


@pytest.mark.parametrize('change', sorted(CHANGES))
def test_refill_declines_an_acquisition_with_another_static_part(change):
    first, second, _ = repeated_run((0, 1))
    target = datasets.refillable(first, plot_window)
    before = target.dataset.copy(deep=True)

    assert datasets.refill(target, CHANGES[change](second)) is None
    assert target.dataset.identical(before)
    assert datasets.refill(target, second) is target.dataset


@pytest.mark.parametrize(
    'select',
    [
        lambda ds: ds * 2,
        lambda ds: ds.set_xindex('sweep_index'),
        lambda ds: ds[['channel_power_time_series']],
    ],
    ids=['computes', 'indexes_an_acquisition_field', 'drops_the_positions'],
)
def test_refillable_is_none_for_a_selection_that_refill_cannot_repeat(select):
    assert datasets.refillable(repeated_run((0, 1))[0], select) is None


# %% resolve_extra_data


def test_resolve_extra_data_without_a_pending_read_is_the_extra_data():
    dd = dataclasses.replace(two_port_run()[0], pending_extra_data=None)
    assert datasets.resolve_extra_data(dd) is dd.extra_data


def test_resolve_extra_data_precedence_is_source_then_peripheral_then_override():
    future: Future = Future()
    future.set_result({'a': 'peripheral', 'b': 'peripheral', 'c': 'peripheral'})
    dd = dataclasses.replace(
        two_port_run()[0],
        extra_data={'a': 'source', 'b': 'source'},
        pending_extra_data=ss.specs.PendingExtraData(future, {'a': 'runner'}),
    )
    assert datasets.resolve_extra_data(dd) == {
        'a': 'runner',
        'b': 'peripheral',
        'c': 'peripheral',
    }


def test_resolve_extra_data_rejects_a_non_dict_peripheral_result():
    future: Future = Future()
    future.set_result(['not', 'a', 'dict'])
    dd = dataclasses.replace(
        two_port_run()[0], pending_extra_data=ss.specs.PendingExtraData(future, {})
    )
    with pytest.raises(TypeError):
        datasets.resolve_extra_data(dd)


def test_from_delayed_rejects_extra_data_of_the_wrong_length():
    dd = dataclasses.replace(two_port_run()[0], extra_data={'bad': np.zeros(3)})
    with pytest.raises(ValueError, match='"bad"'):
        compute.from_delayed(dd)


# %% build_capture_coords


def test_build_capture_coords_splits_tuple_fields_per_port():
    capture = two_port_captures()[0]
    info = ss.specs.AcquisitionInfo(source_id='beef', sweep_index=3, capture_index=7)
    coords = datasets.build_capture_coords(capture, info)
    assert coords['port'].values.tolist() == [0, 1]
    assert coords['external_lo_frequency'].values.tolist() == list(LO_FREQUENCIES)
    assert coords['frequency_offset'].values.tolist() == [OFFSETS[0]] * 2
    assert coords['source_id'].values.tolist() == ['beef'] * 2
    assert coords['sweep_index'].values.tolist() == [3, 3]
    assert coords['capture_index'].values.tolist() == [7, 7]


PORT_INFO = (
    ss.specs.AntennaInfo(name='Omni', polarization='Vertical'),
    ss.specs.MeasurementInfo(name='generator', model='SG-1'),
)


def test_build_capture_coords_looks_up_port_info_at_the_port_of_each_entry():
    capture = two_port_captures()[0].replace(port=(1, 0))
    coords = datasets.build_capture_coords(
        capture, ss.specs.AcquisitionInfo(), PORT_INFO
    )
    assert coords['port'].values.tolist() == [1, 0]
    assert coords['port_kind'].values.tolist() == ['measurement', 'antenna']
    assert coords['antenna_name'].values.tolist() == ['', 'Omni']
    assert coords['measurement_model'].values.tolist() == ['SG-1', '']
    assert coords['antenna_name'].attrs == {'standard_name': 'Antenna name'}


def test_build_capture_coords_with_a_layout_has_one_entry_along_capture():
    layout = datasets.PortLayout((1, 0), frozenset({'external_lo_frequency'}))
    info = ss.specs.AcquisitionInfo(source_id='beef', capture_index=7)
    capture = two_port_captures()[0].replace(port=(1, 0))

    coords = datasets.build_capture_coords(capture, info, PORT_INFO, layout)
    assert coords['port'].values.tolist() == [1, 0]
    assert coords['port_kind'].dims == ('port',)
    assert coords['port_kind'].values.tolist() == ['measurement', 'antenna']
    assert coords['external_lo_frequency'].values.tolist() == [list(LO_FREQUENCIES)]
    assert coords['frequency_offset'].values.tolist() == [OFFSETS[0]]
    assert coords['source_id'].values.tolist() == ['beef']
    assert coords['capture_index'].values.tolist() == [7]

    shared = capture.replace(external_lo_frequency=10e9)
    coords = datasets.build_capture_coords(shared, info, PORT_INFO, layout)
    assert coords['external_lo_frequency'].values.tolist() == [[10e9, 10e9]]


def test_build_capture_coords_with_a_layout_rejects_a_capture_outside_the_layout():
    info = ss.specs.AcquisitionInfo()
    capture = two_port_captures()[0]
    with pytest.raises(ValueError, match='ports'):
        datasets.build_capture_coords(
            capture, info, (), datasets.PortLayout((1, 0), frozenset())
        )
    with pytest.raises(ValueError, match='external_lo_frequency'):
        datasets.build_capture_coords(
            capture, info, (), datasets.PortLayout((0, 1), frozenset())
        )


def test_from_delayed_and_the_sweep_template_carry_the_port_info_coordinates():
    sweep = preset_sweep(
        'single_tone',
        two_port_captures(),
        analysis=IQ_ONLY,
        loops=LOOPS,
        ports=PORT_INFO,
    )
    (ds, *_) = [compute.from_delayed(dd) for dd in delayed_results(sweep)]
    assert ds.antenna_name.dims == ('port',)
    assert ds.antenna_name.values.tolist() == ['Omni', '']
    assert ds.measurement_name.values.tolist() == ['', 'generator']

    template, *_ = datasets.sweep_template(
        sweep, '', ss.specs.AcquisitionInfo, attrs={}, power_units='mW'
    )
    assert dict(template.sizes) == {'capture': 0, 'port': 2, 'iq_index': 15360}
    assert {n: c.dims for n, c in ds.coords.items()} == {
        n: c.dims for n, c in template.coords.items()
    }
    assert template.measurement_name.dtype.kind == 'U'
    # a coordinate along `port` alone is complete in the zero-row template
    assert template.port.values.tolist() == [0, 1]
    assert template.measurement_name.values.tolist() == ['', 'generator']


SENSOR = ss.specs.SensorInfo(latitude=40.13, longitude=-105.24)


def test_from_delayed_and_the_sweep_template_carry_the_sensor_coordinates():
    sweep = preset_sweep('single_tone', two_port_captures(), analysis=IQ_ONLY)
    sweep = sweep.replace(sensor=SENSOR)
    (ds, *_) = [compute.from_delayed(dd) for dd in delayed_results(sweep)]
    template, *_ = datasets.sweep_template(
        sweep, '', ss.specs.AcquisitionInfo, attrs={}, power_units='mW'
    )

    names = [f'sensor_{field}' for field in ('latitude', 'longitude', 'altitude')]
    for data in (ds, template):
        assert [n for n in data.coords if str(n).startswith('sensor_')] == names
        assert all(data[n].dims == () for n in names)
        assert data.sensor_latitude.item() == SENSOR.latitude
        assert data.sensor_longitude.item() == SENSOR.longitude
        assert np.isnan(data.sensor_altitude.item())
        assert data.sensor_latitude.attrs == {
            'standard_name': 'Sensor latitude',
            'units': 'deg',
        }


def test_a_default_sensor_adds_no_coordinate():
    sweep = preset_sweep('single_tone', two_port_captures(), analysis=IQ_ONLY)
    (ds, *_) = [compute.from_delayed(dd) for dd in delayed_results(sweep)]
    template, *_ = datasets.sweep_template(
        sweep, '', ss.specs.AcquisitionInfo, attrs={}, power_units='mW'
    )
    for data in (ds, template):
        assert not [n for n in data.coords if str(n).startswith('sensor_')]


def test_build_capture_coords_carries_burst_and_burst_index():
    """`burst` is a capture field and `burst_index` an acquisition info field, so both
    are ``capture`` coordinates. The ``standard_name`` attr of `burst` is the `Meta`
    description of the field. `burst_index` has no `Meta` and no attrs."""
    capture = two_port_captures(burst=3)[0]
    info = ss.specs.AcquisitionInfo(burst_index=2)
    coords = datasets.build_capture_coords(capture, info)
    assert coords['burst'].values.tolist() == [3, 3]
    assert coords['burst_index'].values.tolist() == [2, 2]
    (meta,) = ss.specs.types.BurstCount.__metadata__
    assert coords['burst'].attrs == {'standard_name': meta.description}
    assert coords['burst_index'].attrs == {}


TIME_COORDS = ('start_time', 'sweep_start_time')
# a float64 has a spacing of 256 ns at these times, so the odd nanosecond counts are
# stored only when the timestamps are not converted to float
SOAPY_INFO = ss.specs.SoapyAcquisitionInfo(
    start_time=np.datetime64(1_700_000_003_123_456_789, 'ns'),
    sweep_start_time=np.datetime64(1_700_000_000_000_000_001, 'ns'),
    backend_sample_rate=125e6,
)


@pytest.mark.parametrize(
    'layout',
    [None, datasets.PortLayout((0, 1), frozenset({'external_lo_frequency'}))],
    ids=['capture_rows', 'port_dim'],
)
@pytest.mark.parametrize('timebase', ['elapsed', 'pps_utc'])
def test_build_capture_coords_sets_the_timebase_attr_on_the_time_coords(
    layout, timebase
):
    capture = two_port_captures()[0]
    coords = datasets.build_capture_coords(
        capture, SOAPY_INFO, layout=layout, timebase=timebase
    )
    for name in TIME_COORDS:
        assert coords[name].attrs['timebase'] == timebase
        assert coords[name].dtype == np.dtype('datetime64[ns]')
        assert set(coords[name].values.ravel()) == {getattr(SOAPY_INFO, name)}
    assert [n for n, c in coords.items() if 'timebase' in c.attrs] == [
        n for n in coords if n in TIME_COORDS
    ]


def test_build_capture_coords_omits_the_timebase_attr_for_an_unknown_timebase():
    capture = two_port_captures()[0]
    datasets.build_capture_coords(capture, SOAPY_INFO, timebase='elapsed')
    coords = datasets.build_capture_coords(capture, SOAPY_INFO)
    assert not [n for n, c in coords.items() if 'timebase' in c.attrs]


class _UntimedSource(ss.specs.FunctionSource):
    default_timebase: ClassVar[Optional[str]] = None


@pytest.mark.parametrize(
    ('source', 'timebase'),
    [(SOURCE, 'elapsed'), (_UntimedSource.from_spec(SOURCE), None)],
    ids=['function', 'unknown'],
)
def test_sweep_template_time_coords_follow_the_timebase_of_the_source(source, timebase):
    capture = preset_capture('single_tone', **SCALE_ONLY)
    sweep = preset_sweep('single_tone', [capture], analysis=IQ_ONLY).replace(
        source=source
    )
    assert ss.specs.structs.source_timebase(sweep.source) == timebase

    template, _, encoding, _ = datasets.sweep_template(
        sweep, 'x', ss.specs.SoapyAcquisitionInfo, attrs={}, power_units='mW'
    )
    for name in TIME_COORDS:
        assert template[name].attrs.get('timebase') == timebase
        assert template[name].dtype == np.dtype('datetime64[ns]')
        assert encoding[name] == datasets.TIME_ENCODING


def test_build_capture_coords_carries_the_cell_fields_of_a_cell_capture():
    capture = ss.specs.CellCapture(
        port=(0, 1),
        center_frequency=3750e6,
        gain=-10,
        sample_rate=53.76e6,
        analysis_bandwidth=40e6,
        duration=1e-3,
        ssb_frequency_offset=-10.08e6,
        guard_bandwidth_lower=505e3,
        guard_bandwidth_upper=845e3,
        frame_slots='dddsuudddddddsuudddd',
        special_symbols='ddddddfffffffu',
    )
    coords = datasets.build_capture_coords(capture, ss.specs.AcquisitionInfo())
    expected = {
        'subcarrier_spacing': 30e3,
        'ssb_frequency_offset': -10.08e6,
        'ssb_case': 'auto',
        'guard_bandwidth_lower': 505e3,
        'guard_bandwidth_upper': 845e3,
        'frame_slots': 'dddsuudddddddsuudddd',
        'special_symbols': 'ddddddfffffffu',
    }
    for name, value in expected.items():
        assert coords[name].values.tolist() == [value] * 2, name
    for name in ('subcarrier_spacing', 'ssb_frequency_offset', 'guard_bandwidth_lower'):
        assert coords[name].attrs['units'] == 'Hz'


# %% get_looped_coords


def burst_dataset(burst: int, segments=None):
    """return the dataset of the 2-port capture of `two_port_run` as `burst` segments
    stacked along ``capture``, each with its own `burst_index`"""
    import xarray as xr

    dd = two_port_run()[0]
    capture = dd.capture.replace(burst=burst)
    datasets = [
        compute.from_delayed(
            dataclasses.replace(
                dd, capture=capture, extra_coords=dd.extra_coords.replace(burst_index=k)
            )
        )
        for k in range(burst if segments is None else segments)
    ]
    return xr.concat(datasets, 'capture')


def test_get_looped_coords_adds_burst_index_only_with_bursts():
    """for a dataset of `burst=1` rows, the looped coords are the loop fields alone.
    With any `burst` above 1, `burst_index` is appended, so the index over the loop
    fields and `port` stays unique."""
    assert compute.get_looped_coords(burst_dataset(1)) == ['snr']
    assert compute.get_looped_coords(burst_dataset(2)) == ['snr', 'burst_index']
    assert compute.get_looped_coords(burst_dataset(2), include_repeats=True) == [
        None,
        'snr',
        'burst_index',
    ]


def test_get_looped_coords_requires_the_loops_attr():
    ds = compute.from_delayed(two_port_run()[0])
    del ds.attrs['loops']
    with pytest.raises(AttributeError):
        compute.get_looped_coords(ds)


# %% index_dataset / unstack_dataset


def full_run():
    import xarray as xr

    return xr.concat([compute.from_delayed(dd) for dd in two_port_run()], 'capture')


def flat_run():
    return flat_rows(full_run())


LAYOUTS = pytest.mark.parametrize(
    'run', [full_run, flat_run], ids=['port_dimension', 'port_coordinate']
)


@LAYOUTS
def test_unstack_dataset_forms_the_2x2_grid(run):
    unstacked = compute.unstack_dataset(run(), ['frequency_offset', 'port'])
    assert unstacked.sizes['frequency_offset'] == 2
    assert unstacked.sizes['port'] == 2
    assert unstacked.frequency_offset.values.tolist() == list(OFFSETS)
    assert unstacked.port.values.tolist() == [0, 1]
    cell = unstacked.iq_waveform.sel(frequency_offset=OFFSETS[1], port=1)
    assert np.array_equal(cell.values, full_run().iq_waveform.values[1, 1])


def test_unstack_dataset_gives_the_same_grid_with_and_without_a_port_dimension():
    import xarray as xr

    dims = ['frequency_offset', 'port']
    from_port = compute.unstack_dataset(full_run(), dims)
    from_flat = compute.unstack_dataset(flat_run(), dims)

    xr.testing.assert_equal(
        from_port.iq_waveform.reset_coords(drop=True),
        from_flat.iq_waveform.reset_coords(drop=True).transpose(*dims, ...),
    )
    lo = 'external_lo_frequency'
    assert from_port[lo].dims == from_flat[lo].dims == tuple(dims)
    np.testing.assert_array_equal(from_port[lo].values, from_flat[lo].values)
    assert from_port.snr.dims == ('frequency_offset',)
    assert from_flat.snr.dims == ('frequency_offset', 'port')


@LAYOUTS
def test_unstack_dataset_drops_the_sweep_index_from_the_capture_coordinates(run):
    """an acquisition from a function source carries `sweep_index` and no
    `sweep_start_time`, so `sweep_index` is the only sweep dimension of the dataset.
    The data keep that dimension and the capture coordinates span the loop
    dimensions alone."""
    dims = ['sweep_index', 'frequency_offset', 'port']
    unstacked = compute.unstack_dataset(run(), dims)
    assert [unstacked.sizes[d] for d in dims] == [1, 2, 2]
    assert 'sweep_index' not in unstacked.snr.dims
    cell = unstacked.iq_waveform.sel(sweep_index=0, frequency_offset=OFFSETS[1], port=1)
    assert np.array_equal(cell.values, full_run().iq_waveform.values[1, 1])


@LAYOUTS
def test_index_dataset_selects_by_the_coordinate_pair(run):
    indexed = compute.index_dataset(run(), ['frequency_offset', 'port'])
    row = indexed.iq_waveform.sel(frequency_offset=OFFSETS[0], port=1)
    assert np.array_equal(row.values, full_run().iq_waveform.values[0, 1])


def test_index_dataset_skips_a_name_that_is_a_dimension():
    ds = full_run()
    assert compute.index_dataset(ds, ['port']) is ds


def test_check_coord_indexes_rejects_a_non_unique_index():
    with pytest.raises(ValueError):
        compute.index_dataset(flat_run(), ['port'])


def test_check_coord_indexes_rejects_a_duplicate_after_the_first_group():
    ds = flat_run().isel(capture=[0, 2, 3])
    assert ds.frequency_offset.values.tolist() == [OFFSETS[0], OFFSETS[1], OFFSETS[1]]
    with pytest.raises(ValueError):
        compute.index_dataset(ds, ['frequency_offset'])


@pytest.mark.parametrize(
    'flat', [False, True], ids=['port_dimension', 'port_coordinate']
)
def test_index_dataset_selects_one_burst_segment(flat):
    ds = burst_dataset(2)
    indexed = compute.index_dataset(
        flat_rows(ds) if flat else ds, ['burst_index', 'port']
    )
    row = indexed.iq_waveform.sel(burst_index=1, port=1)
    assert np.array_equal(row.values, ds.iq_waveform.values[1, 1])


def test_check_coord_indexes_suggests_burst_index():
    """the rows of a burst differ only in `burst_index`, which the error names"""
    with pytest.raises(ValueError, match='burst_index'):
        compute.index_dataset(flat_rows(burst_dataset(2)), ['port'])


# %% drop_conflicts / measurement_grids / sweep_template


def test_drop_conflicts_keeps_agreeing_keys_and_drops_differing_ones():
    """the ``combine_attrs='drop_conflicts'`` rule of `xarray.concat`: a key in one
    mapping is kept, equal values are kept, differing values are dropped and stay
    dropped"""
    merged = datasets.drop_conflicts([
        {'a': 1, 'b': [1, 2], 'c': 'x'},
        {'a': 1, 'b': [1, 2], 'd': 4},
        {'c': 'y', 'a': 1},
    ])
    assert merged == {'a': 1, 'b': [1, 2], 'd': 4}


@functools.lru_cache
def mixed_rate_delayed() -> list[compute.DelayedDataset]:
    return delayed_results(mixed_rate_sweep())


@functools.lru_cache
def mixed_rate_reference():
    """the outer-join concatenation that the production sink writes for `mixed_rate_sweep`"""
    return outer_join([compute.from_delayed(dd) for dd in mixed_rate_delayed()])


def test_sweep_template_matches_the_outer_join_geometry(subtests):
    """before any acquisition, the template has the union grids, coordinate values and
    attrs, and the spec attrs of
    ``xarray.concat(join='outer', combine_attrs='drop_conflicts')``"""
    sweep = mixed_rate_sweep()
    ref = mixed_rate_reference()
    delayed = mixed_rate_delayed()
    template, grids, encoding, encoders = datasets.sweep_template(
        sweep, 'x', ss.specs.AcquisitionInfo, attrs={}, power_units='mW'
    )

    assert set(template.data_vars) == set(ref.data_vars)
    assert grids['power_spectral_density'].mixed
    assert not grids['channel_power_time_series'].mixed
    for name in ref.data_vars:
        with subtests.test(variable=name):
            assert template[name].dims == ref[name].dims
            assert template[name].shape[1:] == ref[name].shape[1:]
            assert template[name].dtype == ref[name].dtype
            for dim in ref[name].dims[1:]:
                assert (dim in template.coords) == (dim in ref.coords)
                if dim not in ref.coords:
                    continue
                assert np.array_equal(template[dim].values, ref[dim].values)
                assert dict(template[dim].attrs) == dict(ref[dim].attrs)
            # the attrs that a measurement body returns are known only with data
            body_keys = {k for dd in delayed for k in dd.delayed[name].attrs}
            expected = {k: v for k, v in ref[name].attrs.items() if k not in body_keys}
            got = {k: v for k, v in template[name].attrs.items() if k not in body_keys}
            assert got == expected
    assert template.sizes['capture'] == 0
    assert set(encoders) == {
        str(k) for k, v in ref.coords.items() if 'capture' in v.dims
    }
    assert encoding == {}


def test_measurement_grids_evaluate_coordinates_with_the_radio_context():
    """SSB case C has 4 candidate blocks at or below 1.88 GHz and 8 above (3GPP TS
    38.213 §4.1), so the beam grid has 8 entries."""
    kws = {'port': 0, 'gain': 0.0, 'duration': 20e-3, 'sample_rate': 15.36e6}
    low, high = (
        ss.specs.CellCapture(center_frequency=fc, ssb_case='c', **kws)
        for fc in (1e9, 3.5e9)
    )
    analysis = ss.specs.BuiltinAnalyses.from_dict({'cellular_5g_pss_correlation': {}})
    source = ss.specs.SoapySource(master_clock_rate=125e6)
    # `measurement_grids` reads only these 2 attributes of the sweep
    sweep = types.SimpleNamespace(analysis=analysis, source=source)

    grids = datasets.measurement_grids(sweep, (low, high), 'mW')
    grid = grids['cellular_5g_pss_correlation']
    beams = grid.dims.index('cellular_ssb_beam_index')

    assert grid.mixed
    assert grid.shape[beams] == 8
    index = datasets.row_index(
        grid, low, analysis.cellular_5g_pss_correlation, source.radio_context(low)
    )
    assert index[beams].tolist() == [0, 1, 2, 3]


def test_sweep_template_capture_coordinates_have_storage_dtypes():
    """string coordinates become fixed-width unicode wide enough for every capture and
    at least 16 characters; numeric and bool coordinates keep their dtype"""
    sweep = mixed_rate_sweep()
    template, *_ = datasets.sweep_template(
        sweep,
        'a_source_id_longer_than_16_chars',
        ss.specs.AcquisitionInfo,
        attrs={},
        power_units='mW',
    )
    assert template['lo_shift'].dtype == np.dtype('<U16')
    assert template['source_id'].dtype == np.dtype('<U32')
    assert template['host_resample'].dtype == np.dtype(bool)
    assert template['sample_rate'].dtype == np.dtype('float64')


def test_sweep_template_attrs_hold_the_shared_capture_fields_and_the_given_attrs():
    """the dataset attrs are the capture fields that are equal on every capture and
    are not coordinates, as the production concat leaves them, plus the given attrs"""
    sweep = mixed_rate_sweep()
    ref = mixed_rate_reference()
    sweep_level = set(sweep.to_dict(frozen=False))
    capture_level = {k: v for k, v in ref.attrs.items() if k not in sweep_level}

    template, *_ = datasets.sweep_template(
        sweep,
        'x',
        ss.specs.AcquisitionInfo,
        attrs={'binding': 'single_tone'},
        power_units='mW',
    )
    assert dict(template.attrs) == {**capture_level, 'binding': 'single_tone'}
    assert 'sample_rate' not in template.attrs


def test_sweep_template_power_units_follow_the_source():
    """with a full-scale source, the power units of the template are in the FS family:
    the dB and amplitude forms follow, and non-power units are unchanged"""
    template, *_ = datasets.sweep_template(
        mixed_rate_sweep(), 'x', ss.specs.AcquisitionInfo, attrs={}, power_units='FS'
    )
    assert template.iq_waveform.attrs['units'] == '√FS'
    assert template.channel_power_time_series.attrs['units'] == 'dBFS'
    assert template.baseband_frequency.attrs['units'] == 'Hz'
    assert template.time_elapsed.attrs['units'] == 's'


def test_row_index_and_scatter_rows_reproduce_the_outer_join_fill():
    """the rows of a capture fall at the positions of ``xarray.align(join='outer')``,
    with NaN where the capture has no value"""
    sweep = mixed_rate_sweep()
    ref = mixed_rate_reference()
    _, grids, *_ = datasets.sweep_template(
        sweep, 'x', ss.specs.AcquisitionInfo, attrs={}, power_units='mW'
    )
    grid = grids['power_spectral_density']
    delayed = mixed_rate_delayed()

    for dd in delayed:
        spec = dd.config.sweep_spec.analysis.power_spectral_density
        index = datasets.row_index(grid, dd.capture, spec)
        block = datasets.scatter_rows(
            grid, dd.delayed['power_spectral_density'].result, index
        )
        (rows,) = ref.power_spectral_density.sel(
            capture=ref.sample_rate == dd.capture.sample_rate
        )
        assert block.shape == rows.shape
        np.testing.assert_array_equal(block, rows.values)


def test_scatter_rows_returns_the_input_on_an_identical_grid():
    sweep = mixed_rate_sweep()
    _, grids, *_ = datasets.sweep_template(
        sweep, 'x', ss.specs.AcquisitionInfo, attrs={}, power_units='mW'
    )
    grid = grids['channel_power_time_series']
    rows = np.zeros((2, *grid.shape), dtype=grid.dtype)
    index = tuple(slice(None) for _ in grid.dims)
    assert datasets.scatter_rows(grid, rows, index) is rows


def test_row_index_rejects_a_value_off_the_grid():
    sweep = mixed_rate_sweep()
    _, grids, *_ = datasets.sweep_template(
        sweep, 'x', ss.specs.AcquisitionInfo, attrs={}, power_units='mW'
    )
    grid = grids['power_spectral_density']
    off_grid = dataclasses.replace(
        grid,
        coords={
            **grid.coords,
            'baseband_frequency': grid.coords['baseband_frequency'][1:],
        },
    )
    capture = sweep.captures[0]
    with pytest.raises(ValueError):
        datasets.row_index(off_grid, capture, sweep.analysis.power_spectral_density)


@pytest.mark.parametrize(
    ('durations', 'mixed', 'bins', 'length'),
    [((1e-3, 1e-3), False, [0, 1], 3), ((1e-3, 2e-3), True, [0, 1, 2], 6)],
    ids=['equal_lengths', 'differing_lengths'],
)
def test_sweep_template_gives_a_length_only_dim_the_longest_length(
    isolated_analysis_registry, isolated_bindings, durations, mixed, bins, length
):
    sweep = toy_rows_sweep(durations)
    template, grids, *_ = datasets.sweep_template(
        sweep, 'x', ss.specs.AcquisitionInfo, attrs={}, power_units='mW'
    )
    grid = grids['toy_rows']

    assert grid.mixed is mixed
    assert grid.dims == ('toy_bin', 'toy_sample')
    assert grid.shape == (len(bins), length)
    assert set(grid.coords) == set(grid.coord_attrs) == {'toy_bin'}
    assert grid.dtype == np.dtype('float32')
    assert template.toy_rows.dims == ('capture', 'port', 'toy_bin', 'toy_sample')
    assert template.toy_rows.shape == (0, 2, len(bins), length)
    assert template.toy_bin.values.tolist() == bins
    assert 'toy_sample' not in template.variables


def test_sweep_template_rejects_a_length_only_dim_shared_at_2_lengths(
    isolated_analysis_registry, isolated_bindings
):
    sweep = toy_rows_sweep((1e-3,), twin_rate=4000.0)
    with pytest.raises(ValueError):
        datasets.sweep_template(
            sweep, 'x', ss.specs.AcquisitionInfo, attrs={}, power_units='mW'
        )


ROUNDING_CASES = {
    'class_dynamic_range': (SOURCE_RATED, {}, ['iq_waveform']),
    'class_dynamic_range_margin_disabled': (
        SOURCE_RATED,
        {'resolution_margin': None},
        [],
    ),
    'no_resolution': (SOURCE, {}, []),
}


@pytest.mark.parametrize(
    ('source', 'iq_kws', 'encoded'), ROUNDING_CASES.values(), ids=list(ROUNDING_CASES)
)
def test_sweep_template_encodes_only_a_rounded_output(source, iq_kws, encoded):
    analysis = ANALYSIS.replace(iq_waveform=sa.specs.IQWaveform(**iq_kws))
    capture = preset_capture('single_tone', **SCALE_ONLY)
    sweep = preset_sweep('single_tone', [capture], analysis=analysis, source=source)

    template, _, encoding, _ = datasets.sweep_template(
        sweep, 'x', ss.specs.AcquisitionInfo, attrs={}, power_units='mW'
    )

    assert len(template.data_vars) == 3
    assert [name for name in encoding if name in template.data_vars] == encoded
    for name in encoded:
        assert encoding[name] == sa.lib.io.bitshuffle_encoding()


# %% capture_coord_storage


@pytest.mark.parametrize(
    'values, known, dtype, encoded',
    [
        (np.array(['none', 'left'], dtype=object), (), '<U16', ['none', 'left']),
        (np.array(['ab'], dtype=object), ('x' * 20,), '<U20', ['ab']),
        (np.array([1.5, 2.5]), (), 'float64', [1.5, 2.5]),
        (np.array([True, False]), (), 'bool', [True, False]),
    ],
    ids=['str', 'str_widened_by_known', 'float', 'bool'],
)
def test_capture_coord_storage_plain_dtypes(values, known, dtype, encoded):
    storage, encoding, encoder = datasets.capture_coord_storage(values, known)
    assert storage == np.dtype(dtype)
    assert encoding == {}
    assert encoder(values).tolist() == encoded


def test_capture_coord_storage_encodes_timestamps_as_int64_nanoseconds():
    import pandas as pd

    values = np.array([pd.Timestamp('2026-01-01T00:00:00.000000001')], dtype=object)
    storage, encoding, encoder = datasets.capture_coord_storage(values)
    assert storage == np.dtype('datetime64[ns]')
    assert encoding == datasets.TIME_ENCODING
    seconds = (pd.Timestamp('2026-01-01') - pd.Timestamp(0)) // pd.Timedelta(1, 's')
    assert encoder(values).tolist() == [seconds * 10**9 + 1]
    assert encoder(np.array(['NaT'], dtype='datetime64[ns]')).tolist() == [
        datasets.TIME_ENCODING['_FillValue']
    ]


# %% extra_data_arrays


def test_extra_data_arrays_names_the_dims_and_broadcasts_scalars():
    arrays = datasets.extra_data_arrays({'t': 1.5, 'v': np.arange(6).reshape(2, 3)}, 2)
    assert arrays['t'].dims == ('capture',)
    assert arrays['t'].values.tolist() == [1.5, 1.5]
    assert arrays['v'].dims == ('capture', 'v_dim1')
    assert arrays['v'].shape == (2, 3)
