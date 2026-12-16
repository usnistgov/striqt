"""striqt.sensor.lib.sources.file: the zarr, MAT, and TDMS file sources.

All 3 share the uniform time origin of `VirtualSource.get_waveform`: file index 0
is corrected output sample 0, and the lead overlap that the conditioning trims is a
zero pre-roll rather than file data. The oracle for each round trip is the array that
was written to the file, read back independently of the source under test.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from numeric_checks import FIR_LEAKAGE, assert_close, interior, to_numpy
from pytest_lazy_fixtures import lf
from synthetic_sources import (
    FILTER_SIZE,
    SCALE_ONLY,
    acquire_corrected,
    filtered,
    flat_rows,
    preset_capture,
    preset_sweep,
    run_in_memory,
)

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.analysis import testing
from striqt.sensor.lib.sources.file import _split_preroll
from striqt.waveform.arrays import accum_rtol

FS = SCALE_ONLY['sample_rate']
CENTER_FREQUENCY = 3.7e9
START_TIME = np.datetime64('2026-01-01T00:00:00', 'ns')
# the file spans 2 ms. The captures read 0.5 ms so that the tail overlap of a
# filtered capture (16640 samples at FS) is still inside the file
FILE_DURATION = 2e-3
FILE_SAMPLES = round(FILE_DURATION * FS)
READ_DURATION = 0.5e-3
READ_SAMPLES = round(READ_DURATION * FS)
TONE_FREQUENCIES = (-1e6, 2e6)

# 7680 samples at FS, longer than the lead overlap of READ_FILTER_ONLY (4352), and a
# divisor of the whole second that START_TIME falls on
STROBE = 0.5e-3

READ_SCALE_ONLY = {**SCALE_ONLY, 'duration': READ_DURATION}
READ_FILTER_ONLY = {**READ_SCALE_ONLY, 'analysis_bandwidth': 5e6}

PREROLL_COUNT = 12
PREROLL_FILLS = pytest.mark.parametrize(
    'fill', [0, 5, PREROLL_COUNT], ids=['none', 'straddling', 'all']
)


def file_capture(**kws):
    return ss.specs.FileCapture(**{**READ_SCALE_ONLY, **kws})


def assert_preroll_then_file(waveform, fill, file_rows, **tol):
    """assert that `waveform` is `fill` zeros followed by the start of `file_rows`"""
    waveform = to_numpy(waveform)
    assert not waveform[..., :fill].any(), 'pre-roll is not zero'
    assert_close(
        waveform[..., fill:], file_rows[..., : waveform.shape[-1] - fill], **tol
    )


# %% _split_preroll


@pytest.mark.parametrize(
    'start_index, count, expected',
    [
        (-5, 3, (3, 0, 0)),
        (-5, 8, (5, 0, 3)),
        (-8, 8, (8, 0, 0)),
        (0, 8, (0, 0, 8)),
        (7, 8, (0, 7, 8)),
    ],
    ids=['fully_negative', 'straddling', 'ends_at_zero', 'from_zero', 'positive'],
)
def test_split_preroll(start_index, count, expected):
    """the fill is the number of requested indices below zero. The file read starts at
    the first non-negative index and supplies the rest."""
    assert _split_preroll(start_index, count) == expected


# %% ZarrIQSource


@pytest.fixture(scope='module')
def zarr_iq_file(tmp_path_factory):
    """return the path, stored rows, and captures of a zarr store of the corrected
    `iq_waveform` of 2 single-tone captures on 2 ports at `FS`, with the coordinates
    that `ZarrIQSource.arm` reads from a sensor store"""
    import xarray as xr

    fields = {**SCALE_ONLY, 'duration': FILE_DURATION, 'snr': None}
    captures = [
        preset_capture('single_tone', **fields, frequency_offset=f)
        for f in TONE_FREQUENCIES
    ]
    ds = xr.concat(run_in_memory(preset_sweep('single_tone', captures)), dim='capture')
    rows = ds.sizes['capture']
    ds = ds.assign_coords(
        center_frequency=('capture', np.full(rows, CENTER_FREQUENCY)),
        gain=('capture', np.zeros(rows)),
        start_time=('capture', np.full(rows, START_TIME)),
    )
    path = tmp_path_factory.mktemp('zarr_iq') / 'iq.zarr'
    sa.dump(sa.open_store(path, mode='w'), ds)
    stored = sa.load(path).iq_waveform.values
    assert stored.shape == (len(captures), 2, FILE_SAMPLES)
    return SimpleNamespace(path=path, stored=stored, captures=captures)


def zarr_spec(zarr_iq_file, **select):
    return ss.specs.ZarrIQSource(
        path=str(zarr_iq_file.path),
        center_frequency=CENTER_FREQUENCY,
        master_clock_rate=FS,
        select=select,
    )


def zarr_rows(zarr_iq_file, capture_index):
    """return the stored rows of capture `capture_index`, in port order"""
    return zarr_iq_file.stored[capture_index]


@PREROLL_FILLS
def test_zarr_get_waveform_preroll(zarr_iq_file, xp, fill):
    source = ss.lib.sources.ZarrIQSource(zarr_spec(zarr_iq_file, capture_index=1))
    waveform = source.get_waveform(PREROLL_COUNT, -fill, port=1, xp=xp)
    assert waveform.shape == (1, PREROLL_COUNT)
    assert_preroll_then_file(waveform[0], fill, zarr_rows(zarr_iq_file, 1)[1])


def test_zarr_select_narrows_rows(zarr_iq_file):
    with pytest.raises(ValueError, match='expected 2 dimensions'):
        ss.lib.sources.ZarrIQSource(zarr_spec(zarr_iq_file))

    second = ss.lib.sources.ZarrIQSource(zarr_spec(zarr_iq_file, capture_index=1))
    assert second.get_info().num_rx_ports == 2
    waveform = second.get_waveform(16, 0, port=0, xp=np)
    assert_close(waveform[0], zarr_rows(zarr_iq_file, 1)[0, :16])


def test_zarr_store_without_a_port_dimension_reads_the_same_iq(zarr_iq_file, tmp_path):
    path = tmp_path / 'flat.zarr'
    flat = flat_rows(sa.load(zarr_iq_file.path).load())
    assert flat.iq_waveform.dims == ('capture', 'iq_index')
    sa.dump(sa.open_store(path, mode='w'), flat)

    everything = ss.lib.sources.ZarrIQSource(zarr_spec(SimpleNamespace(path=path)))
    assert everything.get_info().num_rx_ports == 4

    results = []
    for store in (path, zarr_iq_file.path):
        source = zarr_spec(SimpleNamespace(path=store), capture_index=1)
        raw = acquire_corrected(ss.bindings.zarr_iq, file_capture(), source=source).raw
        results.append(raw)
    np.testing.assert_array_equal(to_numpy(results[0].x), to_numpy(results[1].x))
    assert results[0].info == results[1].info


def test_zarr_store_with_an_iq_index_coordinate_is_read(zarr_iq_file, tmp_path):
    ds = sa.load(zarr_iq_file.path).load()
    ds = ds.assign_coords(iq_index=np.arange(ds.sizes['iq_index'], dtype='uint64'))
    path = tmp_path / 'indexed.zarr'
    sa.dump(sa.open_store(path, mode='w'), ds)

    spec = zarr_spec(SimpleNamespace(path=path), capture_index=1)
    source = ss.lib.sources.ZarrIQSource(spec)
    waveform = source.get_waveform(16, 0, port=0, xp=np)

    assert_close(waveform[0], zarr_rows(zarr_iq_file, 1)[0, :16])


@pytest.mark.parametrize('port, ok', [(1, True), (2, False)], ids=['last', 'one_past'])
def test_zarr_port_bound(zarr_iq_file, port, ok):
    source = ss.lib.sources.ZarrIQSource(zarr_spec(zarr_iq_file, capture_index=0))
    if ok:
        source.get_waveform(4, 0, port=port, xp=np)
    else:
        with pytest.raises(ValueError, match='exceeds data channel count'):
            source.get_waveform(4, 0, port=port, xp=np)


@pytest.mark.parametrize(
    'dtype, expected', [(None, 'complex64'), ('complex128', 'complex128')], ids=str
)
def test_zarr_get_waveform_dtype(zarr_iq_file, dtype, expected):
    source = ss.lib.sources.ZarrIQSource(zarr_spec(zarr_iq_file, capture_index=0))
    waveform = source.get_waveform(8, 0, port=0, xp=np, dtype=dtype)
    assert waveform.dtype == np.dtype(expected)
    assert_close(waveform[0], zarr_rows(zarr_iq_file, 0)[0, :8])


@pytest.mark.parametrize('lead', [0, 512], ids=['no_lead', 'lead'])
def test_zarr_read_timestamps(zarr_iq_file, lead):
    """the first chunk is stamped with the `start_time` of the store less the lead
    overlap pre-roll before file index 0. Later chunks return 0, current behavior and
    not a contract: `Controller.read_iq` keeps only the first stamp."""
    source = ss.lib.sources.ZarrIQSource(zarr_spec(zarr_iq_file, capture_index=0))
    source.setup()
    source.arm(file_capture())
    source.trigger((lead, 0))
    bufs = [np.empty(16, dtype='complex64') for _ in range(2)]

    count, first_ns = source.read(bufs, 0, 8)
    assert count == 8
    assert first_ns == int(START_TIME.astype('int64')) - round(lead * 1e9 / FS)
    _, later_ns = source.read(bufs, 8, 8)
    assert later_ns == 0


def test_zarr_reads_after_one_arm_are_stamped_one_read_apart(zarr_iq_file):
    """a second read at buffer position 0 after one `arm` is stamped one read duration
    after the first, with the `start_time` of the store still at file index 0"""
    lead = 512
    count = 8
    source = ss.lib.sources.ZarrIQSource(zarr_spec(zarr_iq_file, capture_index=0))
    source.setup()
    source.arm(file_capture())
    source.trigger((lead, 0))
    bufs = [np.empty(count, dtype='complex64') for _ in range(2)]

    _, first_ns = source.read(bufs, 0, count)
    _, second_ns = source.read(bufs, 0, count)

    assert first_ns == int(START_TIME.astype('int64')) - round(lead * 1e9 / FS)
    assert second_ns - first_ns == round(count * 1e9 / FS)


def test_zarr_acquisition_info(zarr_iq_file):
    """`arm` fills the acquisition metadata from the coordinates of the store"""
    source = zarr_spec(zarr_iq_file, capture_index=1)
    raw = acquire_corrected(ss.bindings.zarr_iq, file_capture(), source=source).raw
    assert raw.info.center_frequency == CENTER_FREQUENCY
    assert raw.radio.center_frequency == CENTER_FREQUENCY
    assert raw.info.backend_sample_rate == FS
    assert raw.info.port == (0, 1)
    assert raw.info.gain == (0.0, 0.0)


def test_zarr_source_rejects_a_center_frequency_other_than_the_store(zarr_iq_file):
    spec = zarr_spec(zarr_iq_file, capture_index=1)
    spec = spec.replace(center_frequency=2 * CENTER_FREQUENCY)
    with pytest.raises(ValueError, match='center_frequency'):
        acquire_corrected(ss.bindings.zarr_iq, file_capture(), source=spec)


def test_zarr_acquire_layout(zarr_iq_file):
    """the raw acquisition is [zero pre-roll | file from index 0 | file tail]"""
    spec = zarr_spec(zarr_iq_file, capture_index=1)
    capture = file_capture()
    lead, tail = ss.lib.compute.get_correction_overlaps(capture, spec, None)
    raw = acquire_corrected(ss.bindings.zarr_iq, capture, source=spec).raw
    assert raw.x.shape == (2, lead + READ_SAMPLES + tail)
    assert_preroll_then_file(raw.x, lead, zarr_rows(zarr_iq_file, 1))


def test_zarr_acquire_layout_with_a_trigger_strobe(zarr_iq_file):
    """the strobe grid is referenced to the `start_time` of the store at file index 0.
    With a lead overlap shorter than the strobe period, the first grid edge after the
    pre-roll is file index 0, and file index 0 stays at corrected sample 0."""
    spec = zarr_spec(zarr_iq_file, capture_index=1).replace(trigger_strobe=STROBE)
    capture = file_capture(**READ_FILTER_ONLY)
    lead, _ = ss.lib.compute.get_correction_overlaps(capture, spec, None)
    assert 0 < lead < round(STROBE * FS)

    raw = acquire_corrected(ss.bindings.zarr_iq, capture, source=spec).raw

    assert_preroll_then_file(raw.x, lead, zarr_rows(zarr_iq_file, 1))


@pytest.mark.parametrize('capture_index', [0, 1], ids=['first', 'second'])
def test_zarr_round_trip_scale_only(zarr_iq_file, capture_index):
    """without resampling or filtering the corrected capture is the stored waveform
    from index 0, bit for bit"""
    source = zarr_spec(zarr_iq_file, capture_index=capture_index)
    stages = acquire_corrected(ss.bindings.zarr_iq, file_capture(), source=source)
    corrected = stages.corrected
    expected = zarr_rows(zarr_iq_file, capture_index)[:, :READ_SAMPLES]
    assert filtered(corrected).dtype == expected.dtype
    np.testing.assert_array_equal(to_numpy(filtered(corrected)), expected)


def test_zarr_round_trip_filtered(zarr_iq_file):
    """the zero pre-roll is a step at index 0 for the FIR, and the ringing spans the
    first ``FILTER_SIZE//2`` output samples. The interior is the stored in-band tone
    to within the passband ripple of the FIR."""
    source = zarr_spec(zarr_iq_file, capture_index=1)
    capture = file_capture(**READ_FILTER_ONLY)
    corrected = acquire_corrected(ss.bindings.zarr_iq, capture, source=source).corrected
    expected = zarr_rows(zarr_iq_file, 1)[:, :READ_SAMPLES]
    assert filtered(corrected).shape == expected.shape
    assert_close(
        interior(filtered(corrected), FILTER_SIZE // 2),
        interior(expected, FILTER_SIZE // 2),
        sigma=FIR_LEAKAGE,
    )


def test_zarr_sweep_rejects_a_cellular_measurement(zarr_iq_file):
    analysis = ss.specs.BuiltinAnalyses.from_dict({
        'cellular_5g_pss_sync': {'subcarrier_spacing': 30e3}
    })
    capture = file_capture(sample_rate=30.72e6, duration=10e-3)
    with pytest.raises(sa.specs.ValidationError) as info:
        ss.bindings.zarr_iq.sensor.sweep_spec_cls(
            source=zarr_spec(zarr_iq_file), captures=(capture,), analysis=analysis
        )
    message = str(info.value)
    assert message.startswith('$.analysis.cellular_5g_pss_sync: ')
    assert 'must be a CellularContext, not a RadioContext' in message
    assert message.endswith('at $.captures[0]')


CELL_STORE_FREQUENCY = 1e9
# the minimum sample rate of the cellular action at a 30 kHz subcarrier spacing
CELL_STORE_RATE = 26.88e6


@pytest.fixture(scope='module')
def cell_store(tmp_path_factory):
    fields = {**SCALE_ONLY, 'port': 0, 'duration': 20e-3, 'snr': None}
    fields['sample_rate'] = CELL_STORE_RATE
    capture = preset_capture('single_tone', **fields, frequency_offset=1e6)
    (ds,) = run_in_memory(preset_sweep('single_tone', [capture]))
    ds = ds.assign_coords(
        center_frequency=('capture', [CELL_STORE_FREQUENCY]),
        gain=('capture', [0.0]),
        start_time=('capture', [START_TIME]),
    )
    path = tmp_path_factory.mktemp('cell_store') / 'iq.zarr'
    sa.dump(sa.open_store(path, mode='w'), ds)
    return path


def test_zarr_cellular_sweep_counts_the_candidate_ssbs_at_the_store_frequency(
    cell_store,
):
    # SSB case C has 4 candidate SSBs at the 1 GHz of `CELL_STORE_FREQUENCY` (3GPP TS
    # 38.213 §4.1)
    source = ss.specs.ZarrIQSource(
        path=str(cell_store),
        center_frequency=CELL_STORE_FREQUENCY,
        master_clock_rate=CELL_STORE_RATE,
    )
    capture = ss.specs.CellFileCapture(
        port=0,
        sample_rate=CELL_STORE_RATE,
        duration=10e-3,
        analysis_bandwidth=5e6,
        ssb_case='c',
    )
    analysis = sa.specs.Cellular5GNRAnalysis(
        cellular_5g_pss_correlation=sa.specs.Cellular5GNRSSBCorrelatorSettings()
    )
    spec = ss.bindings.zarr_iq_cellular.sensor.sweep_spec_cls(
        source=source,
        captures=(capture,),
        analysis=analysis,
        sink=ss.specs.ZarrSink(path=None),
    )
    (ds,) = run_in_memory(spec)
    assert ds.cellular_5g_pss_correlation.sizes['cellular_ssb_beam_index'] == 4
    assert ds.center_frequency.item() == CELL_STORE_FREQUENCY


def test_zarr_power_units_of_a_synthetic_store(zarr_iq_file):
    """a store written by the synthetic sources has ``'√mW'`` on `iq_waveform` and the
    family ``'mW'``"""
    assert sa.load(zarr_iq_file.path).iq_waveform.attrs['units'] == '√mW'
    source = ss.lib.sources.ZarrIQSource(zarr_spec(zarr_iq_file, capture_index=0))
    assert source.power_units() == 'mW'


@pytest.mark.parametrize(
    'units, expected', [('√FS', 'FS'), (None, 'a.u.')], ids=['full_scale', 'no_attr']
)
def test_zarr_power_units_follow_the_units_attr(
    zarr_iq_file, tmp_path, units, expected
):
    """the family is read from the `units` attr of `iq_waveform`: the voltage unit
    ``'√FS'`` of an uncalibrated acquisition selects ``'FS'``, and a missing attr
    selects ``'a.u.'``"""
    ds = sa.load(zarr_iq_file.path).load()
    if units is None:
        del ds.iq_waveform.attrs['units']
    else:
        ds.iq_waveform.attrs['units'] = units
    path = tmp_path / 'rewritten.zarr'
    sa.dump(sa.open_store(path, mode='w'), ds)

    spec = zarr_spec(zarr_iq_file, capture_index=0).replace(path=str(path))
    assert ss.lib.sources.ZarrIQSource(spec).power_units() == expected


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        'ZarrIQSource.get_resampler passes the file sample rate as master_clock_rate '
        'without pinning backend_sample_rate, so design_resampler is free to choose '
        'an integer divisor of the file rate as fs_sdr that the file cannot supply'
    ),
)
def test_zarr_resampler_pins_file_rate(zarr_iq_file):
    """a capture at half the file rate is resampled from the file rate"""
    spec = zarr_spec(zarr_iq_file, capture_index=0)
    capture = ss.specs.FileCapture(
        port=(0, 1),
        sample_rate=FS / 2,
        duration=READ_DURATION,
        analysis_bandwidth=float('inf'),
    )
    with ss.bindings.zarr_iq.from_source_spec(spec) as ctrl:
        ctrl._arm_spec(capture)
        design = ctrl.get_resampler()
    assert design['fs_sdr'] == FS
    assert design['nfft'] == 2 * design['nfft_out']


# %% MATSource


@pytest.fixture(scope='module')
def mat_files(tmp_path_factory):
    """return ``.mat`` files with a ``'waveform'`` matrix of 1 and of 2 tone rows, keyed
    by row count. Each file also contains the matrix at twice the amplitude under
    the key ``'scaled'``."""
    from scipy.io import savemat

    root = tmp_path_factory.mktemp('mat')
    files = {}
    for rows in (1, 2):
        tone = {'frequency_offset': TONE_FREQUENCIES[0], 'count': FILE_SAMPLES}
        waveform = testing.single_tone(None, FS, ports=rows, **tone)
        path = root / f'{rows}row.mat'
        savemat(path, {'waveform': waveform, 'scaled': 2 * waveform})
        files[rows] = SimpleNamespace(path=path, waveform=waveform, scaled=2 * waveform)
    return files


def mat_spec(mat_file, **kws):
    return ss.specs.MATSource(path=str(mat_file.path), master_clock_rate=FS, **kws)


def mat_waveform(
    mat_file: SimpleNamespace, fill: int, **spec_kws: object
) -> np.ndarray:
    """return `PREROLL_COUNT` samples of port 0 of `mat_file` from index ``-fill``"""
    source = ss.lib.sources.MATSource(mat_spec(mat_file, **spec_kws))
    try:
        return source.get_waveform(PREROLL_COUNT, -fill, port=0, xp=np)
    finally:
        source.close()


@PREROLL_FILLS
def test_mat_get_waveform_preroll(mat_files, array_backend, fill):
    """the default `key` ``'waveform'`` applies when the spec leaves `key` unset"""
    waveform = mat_waveform(mat_files[1], fill, array_backend=array_backend)
    assert waveform.shape == (1, PREROLL_COUNT)
    assert_preroll_then_file(waveform, fill, mat_files[1].waveform)


def test_mat_key_selects_the_named_variable(mat_files):
    waveform = mat_waveform(mat_files[1], 0, key='scaled')
    assert_preroll_then_file(waveform, 0, mat_files[1].scaled)


@pytest.mark.parametrize(
    'spec_kws, expected', [({}, 'a.u.'), ({'power_units': 'FS'}, 'FS')], ids=str
)
def test_mat_power_units_are_the_spec_field(mat_files, spec_kws, expected):
    """a MAT file has no known scale: the family is ``'a.u.'`` unless the spec sets
    `power_units`"""
    source = ss.lib.sources.MATSource(mat_spec(mat_files[1], **spec_kws))
    try:
        assert source.power_units() == expected
    finally:
        source.close()


def test_mat_missing_file(tmp_path):
    spec = ss.specs.MATSource(path=str(tmp_path / 'absent.mat'), master_clock_rate=FS)
    with pytest.raises(IOError, match='does not exist'):
        ss.lib.sources.MATSource(spec)


@pytest.mark.parametrize(
    'rows, port', [(1, 0), (2, (0, 1))], ids=['one_row', 'two_rows']
)
def test_mat_round_trip_scale_only(mat_files, rows, port):
    """each capture port reads the file row of the same index"""
    capture = file_capture(port=port)
    stages = acquire_corrected(
        ss.bindings.mat_file, capture, source=mat_spec(mat_files[rows])
    )
    assert stages.raw.info.backend_sample_rate == FS
    expected = mat_files[rows].waveform[:, :READ_SAMPLES]
    np.testing.assert_array_equal(to_numpy(filtered(stages.corrected)), expected)


@pytest.fixture(scope='module')
def mat_file_1row(mat_files):
    return mat_files[1]


@pytest.fixture(scope='module')
def npy_file(tmp_path_factory):
    """return a ``.npy`` file with the 1 tone row of `mat_files`"""
    root = tmp_path_factory.mktemp('npy')
    tone = {'frequency_offset': TONE_FREQUENCIES[0], 'count': FILE_SAMPLES}
    waveform = testing.single_tone(None, FS, ports=1, **tone)
    path = root / '1row.npy'
    np.save(path, waveform)
    return SimpleNamespace(path=path, waveform=waveform)


@pytest.mark.parametrize(
    'file', [lf('mat_file_1row'), lf('npy_file')], ids=['mat', 'npy']
)
def test_mat_loop_repeats_file(file):
    """with ``loop=True`` a capture longer than the file wraps around to index 0"""
    duration = 1.5 * FILE_DURATION
    capture = file_capture(port=0, duration=duration)
    stages = acquire_corrected(
        ss.bindings.mat_file, capture, source=mat_spec(file, loop=True)
    )
    corrected = stages.corrected
    file = file.waveform
    count = round(duration * FS)
    expected = np.concatenate([file, file[:, : count - FILE_SAMPLES]], axis=1)
    np.testing.assert_array_equal(to_numpy(filtered(corrected)), expected)


# %% TDMSSource

TDMS_REFERENCE_LEVEL_DBM = 10.0
INT16_FULL_SCALE = np.iinfo(np.int16).max


@pytest.fixture(scope='module')
def tdms_file(tmp_path_factory):
    """return a TDMS file in the header plus int16 I/Q layout that `TDMSSource` reads,
    quantized from a tone with full-scale int16 at the reference level in dBm.

    The fixture skips where nptdms is not installed.
    """
    pytest.importorskip('nptdms')
    from nptdms import ChannelObject, GroupObject, TdmsWriter

    tone = testing.single_tone(
        None, FS, frequency_offset=TONE_FREQUENCIES[0], ports=1, count=FILE_SAMPLES
    )[0]
    amplitude = 10 ** (TDMS_REFERENCE_LEVEL_DBM / 20)
    i = np.round(tone.real / amplitude * INT16_FULL_SCALE).astype('int16')
    q = np.round(tone.imag / amplitude * INT16_FULL_SCALE).astype('int16')

    path = tmp_path_factory.mktemp('tdms') / 'iq.tdms'
    reference_level = np.array([TDMS_REFERENCE_LEVEL_DBM])
    with TdmsWriter(str(path)) as writer:
        writer.write_segment([
            GroupObject('header'),
            ChannelObject('header', 'IQ_samples_per_second', np.array([FS])),
            ChannelObject('header', 'carrier_frequency', np.array([CENTER_FREQUENCY])),
            ChannelObject('header', 'total_samples', np.array([FILE_SAMPLES])),
            ChannelObject('header', 'reference_level_dBm', reference_level),
            GroupObject('iq'),
            ChannelObject('iq', 'I', i),
            ChannelObject('iq', 'Q', q),
        ])

    waveform = (i.astype('float64') + 1j * q) / INT16_FULL_SCALE * amplitude
    return SimpleNamespace(path=path, waveform=waveform)


def tdms_spec(tdms_file, **kws):
    kws.setdefault('master_clock_rate', FS)
    return ss.specs.TDMSSource(path=str(tdms_file.path), **kws)


# int16 -> float32 is exact. The scale and the product each round once
TDMS_SCALING_TOL = {'rtol': accum_rtol(np.float32, 2)}


def test_tdms_source_rejects_a_center_frequency_other_than_the_header(tdms_file):
    spec = tdms_spec(tdms_file, center_frequency=2 * CENTER_FREQUENCY)
    with pytest.raises(ValueError, match='carrier_frequency'):
        ss.lib.sources.TDMSSource(spec)
    assert ss.lib.sources.TDMSSource(
        tdms_spec(tdms_file, center_frequency=CENTER_FREQUENCY)
    )


def test_tdms_info_has_one_port_per_iq_channel_pair(tdms_file):
    source = ss.lib.sources.TDMSSource(tdms_spec(tdms_file))
    assert source.get_info().num_rx_ports == 1


def test_tdms_power_units_are_milliwatts_at_the_reference_level(tdms_file):
    """full-scale int16 maps to the reference level of the header in dBm. The
    unit-magnitude tone of the file is then 0 dBm in the read waveform."""
    source = ss.lib.sources.TDMSSource(tdms_spec(tdms_file))
    waveform = source.get_waveform(READ_SAMPLES, 0, port=0, xp=np)
    peak_dBm = 10 * np.log10(np.abs(waveform).max() ** 2)
    expected_dBm = 10 * np.log10(np.abs(tdms_file.waveform).max() ** 2)
    assert source.power_units() == 'mW'
    assert expected_dBm == pytest.approx(0.0, abs=0.01)
    assert peak_dBm == pytest.approx(expected_dBm, abs=0.01)


@PREROLL_FILLS
def test_tdms_get_waveform_preroll(tdms_file, xp, fill):
    source = ss.lib.sources.TDMSSource(tdms_spec(tdms_file))
    waveform = source.get_waveform(PREROLL_COUNT, -fill, port=0, xp=xp)
    assert waveform.shape == (PREROLL_COUNT,)
    assert waveform.dtype == np.dtype('complex64')
    assert_preroll_then_file(waveform, fill, tdms_file.waveform, **TDMS_SCALING_TOL)


def test_tdms_resampler_uses_header_rate(tdms_file):
    """the sample rate of the file header, not the `master_clock_rate` of the spec, is
    the input rate of the resampler"""
    capture = ss.specs.FileCapture(
        port=0, sample_rate=FS / 2, duration=READ_DURATION, analysis_bandwidth=math.inf
    )
    with ss.bindings.tdms_file.from_source_spec(
        tdms_spec(tdms_file, master_clock_rate=2 * FS)
    ) as ctrl:
        ctrl._arm_spec(capture)
        design = ctrl.get_resampler()
    assert design['fs_sdr'] == FS
    assert design['nfft'] == 2 * design['nfft_out']


def test_tdms_round_trip_scale_only(tdms_file):
    capture = file_capture(port=0)
    source = tdms_spec(tdms_file)
    stages = acquire_corrected(ss.bindings.tdms_file, capture, source=source)
    assert stages.raw.info.center_frequency == CENTER_FREQUENCY
    assert_close(
        filtered(stages.corrected)[0],
        tdms_file.waveform[:READ_SAMPLES],
        **TDMS_SCALING_TOL,
    )


# %% get_waveform past the end of the file


@pytest.mark.parametrize(
    'file, open_source, match',
    [
        pytest.param(
            lf('zarr_iq_file'),
            lambda f: ss.lib.sources.ZarrIQSource(zarr_spec(f, capture_index=0)),
            'file capture length',
            id='zarr',
        ),
        pytest.param(
            lf('mat_files'),
            lambda f: ss.lib.sources.MATSource(mat_spec(f[1])),
            'too few samples',
            id='mat',
        ),
        pytest.param(
            lf('tdms_file'),
            lambda f: ss.lib.sources.TDMSSource(tdms_spec(f)),
            'file capture length',
            id='tdms',
        ),
    ],
)
def test_request_past_end(file, open_source, match):
    """without `loop`, a read that ends on the last file sample succeeds and one that
    ends past it is an error"""
    source = open_source(file)
    try:
        source.get_waveform(8, FILE_SAMPLES - 8, port=0, xp=np)
        with pytest.raises(ValueError, match=match):
            source.get_waveform(8, FILE_SAMPLES - 7, port=0, xp=np)
    finally:
        source.close()


# %% acquisition_info_cls


@pytest.mark.parametrize(
    'binding',
    [ss.bindings.zarr_iq, ss.bindings.mat_file, ss.bindings.tdms_file],
    ids=['zarr', 'mat', 'tdms'],
)
def test_file_bindings_resolve_file_acquisition_info(binding):
    """the acquisition metadata class of every file source is `FileAcquisitionInfo`"""
    cls = ss.lib.sources.acquisition_info_cls(binding.sensor.source_cls)
    assert cls is ss.specs.FileAcquisitionInfo
