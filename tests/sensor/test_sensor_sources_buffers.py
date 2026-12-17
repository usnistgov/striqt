"""striqt.sensor.lib.sources.buffers: read-count arithmetic, trigger alignment,
transport casting, IQ reuse, and receive buffer allocation
"""

from __future__ import annotations

from fractions import Fraction
from math import ceil
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, strategies as st
from numeric_checks import assert_close
from soapy_factories import soapy_capture, source_spec
from sweep_strategies import SOURCE
from synthetic_sources import (
    PRESETS,
    RESAMPLE_FILTER,
    SCALE_ONLY,
    fs_sdr,
    preset_capture,
    source_count,
)

import striqt.sensor as ss
import striqt.waveform as sw
from striqt.sensor.lib.sources import buffers

# exact in binary, so the holdoff sample counts derived here match to the last bit
HOLDOFF_TIME = 2**-10
STROBE_TIME = 2**-12


def stub_controller(
    capture: ss.specs.SensorCapture,
    source: ss.specs.Source = SOURCE,
) -> SimpleNamespace:
    """return a namespace with the controller attributes that `ReceiveBuffers` and
    `_alloc_empty_iq` read"""
    return SimpleNamespace(capture_spec=capture, source_spec=source)


SOAPY_SOURCE = source_spec()


def receive_buffers(
    capture: ss.specs.SensorCapture, source: ss.specs.Source = SOAPY_SOURCE
) -> buffers.ReceiveBuffers:
    return buffers.ReceiveBuffers(stub_controller(capture, source))


def int16_receive_buffer(
    ports: int,
    acquired: int,
    width: int,
    *,
    start: int = 0,
    pinned: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """return a ``(ports, width)`` complex64 receive buffer with int16 (I, Q) pairs in
    its int16 columns ``[2*start, 2*(start + acquired))``, and the ``(ports, acquired)``
    complex64 array that `cast_iq` returns from that span.

    Args:
        rng: the generator of draws over the full int16 range, or None for a ramp
        pinned: True allocates the buffer with `cupyx.empty_pinned`
    """
    shape = (ports, 2 * acquired)
    if rng is None:
        pairs = np.arange(ports * 2 * acquired).reshape(shape).astype('int16')
    else:
        pairs = rng.integers(-32768, 32768, size=shape, dtype='int16')
    if pinned:
        import cupyx

        buffer = cupyx.empty_pinned((ports, width), dtype='complex64')
    else:
        buffer = np.zeros((ports, width), dtype='complex64')
    buffer.view('int16')[:, 2 * start : 2 * (start + acquired)] = pairs
    expected = pairs[:, 0::2].astype('float32') + 1j * pairs[:, 1::2].astype('float32')
    return buffer, expected.astype('complex64')


# %% get_read_count


@pytest.mark.parametrize('preset', list(PRESETS), ids=list(PRESETS))
def test_get_read_count_is_the_source_rate_sample_count_plus_overlap(preset):
    """the read count is the source-rate record of the capture, with a half sample
    rounded up, plus the requested overlap"""
    capture = preset_capture('single_tone', **PRESETS[preset])
    expected = source_count(capture, SOURCE) + 100

    assert buffers.get_read_count(capture, SOURCE, overlap=100) == expected


def test_get_read_count_holdoff_adds_transient_and_two_strobe_periods():
    """the holdoff padding covers the transient plus 2 strobe periods at the source
    rate. Without `include_holdoff` neither setting contributes."""
    source = source_spec(
        transient_holdoff_time=HOLDOFF_TIME, trigger_strobe=STROBE_TIME
    )
    capture = soapy_capture()
    base = round(capture.duration * capture.sample_rate)
    padding = ceil(fs_sdr(capture, source) * (HOLDOFF_TIME + 2 * STROBE_TIME))

    assert (
        buffers.get_read_count(capture, source, include_holdoff=True) == base + padding
    )
    assert buffers.get_read_count(capture, source, include_holdoff=False) == base


@pytest.mark.parametrize('overlap', [-2, 2.5], ids=['negative', 'fractional'])
def test_get_read_count_rejects_invalid_overlap(overlap):
    capture = preset_capture('single_tone', **SCALE_ONLY)
    with pytest.raises(ValueError):
        buffers.get_read_count(capture, SOURCE, overlap=overlap)


# %% find_trigger_holdoff


@pytest.mark.parametrize(
    'fields',
    [{}, {'sample_rate': 15.36e6, 'analysis_bandwidth': float('inf')}],
    ids=['whole_strobe', 'fractional_strobe'],
)
@given(
    start_time_ns=st.integers(min_value=0, max_value=10**13),
    strobe_us=st.integers(min_value=1, max_value=200),
    start_overlap=st.integers(min_value=0, max_value=5000).map(lambda k: 2 * k),
    rearmed=st.booleans(),
)
def test_find_trigger_holdoff_ends_on_the_first_strobe_edge_past_the_minimum(
    fields, start_time_ns, strobe_us, start_overlap, rearmed
):
    """end the holdoff at the sample nearest the first strobe edge past the minimum.

    The minimum is the overlap plus, on a fresh arm, the transient holdoff. With the
    15.36 MS/s capture, a strobe period of 1 µs is 15.36 source samples.
    """
    strobe = strobe_us * 1e-6
    source = source_spec(transient_holdoff_time=HOLDOFF_TIME, trigger_strobe=strobe)
    capture = soapy_capture(**fields)
    fs = Fraction(fs_sdr(capture, source))
    state = SimpleNamespace(start_time_ns=0 if rearmed else None)

    holdoff = buffers.find_trigger_holdoff(
        source, capture, state, start_time_ns, start_overlap=start_overlap
    )

    min_holdoff = start_overlap + (0 if rearmed else round(HOLDOFF_TIME * fs))
    strobe_ns = strobe_us * 1000
    # a strobe edge up to half a sample before sample `min_holdoff` rounds to
    # `min_holdoff`
    min_time_ns = start_time_ns + (min_holdoff - Fraction(1, 2)) * 10**9 / fs
    edge_ns = ceil(min_time_ns / strobe_ns) * strobe_ns
    edge = (edge_ns - start_time_ns) * fs / 10**9

    assert holdoff >= min_holdoff
    assert abs(holdoff - edge) <= Fraction(1, 2)


@pytest.mark.parametrize('trigger_strobe', [None, 0], ids=['none', 'zero'])
def test_find_trigger_holdoff_without_a_strobe_is_overlap_plus_transient(
    trigger_strobe,
):
    source = source_spec(
        transient_holdoff_time=HOLDOFF_TIME, trigger_strobe=trigger_strobe
    )
    capture = soapy_capture()
    transient = round(HOLDOFF_TIME * fs_sdr(capture, source))

    fresh = SimpleNamespace(start_time_ns=None)
    holdoff = buffers.find_trigger_holdoff(source, capture, fresh, 12345, 40)
    assert holdoff == 40 + transient
    rearmed = SimpleNamespace(start_time_ns=12345)
    assert buffers.find_trigger_holdoff(source, capture, rearmed, 12345, 40) == 40


# %% cast_iq


@pytest.mark.parametrize('transport', ['complex64', 'int16'])
def test_cast_iq_start_skips_the_holdoff(transport):
    source = (
        SOURCE if transport == 'complex64' else source_spec(transport_dtype=transport)
    )
    ports, start, acquired, width = 2, 37, 300, 500
    if transport == 'int16':
        buffer, expected = int16_receive_buffer(
            ports, acquired, width, start=start, rng=np.random.default_rng(0)
        )
        buffer.view('int16')[0, 2 * start : 2 * start + 2] = (-32768, 32767)
        expected[0, 0] = -32768 + 32767j
    else:
        buffer = np.arange(ports * width, dtype='float32').reshape(ports, width)
        buffer = buffer.astype('complex64')
        expected = buffer[:, start : start + acquired].copy()

    out = buffers.cast_iq(source, buffer, acquired, start=start)

    assert out.dtype == np.complex64
    assert out.shape == (ports, acquired)
    assert out.flags.c_contiguous
    assert out.base is None
    assert not np.shares_memory(out, buffer)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize('start', [201, -1], ids=['past_end', 'negative_start'])
def test_cast_iq_rejects_a_span_past_the_buffer(start):
    buffer = np.zeros((2, 500), dtype='complex64')
    with pytest.raises(ValueError):
        buffers.cast_iq(SOURCE, buffer, 300, start=start)


@pytest.mark.namespaces('cupy')
def test_cast_iq_cupy_returns_a_device_array(xp):
    source = SOURCE.replace(array_backend='cupy')
    buffer = (np.arange(24, dtype='float32') * (1 - 2j)).reshape(2, 12)
    buffer = buffer.astype('complex64')

    out = buffers.cast_iq(source, buffer, buffer.shape[1])

    assert sw.is_cupy_array(out)
    assert_close(out, buffer)


@pytest.mark.namespaces('cupy')
@pytest.mark.parametrize('start', [0, 1023], ids=['row_head', 'odd_start'])
def test_cast_iq_cupy_int16_equals_the_host_cast(xp, start):
    source = source_spec(transport_dtype='int16', array_backend='cupy')
    ports, acquired = 2, 1 << 21
    width = start + acquired + 4096
    buffer, expected = int16_receive_buffer(
        ports, acquired, width, start=start, pinned=True, rng=np.random.default_rng(0)
    )

    out = buffers.cast_iq(source, buffer, acquired, start=start)
    xp.cuda.get_current_stream().synchronize()

    assert sw.is_cupy_array(out)
    assert out.dtype == np.complex64
    assert out.shape == (ports, acquired)
    assert out.flags.c_contiguous
    np.testing.assert_array_equal(out.get(), expected)


# %% get_dtype_scale


def test_get_dtype_scale_of_int16_is_the_full_scale_reciprocal():
    full_scale = np.iinfo(np.int16).max
    assert buffers.get_dtype_scale('int16') == pytest.approx(1 / full_scale, rel=0)


# %% is_reusable

_C1 = preset_capture('single_tone', **RESAMPLE_FILTER)
# host_resample changes fs_sdr unless the rate divides the master clock
_C_DIVISOR = preset_capture(
    'single_tone', **{**SCALE_ONLY, 'sample_rate': 12.5e6, 'duration': 1e-3}
)

_CELL = ss.specs.CellCapture(
    port=0,
    center_frequency=3.5e9,
    gain=0,
    sample_rate=_C1.sample_rate,
    duration=_C1.duration,
    analysis_bandwidth=_C1.analysis_bandwidth,
)

_CELL_FILE = ss.specs.CellFileCapture(
    port=0,
    sample_rate=_C1.sample_rate,
    duration=_C1.duration,
    analysis_bandwidth=_C1.analysis_bandwidth,
)

REUSE_CASES = {
    'identical': (_C1, _C1, True),
    'analysis_bandwidth_finite': (_C1, _C1.replace(analysis_bandwidth=4e6), True),
    'analysis_bandwidth_removed': (
        _C1,
        _C1.replace(analysis_bandwidth=float('inf')),
        False,
    ),
    # 5 and 4.9 MHz both decimate the clock by 10 but snap to different lo_offsets
    'lo_shift_new_offset': (
        _C1.replace(lo_shift='left'),
        _C1.replace(lo_shift='left', analysis_bandwidth=4.9e6),
        False,
    ),
    'sample_rate_same_fs_sdr': (_C1, _C1.replace(sample_rate=6e6), True),
    'backend_sample_rate_same_fs_sdr': (
        _C_DIVISOR,
        _C_DIVISOR.replace(backend_sample_rate=_C_DIVISOR.sample_rate),
        True,
    ),
    'host_resample_same_fs_sdr': (
        _C_DIVISOR,
        _C_DIVISOR.replace(host_resample=True),
        True,
    ),
    'host_resample_new_fs_sdr': (
        preset_capture('single_tone', **SCALE_ONLY),
        preset_capture('single_tone', **{**SCALE_ONLY, 'host_resample': True}),
        False,
    ),
    'port': (_C1, _C1.replace(port=0), False),
    'frequency_offset': (_C1, _C1.replace(frequency_offset=1e5), False),
    'duration': (_C1, _C1.replace(duration=1e-3), False),
    'cell_channel_fields': (
        _CELL,
        _CELL.replace(
            ssb_frequency_offset=30e3,
            ssb_case='c',
            guard_bandwidth_lower=1e6,
            guard_bandwidth_upper=2e6,
            frame_slots='dddsuudddddddsuudddd',
            special_symbols='ddddddfffffffu',
        ),
        True,
    ),
    'cell_center_frequency': (_CELL, _CELL.replace(center_frequency=3.6e9), False),
    'cell_file_channel_fields': (
        _CELL_FILE,
        _CELL_FILE.replace(ssb_frequency_offset=30e3, ssb_case='c'),
        True,
    ),
    'cell_file_duration': (_CELL_FILE, _CELL_FILE.replace(duration=1e-3), False),
    'none_first': (None, _C1, False),
    'none_second': (_C1, None, False),
}


@pytest.mark.parametrize('case', list(REUSE_CASES), ids=list(REUSE_CASES))
def test_is_reusable(case):
    c1, c2, expected = REUSE_CASES[case]
    if expected and c1 is not None:
        assert fs_sdr(c1) == fs_sdr(c2)
    assert buffers.is_reusable(c1, c2, SOURCE.master_clock_rate) is expected


# %% ReceiveBuffers carryover


def test_carryover_round_trip_copies_the_tail_into_the_next_head():
    capture = soapy_capture(duration=2e-3)
    rb = receive_buffers(capture)
    unused = 7
    lead = 4
    t0 = 1_000_000_000_123
    previous = (np.arange(2 * 40) * (1 + 2j)).reshape(2, 40).astype('complex64')
    tail = previous[:, -unused:].copy()
    rb.stash_carryover(
        previous, t0, unused_sample_count=unused, capture=capture, start_overlap=lead
    )
    # a stash that aliased `previous` would carry these zeros into the next head
    previous[:] = 0

    samples = np.full((2, 40), -1 - 1j, dtype='complex64')
    start_ns, count = rb.apply(samples)

    fs = fs_sdr(capture, SOAPY_SOURCE)
    assert count == unused
    assert start_ns == t0 + round(1e9 * (40 - unused - lead) / fs)
    np.testing.assert_array_equal(samples[:, :unused], tail)
    np.testing.assert_array_equal(samples[:, unused:], -1 - 1j)


def test_carryover_without_a_stash_returns_the_timestamp_only():
    rb = receive_buffers(soapy_capture())
    samples = np.zeros((1, 8), dtype='complex64')
    assert rb.apply(samples) == (None, 0)
    rb.start_time_ns = 55
    assert rb.apply(samples) == (55, 0)


def test_carryover_without_a_timestamp_is_an_error():
    rb = receive_buffers(soapy_capture())
    rb.carryover_samples = np.ones((1, 4), dtype='complex64')
    rb.start_time_ns = None
    with pytest.raises(ValueError):
        rb.apply(np.zeros((1, 8), dtype='complex64'))


def test_clear_drops_the_carryover():
    capture = soapy_capture()
    rb = receive_buffers(capture)
    rb.stash_carryover(
        np.ones((1, 20), dtype='complex64'), 0, unused_sample_count=5, capture=capture
    )
    rb.clear()
    assert rb.carryover_samples is None and rb.start_time_ns is None


# %% _alloc_empty_iq

_TWO_PORT = preset_capture('sawtooth', **SCALE_ONLY)
_ONE_PORT = _TWO_PORT.replace(port=0)
_THREE_PORT = _TWO_PORT.replace(port=(0, 1, 2))
_LONG = _TWO_PORT.replace(duration=2e-3)
_ONE_PORT_LONG = _ONE_PORT.replace(duration=2e-3)


def _port_count(capture) -> int:
    return len(capture.port) if isinstance(capture.port, tuple) else 1


def _read_count(capture):
    return buffers.get_read_count(capture, SOURCE, include_holdoff=True)


@pytest.mark.parametrize(
    'capture',
    [_ONE_PORT.replace(port=1), _TWO_PORT, _THREE_PORT],
    ids=['one_port', 'two_ports', 'three_ports'],
)
def test_alloc_shape_is_ports_by_read_count_with_one_stream_buffer_per_port(capture):
    samples, streams = buffers._alloc_empty_iq(stub_controller(capture), capture)
    ports = _port_count(capture)
    assert samples.shape == (ports, _read_count(capture))
    assert samples.dtype == np.complex64
    assert len(streams) == ports

    for i, stream in enumerate(streams):
        stream[:] = i + 1
    assert samples[:, 0].tolist() == [i + 1 for i in range(ports)]
    assert (samples == samples[:, :1]).all()


def test_get_next_returns_int16_views_of_each_port_row():
    capture = _ONE_PORT.replace(port=1)
    source = source_spec(transport_dtype='int16')
    rb = buffers.ReceiveBuffers(stub_controller(capture, source))

    samples, (stream,) = rb.get_next(capture)

    count = buffers.get_read_count(capture, source, include_holdoff=True)
    assert samples.shape == (1, count)
    # an int16 (I, Q) pair is half the width of a complex64 slot
    assert stream.dtype == np.int16
    assert stream.shape == (4 * count,)
    assert np.shares_memory(stream, samples[0])


def test_alloc_without_holdoff_is_the_bare_read_count():
    """a segment that continues the stream reads no holdoff, so its buffer is the
    record plus overlaps. A padded prior serves that request without reallocation."""
    capture = _TWO_PORT
    source = source_spec(transient_holdoff_time=1e-3, trigger_strobe=0.5e-3)
    ctrl = stub_controller(capture, source)
    bare = buffers.get_read_count(capture, source, include_holdoff=False)
    padded = buffers.get_read_count(capture, source, include_holdoff=True)
    assert padded > bare

    samples, _ = buffers._alloc_empty_iq(ctrl, capture, include_holdoff=False)
    assert samples.shape == (2, bare)

    prior, _ = buffers._alloc_empty_iq(ctrl, capture, include_holdoff=True)
    assert prior.shape == (2, padded)
    reused, _ = buffers._alloc_empty_iq(ctrl, capture, prior, include_holdoff=False)
    assert reused is prior


def test_alloc_overlaps_extend_the_read_count():
    capture = _TWO_PORT
    samples, _ = buffers._alloc_empty_iq(
        stub_controller(capture), capture, overlaps=(100, 200)
    )
    assert samples.shape[1] == _read_count(capture) + 300


@pytest.mark.parametrize(
    'prior_capture, capture',
    [
        (_TWO_PORT, _LONG),
        (_TWO_PORT, _THREE_PORT),
        (_TWO_PORT, _ONE_PORT),
        (_TWO_PORT, _ONE_PORT_LONG),
    ],
    ids=[
        'too_few_samples',
        'too_few_ports',
        'too_many_ports',
        'fewer_ports_more_samples',
    ],
)
def test_alloc_does_not_reuse_a_prior_buffer_of_the_wrong_shape(prior_capture, capture):
    """a reused buffer is returned whole along the port axis. The buffer has exactly
    one row per port and at least the read count of columns."""
    prior = np.empty((2, _read_count(prior_capture)), dtype='complex64')
    ports = _port_count(capture)
    samples, streams = buffers._alloc_empty_iq(stub_controller(capture), capture, prior)
    assert samples.shape[0] == ports
    assert samples.shape[1] >= _read_count(capture)
    assert len(streams) == ports
    assert not np.shares_memory(samples, prior)


@pytest.mark.namespaces('cupy')
def test_alloc_for_cupy_is_pinned_host_memory(xp):
    source = SOURCE.replace(array_backend='cupy')
    capture = _TWO_PORT
    all_samples, _ = buffers._alloc_empty_iq(stub_controller(capture, source), capture)
    assert isinstance(all_samples, np.ndarray)
    assert isinstance(all_samples.base, xp.cuda.PinnedMemoryPointer)


# %% get_array_namespace


def test_get_array_namespace_cupy_unavailable_is_an_import_error(monkeypatch):
    monkeypatch.setattr(sw.arrays, 'cp', None)
    with pytest.raises(ImportError):
        buffers.get_array_namespace('cupy')


def test_get_array_namespace_rejects_other_backends():
    with pytest.raises(TypeError):
        buffers.get_array_namespace('dask')
