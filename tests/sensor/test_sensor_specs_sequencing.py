"""striqt.sensor.specs.sequencing: sweep expansion and the capture descriptions derived
from it.
"""

from __future__ import annotations

import itertools
import math

import pytest
from conftest import SITE_CELLULAR_SSB_SPEC, error_locs
from hypothesis import given, settings, strategies as st
from site_strategies import (
    SurveySweepCls,
    make_site_sweep,
)
from sweep_strategies import (
    SPG,
    CaptureCls,
    frequency_bin_range_loop,
    make_capture,
    make_plan,
    make_sweep,
    range_loop,
    sweeps,
)

import striqt.analysis as sa
import striqt.sensor as ss
from striqt.analysis.specs.helpers import error_at, frozendict

S = ss.specs.sequencing

# %% describe_capture

DESCRIBED = make_capture(
    port=(0, 1), duration=2.5e-3, sample_rate=15.36e6, frequency_offset=-1e6, snr=12.0
)
DESCRIBED_TEXT = {
    'port': 'port: (0, 1)',
    'duration': 'duration: 2.5 ms',
    'sample_rate': 'sample_rate: 15.36 MS/s',
    'frequency_offset': 'frequency_offset: -1 MHz',
    'snr': 'snr: 12 dB',
    'lo_shift': "lo_shift: 'none'",
}


@pytest.mark.parametrize('field', list(DESCRIBED_TEXT), ids=list(DESCRIBED_TEXT))
def test_describe_capture_renders_the_value_in_the_units_of_the_field(field):
    text = S.describe_capture(DESCRIBED, (field,))
    assert text == DESCRIBED_TEXT[field]


def test_describe_capture_joins_the_fields_in_order():
    fields = ('sample_rate', 'duration')
    text = S.describe_capture(DESCRIBED, fields, join=' | ')
    assert text == 'sample_rate: 15.36 MS/s | duration: 2.5 ms'


# %% max_by_frequency


@pytest.mark.parametrize(
    'captures, loops, expected',
    [
        (
            (
                ss.specs.SoapyCapture(
                    port=(0, 1), center_frequency=1e9, gain=(0.0, 5.0)
                ),
                ss.specs.SoapyCapture(port=0, center_frequency=2e9, gain=3.0),
            ),
            (),
            {0: {1e9: 0.0, 2e9: 3.0}, 1: {1e9: 5.0}},
        ),
        (
            (ss.specs.SoapyCapture(port=0, center_frequency=1e9, gain=3.0),),
            (ss.specs.List(field='gain', values=(1.0, 9.0)),),
            {0: {1e9: 9.0}},
        ),
    ],
    ids=['tuple_port_split_per_port', 'loop_replaces_the_field'],
)
def test_max_by_frequency_is_keyed_per_port_and_frequency(captures, loops, expected):
    assert S.max_by_frequency('gain', captures, loops) == expected


@given(
    gains=st.lists(st.floats(min_value=0, max_value=60), min_size=1, max_size=8),
    data=st.data(),
)
def test_max_by_frequency_is_the_maximum(gains, data):
    frequencies = [data.draw(st.sampled_from((1e9, 2e9, 3e9))) for _ in gains]
    ports = [data.draw(st.integers(min_value=0, max_value=1)) for _ in gains]
    captures = tuple(
        ss.specs.SoapyCapture(port=p, center_frequency=f, gain=g)
        for p, f, g in zip(ports, frequencies, gains)
    )
    result = S.max_by_frequency('gain', captures)
    for p, f, g in zip(ports, frequencies, gains):
        peers = [
            gg for pp, ff, gg in zip(ports, frequencies, gains) if (pp, ff) == (p, f)
        ]
        assert result[p][f] == max(peers)


# %% loop_captures


@settings(max_examples=25)
@given(sweep=sweeps(), limit=st.none() | st.integers(min_value=0, max_value=12))
def test_limit_keeps_a_prefix_and_origins_follow_the_expansion(sweep, limit):
    full = S.loop_captures(sweep)
    assert isinstance(full, tuple)
    assert all(type(c) is CaptureCls for c in full)

    assert S.loop_captures(sweep, limit=limit) == full[:limit]

    origins = S.loop_capture_origins(sweep)
    assert isinstance(origins, frozendict)
    assert tuple(origins) == tuple(dict.fromkeys(full))


def test_repeat_is_not_expanded(synthetic_sweep):
    repeat, *others = synthetic_sweep.loops
    assert isinstance(repeat, ss.specs.Repeat) and repeat.count > 1
    without_repeat = synthetic_sweep.replace(loops=tuple(others))
    assert S.loop_captures(synthetic_sweep) == S.loop_captures(without_repeat)


def test_loop_order_is_declaration_order_with_captures_innermost():
    ports, offsets, snrs = (0, 1), (1e3, 2e3), (0.0, 5.0, 10.0)
    captures = tuple(make_capture(port=p) for p in ports)
    loops = (
        ss.specs.List(field='frequency_offset', values=offsets),
        ss.specs.Range(field='snr', start=0, stop=10, step=5),
    )
    result = S.loop_captures(make_sweep(captures=captures, loops=loops))
    expected = list(itertools.product(offsets, snrs, ports))
    assert [(c.frequency_offset, c.snr, c.port) for c in result] == expected


CAPTURELESS_LOOPS = (
    ss.specs.List(field='port', values=(0, 1)),
    ss.specs.List(field='sample_rate', values=(1e6,)),
    ss.specs.List(field='duration', values=(1e-3,)),
)
"""loops over every required capture field, for a sweep without a `captures:` entry"""


@pytest.mark.parametrize(
    'only_fields',
    [None, ('analysis_bandwidth',)],
    ids=['every_loop', 'one_loop_kept'],
)
def test_a_bad_loop_point_names_its_position_in_the_declared_loops(only_fields):
    """`only_fields` drops loops. The reported index counts the declared loops, not the
    loops that survive the filter."""
    loops = (
        ss.specs.List(field='snr', values=(1.0,)),
        ss.specs.List(field='frequency_offset', values=(1.0,)),
        ss.specs.List(field='analysis_bandwidth', values=('nope',)),
    )
    bad_index = len(loops) - 1

    # the expansion rather than a Sweep, which rejects a bad point at construction
    with pytest.raises(ss.specs.ValidationError) as info:
        S._expand_capture_loops_with_origins(
            (make_capture(),), loops, only_fields=only_fields
        )
    assert error_locs(info) == [('loops', bad_index)]


def test_loops_without_captures_build_new_instances():
    result = S.loop_captures(make_sweep(loops=CAPTURELESS_LOOPS))
    assert [c.port for c in result] == [0, 1]
    assert all((c.sample_rate, c.duration) == (1e6, 1e-3) for c in result)


@pytest.mark.parametrize(
    'loops', [(), (ss.specs.Repeat(count=2),)], ids=['no_loops', 'repeat_only']
)
def test_no_captures_and_no_capture_field_loops_expand_to_nothing(loops):
    """a repeat names no capture field and leaves nothing from which to build a
    capture, as an empty `loops:` does"""
    assert S.loop_captures(make_sweep(loops=loops)) == ()


def test_loops_that_leave_a_required_field_unset_are_rejected_at_loops():
    loops = (ss.specs.List(field='snr', values=(1.0, 2.0)),)

    with pytest.raises(ss.specs.ValidationError) as info:
        S.loop_captures(make_sweep(loops=loops))

    # an index into the captures expanded by `loop_captures` is not a place in the
    # sweep
    assert error_locs(info) == [('loops',)]


def test_unknown_loop_field_raises():
    loops = (ss.specs.List(field='nope', values=(1,)),)
    with pytest.raises(ss.specs.ValidationError) as info:
        make_sweep(captures=(make_capture(),), loops=loops)
    assert error_locs(info) == [('loops',)]


@pytest.mark.parametrize(
    'bandwidths, expected',
    [
        ((math.inf, 2e6, 0.5e6), [math.inf, 0.5e6]),
        ((2e6,), []),
    ],
    ids=['order_kept', 'all_above_nyquist'],
)
def test_loop_only_nyquist_keeps_bandwidths_within_the_sample_rate(
    bandwidths, expected
):
    captures = (make_capture(sample_rate=1e6, duration=1e-3),)
    loops = (ss.specs.List(field='analysis_bandwidth', values=bandwidths),)
    options = ss.specs.SweepOptions(loop_only_nyquist=True)
    filtered = S.loop_captures(
        make_sweep(captures=captures, loops=loops, options=options)
    )
    assert [c.analysis_bandwidth for c in filtered] == expected


@pytest.mark.parametrize(
    'loop_only_nyquist, expected',
    [(False, [0.5e6, 2e6, math.inf]), (True, [0.5e6, math.inf])],
    ids=['keep_all', 'drop_above_nyquist'],
)
def test_located_captures_filter_nyquist_only_for_a_plan_with_options(
    loop_only_nyquist, expected
):
    captures = (make_capture(sample_rate=1e6),)
    loops = (ss.specs.List(field='analysis_bandwidth', values=(0.5e6, 2e6, math.inf)),)
    if loop_only_nyquist:
        options = ss.specs.SweepOptions(loop_only_nyquist=True)
        plan = make_sweep(captures=captures, loops=loops, options=options)
    else:
        # a CapturePlan has no `options`
        plan = make_plan(captures=captures, loops=loops)
    located = list(S.located_captures(plan))
    assert [c.analysis_bandwidth for c, _ in located] == expected
    assert [where for _, where in located] == [
        S.CaptureLocation(0, {'analysis_bandwidth': bandwidth})
        for bandwidth in expected
    ]


def test_tuple_port_fields_survive_looping(subtests):
    capture = make_capture(port=(0, 1), external_lo_frequency=(1e9, 2e9))
    loops = (ss.specs.List(field='frequency_offset', values=(1.0, 2.0)),)
    for c in S.loop_captures(make_sweep(captures=(capture,), loops=loops)):
        with subtests.test(msg=f'frequency_offset {c.frequency_offset}'):
            assert c.port == (0, 1)
            assert c.external_lo_frequency == (1e9, 2e9)


@given(
    loop=st.one_of(
        range_loop('frequency_offset'), frequency_bin_range_loop('frequency_offset')
    )
)
def test_range_loops_step_from_start_to_stop(loop):
    result = S.loop_captures(make_sweep(captures=(make_capture(),), loops=(loop,)))
    count = round((loop.stop - loop.start) / loop.step) + 1
    expected = [loop.start + i * loop.step for i in range(count)]
    assert [c.frequency_offset for c in result] == pytest.approx(expected)


def test_survey_loops_expand(site_survey_sweep):
    loops = site_survey_sweep.loops
    assert [type(l).__name__ for l in loops] == [
        'Repeat',
        'Range',
        'Range',
        'List',
        'Range',
    ]
    assert [len(l.get_points()) for l in loops[1:]] == [9, 4, 2, 4]

    captures = S.loop_captures(site_survey_sweep)
    # the repeat loop is left to the sweep runner, so it does not multiply the count
    assert len(captures) == 9 * 4 * 2 * 4
    c = captures[0]
    assert (c.azimuth, c.elevation) == (-180.0, 0.0)
    assert type(c.azimuth_repeat) is int
    assert c.frequency_offset == pytest.approx(-3e6)


def test_ssb_frequency_offset_loop_expands():
    spec = ss.read_yaml_spec(SITE_CELLULAR_SSB_SPEC)
    (loop,) = spec.loops
    assert type(loop) is ss.specs.FrequencyBinRange

    captures = S.loop_captures(spec)
    offsets = [c.ssb_frequency_offset for c in captures]
    assert offsets == pytest.approx([-2.88e6, -1.44e6, 0.0, 1.44e6, 2.88e6])


@pytest.mark.parametrize(
    'loops',
    [
        (
            ss.specs.Range(field='azimuth', start=-45, stop=226, step=2.5),
            ss.specs.Range(field='elevation', start=0, stop=5, step=5),
        ),
        (ss.specs.Range(field='azimuth', start=-180, stop=180, step=90),),
    ],
    ids=['meta_bound', 'azimuth_without_elevation'],
)
def test_capture_checks_are_enforced_when_the_sweep_is_constructed(
    site_survey_sweep, loops
):
    with pytest.raises(ss.specs.ValidationError):
        site_survey_sweep.replace(loops=loops)


def test_range_loop_on_an_int_field_accepts_integral_floats():
    loops = (ss.specs.Range(field='azimuth_repeat', start=0, stop=3, step=1),)
    sweep = make_site_sweep(cls=SurveySweepCls, loops=loops)
    assert [c.azimuth_repeat for c in S.loop_captures(sweep)] == [0, 1, 2, 3]


def test_range_loop_on_an_int_field_rejects_fractions():
    loops = (ss.specs.Range(field='azimuth_repeat', start=0, stop=3, step=1.5),)
    with pytest.raises(ss.specs.ValidationError) as info:
        make_site_sweep(cls=SurveySweepCls, loops=loops)
    assert error_locs(info) == [('loops', 0)]


# %% field_values


@pytest.mark.parametrize(
    'captures, loops, expected',
    [
        (
            (
                make_capture(duration=0.2),
                make_capture(duration=0.1),
                make_capture(duration=0.2, port=1),
            ),
            (),
            (0.2, 0.1),
        ),
        (
            (make_capture(duration=0.2), make_capture(duration=0.2, port=1)),
            (ss.specs.List(field='duration', values=(0.05, 0.05, 0.3)),),
            (0.05, 0.05, 0.3),
        ),
        (
            (make_capture(duration=0.2),),
            (ss.specs.List(field='port', values=(1, 0)),),
            (0.2,),
        ),
        ((), (), ()),
    ],
    ids=['captures', 'loop over the field', 'loop over another field', 'empty'],
)
def test_field_values_are_the_loop_points_or_the_distinct_capture_values(
    captures, loops, expected
):
    plan = make_plan(captures=captures, loops=loops)
    assert S.field_values(plan, 'duration') == expected


# %% port_values, sweep_ports


def expanded_ports(sweep) -> tuple[int, ...]:
    ports = {
        port
        for capture in ss.specs.sequencing.loop_captures(sweep)
        for port in ss.specs.captures.ensure_tuple(capture.port)
    }
    return tuple(sorted(ports))


@pytest.mark.parametrize(
    'captures, loops, values, ports',
    [
        ((make_capture(port=2), make_capture(port=0)), (), (2, 0), (0, 2)),
        (
            (make_capture(port=1), make_capture(port=1, frequency_offset=1e6)),
            (),
            (1,),
            (1,),
        ),
        (
            (make_capture(port=3),),
            (ss.specs.List(field='port', values=(1, 0)),),
            (1, 0),
            (0, 1),
        ),
        (
            (make_capture(port=0),),
            (ss.specs.List(field='frequency_offset', values=(0.0, 1e6, 2e6)),),
            (0,),
            (0,),
        ),
        ((), (), (), ()),
    ],
    ids=['captures', 'repeated port', 'port loop', 'other loop', 'empty'],
)
def test_the_ports_of_a_sweep_are_read_without_expansion(
    captures, loops, values, ports
):
    sweep = make_sweep(captures=captures, loops=loops)

    assert ss.specs.sequencing.port_values(sweep) == values
    assert ss.specs.sequencing.sweep_ports(sweep) == ports
    assert ports == expanded_ports(sweep)


def test_sweep_ports_keeps_the_port_of_a_capture_removed_by_loop_only_nyquist():
    sweep = make_sweep(
        captures=(make_capture(port=0), make_capture(port=1, analysis_bandwidth=5e6)),
        options=ss.specs.SweepOptions(loop_only_nyquist=True),
    )

    assert expanded_ports(sweep) == (0,)
    assert ss.specs.sequencing.sweep_ports(sweep) == (0, 1)


# %% repeat_captures


def test_repeat_captures_without_a_repeat_is_loop_captures(synthetic_sweep):
    repeat, *others = synthetic_sweep.loops
    assert isinstance(repeat, ss.specs.Repeat)
    sweep = synthetic_sweep.replace(loops=tuple(others))
    assert S.repeat_captures(sweep) == S.loop_captures(sweep)


@pytest.mark.parametrize('count', [1, 3])
def test_repeat_captures_repeats_every_pass_in_order(synthetic_sweep, count):
    repeat, *others = synthetic_sweep.loops
    assert isinstance(repeat, ss.specs.Repeat)
    sweep = synthetic_sweep.replace(loops=(ss.specs.Repeat(count=count), *others))
    once = S.loop_captures(sweep)
    assert len(once) > 1

    repeated = S.repeat_captures(sweep)

    assert len(repeated) == count * len(once)
    for i in range(count):
        assert repeated[i * len(once) : (i + 1) * len(once)] == once


# %% count_acquisitions


def test_count_acquisitions_sums_the_bursts_of_every_repeated_pass():
    bursts = (1, 2, 3)
    captures = tuple(
        make_capture(burst=b, frequency_offset=1e3 * i) for i, b in enumerate(bursts)
    )
    loops = (ss.specs.Repeat(count=2), ss.specs.List(field='snr', values=(10.0, 20.0)))
    sweep = make_sweep(captures=captures, loops=loops)
    assert S.count_acquisitions(sweep) == 2 * 2 * sum(bursts)


def test_count_acquisitions_is_unbounded_when_looping(synthetic_sweep):
    assert S.count_acquisitions(synthetic_sweep, loop=True) == -1


# %% loop_capture_origins


def test_origin_spec_index_cycles_over_the_capture_entries():
    """captures are the innermost loop, and each loop point visits every entry"""
    captures = tuple(make_capture(port=p) for p in (0, 1))
    loops = (ss.specs.List(field='frequency_offset', values=(1e3, 2e3)),)
    origins = S.loop_capture_origins(make_sweep(captures=captures, loops=loops))
    assert [o.spec_index for o in origins.values()] == [0, 1, 0, 1]


def test_without_a_capture_list_there_is_no_entry_to_index():
    sweep = make_sweep(loops=CAPTURELESS_LOOPS)
    origins = S.loop_capture_origins(sweep)
    assert [o.spec_index for o in origins.values()] == [None, None]
    assert S.plan_choices(sweep).captures == ()


def test_origins_and_choices_follow_the_nyquist_filter():
    captures = (make_capture(sample_rate=1e6, duration=1e-3),)
    loops = (
        ss.specs.List(field='analysis_bandwidth', values=(0.5e6, 0.7e6, 2e6, math.inf)),
    )
    options = ss.specs.SweepOptions(loop_only_nyquist=True)
    sweep = make_sweep(captures=captures, loops=loops, options=options)

    origins = S.loop_capture_origins(sweep)
    assert tuple(origins) == S.loop_captures(sweep)
    (bandwidth,) = S.plan_choices(sweep).loops
    assert bandwidth.values == (0.5e6, 0.7e6, math.inf)


def test_a_repeated_loop_value_collapses_onto_the_first_origin():
    loops = (ss.specs.List(field='snr', values=(10.0, 10.0)),)
    sweep = make_sweep(captures=(make_capture(),), loops=loops)

    assert len(S.loop_captures(sweep)) == 2
    (origin,) = S.loop_capture_origins(sweep).values()
    assert origin.spec_index == 0


# %% locate_capture


@pytest.mark.parametrize(
    'captures, loops, only_fields, expected',
    [
        (
            (make_capture(),),
            (
                ss.specs.Repeat(count=3),
                ss.specs.List(field='frequency_offset', values=('1e5',)),
            ),
            None,
            # a Repeat is left to the sweep runner, so only its first pass is validated
            S.CaptureLocation(0, {'repeat': 0, 'frequency_offset': 1e5}),
        ),
        (
            (),
            CAPTURELESS_LOOPS,
            None,
            S.CaptureLocation(None, {'port': 0, 'sample_rate': 1e6, 'duration': 1e-3}),
        ),
        (
            (make_capture(frequency_offset=7.0),),
            (
                ss.specs.List(field='frequency_offset', values=(1.0,)),
                ss.specs.List(field='snr', values=(10.0,)),
            ),
            ('snr',),
            S.CaptureLocation(0, {'snr': 10.0}),
        ),
    ],
    ids=['entry_and_every_loop', 'without_a_capture_list', 'only_fields_filtered'],
)
def test_locate_capture_returns_the_entry_and_the_loop_point(
    captures, loops, only_fields, expected
):
    sweep = make_sweep(captures=captures, loops=loops)
    expanded, origins = S._expand_capture_loops_with_origins(
        sweep.captures, sweep.loops, cls=CaptureCls, only_fields=only_fields
    )
    capture, origin = expanded[0], origins[0]
    kept = tuple(
        loop
        for loop in sweep.loops
        if only_fields is None or loop.field is None or loop.field in only_fields
    )
    where = S.locate_capture(kept, capture, origin)
    assert where == expected
    assert list(where.loop_point) == list(expected.loop_point)


def test_locate_capture_reads_the_loop_point_of_the_second_entry():
    captures = (make_capture(), make_capture(frequency_offset=1.0))
    loops = (ss.specs.List(field='snr', values=(10.0, 20.0)),)
    sweep = make_sweep(captures=captures, loops=loops)
    expanded = S.loop_captures(sweep)
    origins = S.loop_capture_origins(sweep)
    located = [S.locate_capture(loops, c, origins[c]) for c in expanded]
    assert located == [
        S.CaptureLocation(index, {'snr': snr})
        for snr in (10.0, 20.0)
        for index in (0, 1)
    ]


# %% capture_error, capture_errors

AT_ENTRY = S.CaptureLocation(2, {'snr': 10.0})
FROM_LOOPS = S.CaptureLocation(None, {'port': 1})


@pytest.mark.parametrize(
    'where, parts, also, expected',
    [
        (AT_ENTRY, ('port',), (), [('captures', 2, 'port')]),
        (AT_ENTRY, (), (), [('captures', 2)]),
        (S.CaptureLocation(0, {}), ('gain', 1), (), [('captures', 0, 'gain', 1)]),
        (FROM_LOOPS, ('port',), (), [('loops',)]),
        (
            AT_ENTRY,
            ('burst',),
            (('options', 'reuse_iq'),),
            [('options', 'reuse_iq'), ('captures', 2, 'burst')],
        ),
        (
            FROM_LOOPS,
            ('port',),
            (('ports',), ('analysis', 'spectrogram')),
            [('ports',), ('analysis', 'spectrogram'), ('loops',)],
        ),
    ],
    ids=[
        'field_of_an_entry',
        'entry',
        'nested_parts',
        'sweep_without_entries',
        'also_before_the_entry',
        'also_before_loops',
    ],
)
def test_capture_error_is_located_at_the_entry_or_at_loops(
    where, parts, also, expected
):
    error = S.capture_error('rejected', where, *parts, also=also)
    assert isinstance(error, sa.specs.ValidationError)
    assert error_locs(error) == expected


CAPTURE_BLOCK_ERRORS = {
    'value_error': (ValueError('rejected'), []),
    'type_error': (TypeError('rejected'), []),
    'validation_error': (
        error_at('rejected', ('analysis', 'spectrogram'), ('ports',)),
        [('analysis', 'spectrogram'), ('ports',)],
    ),
}


@pytest.mark.parametrize(
    'raised', list(CAPTURE_BLOCK_ERRORS), ids=list(CAPTURE_BLOCK_ERRORS)
)
@pytest.mark.parametrize(
    'where, last',
    [(AT_ENTRY, ('captures', 2, 'duration')), (FROM_LOOPS, ('loops',))],
    ids=['entry', 'sweep_without_entries'],
)
def test_capture_errors_locates_an_error_raised_in_the_block(raised, where, last):
    error, also = CAPTURE_BLOCK_ERRORS[raised]
    with (
        pytest.raises(sa.specs.ValidationError) as info,
        S.capture_errors(where, 'duration'),
    ):
        raise error
    assert error_locs(info) == [*also, last]
    assert info.value.__cause__ is error


def test_capture_errors_passes_a_block_without_an_error_and_other_exceptions():
    with S.capture_errors(AT_ENTRY, 'duration'):
        pass
    with pytest.raises(KeyError), S.capture_errors(AT_ENTRY, 'duration'):
        raise KeyError('duration')


# %% plan_choices

CHOICE_OFFSETS = (1e5, 2.5e6)
CHOICE_LOOPS = (
    ss.specs.Repeat(count=2),
    ss.specs.List(field='snr', values=(10.0, 10.0, 20.0)),
    ss.specs.Range(field='duration', start=1e-3, stop=3e-3, step=1e-3),
    ss.specs.List(field='host_resample', values=(True, False)),
)


def choice_sweep(loops=CHOICE_LOOPS):
    """return a sweep with `loops` over 2 captures that differ in `frequency_offset`"""
    captures = tuple(make_capture(frequency_offset=f) for f in CHOICE_OFFSETS)
    return make_sweep(captures=captures, loops=loops, analysis=SPG)


def test_plan_choices_numbers_the_capture_entries():
    # `choice_sweep` has 2 capture entries, expanded by the loops to 36 captures
    assert S.plan_choices(choice_sweep()).captures == ('capture 0', 'capture 1')


def test_plan_choices_lists_each_loop_with_a_field_in_declaration_order(subtests):
    """the leading `Repeat` is skipped, and a `List` that repeats a value contributes
    the value once"""
    sweep = choice_sweep()
    choices = S.plan_choices(sweep)
    looped = [loop for loop in sweep.loops if loop.field is not None]

    assert [c.field for c in choices.loops] == [loop.field for loop in looped]
    for loop, choice in zip(looped, choices.loops):
        with subtests.test(msg=loop.field):
            assert choice.values == tuple(dict.fromkeys(loop.get_points()))
            assert len(choice.labels) == len(choice.values)


def test_plan_choices_labels_loop_values_in_the_units_of_the_field():
    choices = S.plan_choices(choice_sweep())
    snr = next(c for c in choices.loops if c.field == 'snr')
    assert snr.labels == ('10 dB', '20 dB')


def test_plan_choices_values_are_coerced_to_the_field_type():
    loops = (ss.specs.List(field='frequency_offset', values=('1e5',)),)
    sweep = make_sweep(captures=(make_capture(),), loops=loops)
    (offset,) = S.plan_choices(sweep).loops
    assert offset.values == (1e5,)
    assert type(offset.values[0]) is float


def test_plan_choices_lists_a_loop_without_points_with_empty_tuples():
    loops = (ss.specs.List(field='snr', values=()),)
    sweep = make_sweep(captures=(make_capture(),), loops=loops)
    assert S.loop_captures(sweep) == ()
    (snr,) = S.plan_choices(sweep).loops
    assert (snr.field, snr.values, snr.labels) == ('snr', (), ())


# %% select_plan

SELECT_LOOPS = tuple(
    loop.replace(values=tuple(dict.fromkeys(loop.values)))
    if isinstance(loop, ss.specs.List)
    else loop
    for loop in CHOICE_LOOPS
)
"""`CHOICE_LOOPS` with the repeated `List` value removed, so that every expanded
capture is distinct"""


def point_count(sweep) -> int:
    return math.prod(
        len(loop.get_points()) for loop in sweep.loops if loop.field is not None
    )


def test_select_plan_without_a_selection_returns_every_capture():
    sweep = choice_sweep(SELECT_LOOPS)
    selected = S.select_plan(sweep)
    assert len(selected) == point_count(sweep) * len(sweep.captures)
    assert selected == S.loop_captures(sweep)


@pytest.mark.parametrize('index', range(len(CHOICE_OFFSETS)), ids=lambda i: f'entry{i}')
def test_select_plan_by_capture_entry_keeps_every_loop_point_of_the_entry(index):
    sweep = choice_sweep(SELECT_LOOPS)
    origins = S.loop_capture_origins(sweep)

    selected = S.select_plan(sweep, capture=index)

    assert selected == tuple(c for c, o in origins.items() if o.spec_index == index)
    assert len(selected) == point_count(sweep)


def test_select_plan_by_loop_value_keeps_one_capture_per_entry_and_other_loops():
    sweep = choice_sweep(SELECT_LOOPS)
    (snr,) = [loop for loop in sweep.loops if loop.field == 'snr']
    value = snr.get_points()[-1]

    selected = S.select_plan(sweep, loops={'snr': value})

    per_entry = point_count(sweep) // len(snr.get_points())
    assert len(selected) == per_entry * len(sweep.captures)
    assert all(c.snr == value for c in selected)
    origins = S.loop_capture_origins(sweep)
    entries = list(range(len(sweep.captures))) * per_entry
    assert sorted(origins[c].spec_index for c in selected) == sorted(entries)


def test_select_plan_by_every_loop_and_the_entry_keeps_one_capture():
    sweep = choice_sweep(SELECT_LOOPS)
    origins = S.loop_capture_origins(sweep)
    target, origin = list(origins.items())[-1]

    point = {
        loop.field: getattr(target, loop.field)
        for loop in sweep.loops
        if loop.field is not None
    }

    selected = S.select_plan(sweep, capture=origin.spec_index, loops=point)

    assert selected == (target,)


def test_select_plan_with_a_value_outside_the_loop_is_empty():
    sweep = choice_sweep(SELECT_LOOPS)
    assert S.select_plan(sweep, loops={'snr': 30.0}) == ()


@pytest.mark.parametrize(
    'key',
    ['nope', 'frequency_offset'],
    ids=['unknown_field', 'capture_field_without_a_loop'],
)
def test_select_plan_rejects_a_key_that_names_no_loop(key):
    with pytest.raises(KeyError):
        S.select_plan(choice_sweep(SELECT_LOOPS), loops={key: 1.0})
