"""test the sweep derived for a preview and the run of a preview over open resources"""

from __future__ import annotations

import threading

from sweep_strategies import SOURCE
from synthetic_sources import (
    IQ_ONLY,
    TONE_OFFSETS,
    backpressure_hook,
    blocked_hook,
    preset_capture,
    preset_sweep,
    scale_only,
    tone_captures,
)

import striqt.sensor as ss
from striqt.sensor.lib.actions import preview

# %% iterate_preview


def burst_preview(hook) -> None:
    """run a preview of one 4-segment burst with `hook` as the `on_analyzed` callback.

    The sweep has 3 queue slots and ``on_gap='except'``.
    """
    bursts = ss.specs.BurstOptions(buffers=3, on_gap='except')
    sweep = preset_sweep(
        'single_tone',
        tone_captures(TONE_OFFSETS[:1], burst=4),
        analysis=IQ_ONLY,
        source=SOURCE.replace(bursts=bursts),
    )
    callbacks = ss.lib.resources.SweepCallbacks(on_analyzed=hook)
    with ss.open_resources(sweep, None) as res:
        list(preview.iterate_preview(res, iter(sweep.captures), callbacks=callbacks))


def test_a_preview_of_a_live_stream_drops_the_segments_beyond_1_queue_slot(
    monkeypatch, isolated_lookup
):
    # the hook holds segment 0 of a 4-segment burst until the burst has ended
    hook = blocked_hook(monkeypatch, returns=1, live_stream=True)
    burst_preview(hook)

    # the 1 queue slot of a preview holds segment 1 while the hook holds segment 0,
    # so segments 2 and 3 are dropped
    assert hook.seen == [(0, 0), (0, 1)]


def test_a_preview_without_a_live_stream_delivers_every_segment(
    monkeypatch, isolated_lookup
):
    hook = backpressure_hook(monkeypatch)
    burst_preview(hook)

    assert hook.seen == [(0, k) for k in range(4)]


def test_preview_analyzes_each_given_capture_until_the_captures_end(isolated_lookup):
    captures = tuple(
        preset_capture(
            'single_tone', **{**scale_only().to_dict(), 'frequency_offset': f}
        )
        for f in (1e6, 2e6, 3e6)
    )
    sweep = preset_sweep('single_tone', captures[:1], analysis=IQ_ONLY)
    seen = []
    with ss.open_resources(sweep, None) as res:
        callbacks = ss.lib.resources.SweepCallbacks(
            on_analyzed=lambda dd: seen.append(dd.capture.frequency_offset)
        )
        steps = list(preview.iterate_preview(res, iter(captures), callbacks=callbacks))

    assert seen == [1e6, 2e6, 3e6]
    assert steps == [None] * len(steps)
    assert [t for t in threading.enumerate() if t.name == 'striqt-acquire'] == []
