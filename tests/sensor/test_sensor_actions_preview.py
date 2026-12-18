"""test the sweep derived for a preview and the run of a preview over open resources"""

from __future__ import annotations

import threading

from sweep_strategies import SOURCE
from synthetic_sources import IQ_ONLY, preset_capture, preset_sweep, scale_only

import striqt.sensor as ss
from striqt.sensor.lib.actions import preview

# %% derive_preview_sweep


def test_preview_sweep_drops_on_a_full_queue_of_1_slot_and_writes_no_store():
    bursts = ss.specs.BurstOptions(buffers=10, on_gap='except', trigger_on='all')
    sweep = preset_sweep(
        'single_tone',
        (scale_only(burst=5),),
        source=SOURCE.replace(bursts=bursts),
        sink=ss.specs.ZarrSink(path='somewhere.zarr'),
        options=ss.specs.SweepOptions(reuse_iq=False, skip_warmup=False),
    )
    derived = preview.derive_preview_sweep(sweep)

    assert derived.source.bursts == bursts.replace(on_gap='skip', buffers=1)
    assert derived.source == sweep.source.replace(bursts=derived.source.bursts)
    assert derived.sink == sweep.sink.replace(path=None)
    assert derived.options == sweep.options.replace(skip_warmup=True)
    assert derived.captures == sweep.captures
    assert derived.analysis == sweep.analysis


# %% iterate_preview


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
