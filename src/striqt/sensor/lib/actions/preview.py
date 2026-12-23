"""the preview: a run over selected captures of an open sweep, for display."""

from __future__ import annotations as __

from collections.abc import Generator, Iterable
from typing import TYPE_CHECKING, Any

from ... import specs
from .. import sinks
from ..typing import PC, PS, SA, SC, SP, SS
from . import core

if TYPE_CHECKING:
    from ..resources import Resources, SweepCallbacks


def derive_preview_sweep(
    sweep: specs.Sweep[SS, SP, SC, SA],
) -> specs.Sweep[SS, SP, SC, SA]:
    """return `sweep` with the burst policy, the sink, and the options of a preview.

    4 fields differ from `sweep`:

    - ``source.bursts.on_gap``: ``'skip'``
    - ``source.bursts.buffers``: 1
    - ``sink.path``: None
    - ``options.skip_warmup``: True
    """
    # a preview displays the latest acquisition, so a segment acquired from a live
    # stream while each queue slot is full is dropped
    bursts = sweep.source.bursts.replace(on_gap='skip', buffers=1)
    return sweep.replace(
        source=sweep.source.replace(bursts=bursts),
        sink=sweep.sink.replace(path=None),
        options=sweep.options.replace(skip_warmup=True),
    )


def iterate_preview(
    resources: Resources[SS, SP, SC, SA, PS, PC],
    captures: Iterable[SC],
    *,
    callbacks: SweepCallbacks | None = None,
) -> Generator[None]:
    """acquire and analyze `captures` over `resources` for display.

    The run is `core.iterate_captures` over `resources`, with a `NoSink` and the
    sweep returned by `derive_preview_sweep` for ``resources['sweep_spec']``.

    Args:
        resources: the open resources of the sweep
        captures: the captures to acquire, finite or endless
        callbacks: the hooks of the run; None selects ``resources['callbacks']``

    Yields:
        None at every step; iteration ends 2 steps after `captures` ends, and never
        when `captures` is endless
    """
    sweep = derive_preview_sweep(resources['sweep_spec'])
    replace: dict[str, Any] = {} if callbacks is None else {'callbacks': callbacks}
    with sinks.NoSink(sweep) as sink:
        generator = core.iterate_captures(
            resources,
            captures=captures,
            yield_values=False,
            always_yield=True,
            sweep_spec=sweep,
            sink=sink,
            **replace,
        )
        try:
            for _ in generator:
                yield None
        finally:
            generator.close()
