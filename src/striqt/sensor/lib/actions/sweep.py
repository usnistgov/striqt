"""the action that runs a plain `Sweep` as written"""

from __future__ import annotations as __

from collections.abc import Generator, Iterable
from typing import Generic

from striqt.analysis.lib.util import xr

from ... import specs
from .. import compute
from ..resources import Resources
from ..sinks import SinkBase
from ..typing import PC, PS, SA, SC, SP, SS
from . import core
from .registry import registry


@registry.runner(spec_type=specs.Sweep)
class SweepRunner(Generic[SS, SP, SC, SA, PS, PC]):
    """the runner of a `Sweep`."""

    spec: specs.Sweep[SS, SP, SC, SA]

    def __init__(self, spec: specs.Sweep[SS, SP, SC, SA]) -> None:
        self.spec = spec

    @property
    def sweep(self) -> specs.Sweep[SS, SP, SC, SA]:
        """`spec` itself."""
        return self.spec

    def open_sink(
        self, format_path: specs.paths.PathFormatter | None, *, force: bool = False
    ) -> SinkBase[SC]:
        """return the `open_capture_sink` of `sweep` and `spec`."""
        return core.open_capture_sink(self.sweep, self.spec, format_path, force=force)

    def acquisition_count(self) -> int:
        """return the number of acquisitions in one run of `sweep`."""
        return specs.sequencing.count_acquisitions(self.sweep)

    def capture_index_period(self) -> int:
        """return the number of captures in one pass of the loops of `sweep`."""
        return len(specs.sequencing.loop_captures(self.sweep))

    def iterate(
        self,
        resources: Resources[SS, SP, SC, SA, PS, PC],
        *,
        always_yield: bool = False,
        yield_values: bool = True,
        loop: bool = False,
        captures: Iterable[SC] | None = None,
    ) -> Generator[xr.Dataset | compute.DelayedDataset | None]:
        return core.iterate_captures(
            resources,
            always_yield=always_yield,
            yield_values=yield_values,
            loop=loop,
            captures=captures,
        )
