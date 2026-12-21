from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Callable, Generic, Literal, Optional, cast

import striqt.analysis as sa
import striqt.waveform as sw

from ..lib import util
from ..lib.typing import PC, PS, SA, SC, SP, SS
from . import paths, structs

if TYPE_CHECKING:
    from concurrent.futures import Future

    from ..lib.compute import corrections


@dataclasses.dataclass(frozen=True)
class Schema(Generic[SS, SP, SC, SA, PS, PC]):
    """the spec types of an action binding."""

    source: type[SS]
    """the `Source` subclass of the binding"""
    capture: type[SC]
    """the `SensorCapture` subclass of the binding"""
    peripherals: type[SP]
    """the `Peripherals` subclass of the binding"""

    init_like: Callable[PS, Any]
    """a callable with the keyword signature of `source`, read by the type checker
    alone"""
    arm_like: Callable[PC, Any]
    """a callable with the keyword signature of `capture`, read by the type checker
    alone"""

    action: Optional[type[structs.ActionSpec[SS, SP, SA]]] = None
    """the action spec type of the binding; None selects the `action_cls` of the
    `Implementation` passed to `bind_action`, or `Sweep` when that `Implementation` is a
    `BoundImplementation` or has `action_cls` set to `ActionSpec`"""
    analysis: type[SA] = dataclasses.field(
        default=cast('type[SA]', sa.specs.BuiltinAnalyses)
    )
    """the `AnalysisGroup` subclass of the ``analysis:`` block of a bound `Sweep` or
    `Cellular5GNRSweep`; a `Cellular5GNRAnalysis` subclass for a `Cellular5GNRSweep`"""
    sensor: type[structs.SensorInfo] = structs.SensorInfo
    """the `SensorInfo` subclass of the ``sensor:`` block of a bound `CapturePlan`"""

    def __post_init__(self):
        assert issubclass(self.source, structs.Source)
        assert issubclass(self.capture, structs.SensorCapture)
        assert issubclass(self.peripherals, structs.Peripherals)
        assert self.action is None or issubclass(self.action, structs.ActionSpec)
        assert issubclass(self.analysis, sa.specs.AnalysisGroup)
        assert issubclass(self.sensor, structs.SensorInfo)


@dataclasses.dataclass
class PendingExtraData:
    """a peripheral read of a capture that is still running when the acquisition is
    handed to analysis."""

    peripherals: Future[dict[str, Any]]
    """the running peripheral read of the capture, resolving to one dict"""
    override: dict[str, Any]
    """entries that replace the peripheral value of the same key"""


@dataclasses.dataclass
class AcquiredIQ(sa.AcquiredIQ):
    """an acquisition from a sensor source with the metadata and conditioning of the capture.

    `x` must not change after the first access of `preprocess`, except that the
    resampling stage replaces `x` with a `ConsumedBuffer` when `overwrite_x` is True.
    """

    info: structs.AcquisitionInfo
    extra_data: dict[str, Any]
    source_spec: structs.Source
    resampler: sw.ResamplerDesign
    radio: sa.specs.RadioContext
    """the radio context returned by `source_spec.radio_context` for `capture`"""
    format_path: paths.PathFormatter | None = None
    voltage_scale: sw.typing.Array | float = 1

    conjugate: tuple[bool, ...] | Literal[False] = False
    """one flag per port, True to conjugate the IQ of that port, or the scalar False
    for no conjugation"""
    signal_trigger: sa.Trigger | None = None
    """the trigger run for alignment, or None for no alignment"""
    overwrite_x: bool = False
    """True permits the resampling stage to consume `x`, leaving a `ConsumedBuffer` in
    `x` when the stage returns another array"""
    trigger_shifts: sw.typing.Array | None = None
    """one shift per port, in samples at `capture.sample_rate`, applied in place of
    running the trigger, or None to run the trigger"""
    pending_extra_data: PendingExtraData | None = None
    """the peripheral read still running for the capture, or None when `extra_data`
    is complete"""

    @util.cached_property
    def preprocess(self) -> corrections.Preprocessor:
        """return the `Preprocessor` that conditions `x` through the sensor signal path.

        One `Preprocessor` is created per instance. A `dataclasses.replace` copy
        starts with a `Preprocessor` of its own and every stage empty.
        """
        from ..lib.compute import corrections

        return corrections.Preprocessor(self)
