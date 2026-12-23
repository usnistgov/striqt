from __future__ import annotations as __

import dataclasses
import functools
import typing
from abc import abstractmethod
from collections.abc import Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Generic,
    Optional,
    Protocol,
    runtime_checkable,
)

from typing_extensions import ParamSpec, Self, TypeAlias, TypedDict, TypeVar, Unpack

import striqt.analysis as sa
import striqt.waveform as sw

if TYPE_CHECKING:
    from .. import specs
    from .actions.core import ActionRunner


P = ParamSpec('P')
PT = ParamSpec('PT')
PS = ParamSpec('PS')
PC = ParamSpec('PC')
R = TypeVar('R')

S = TypeVar('S', bound='specs.SpecBase')
SS = TypeVar('SS', bound='specs.Source')
SC = TypeVar('SC', bound='specs.SensorCapture')
SP = TypeVar('SP', bound='specs.Peripherals')
SA = TypeVar('SA', bound='sa.specs.AnalysisGroup')
SPC = TypeVar('SPC', bound='specs.Peripherals')
_SS = TypeVar('_SS', bound='specs.Source', covariant=True)
TA = TypeVar('TA', bound='specs.ActionSpec')
TR = TypeVar('TR', bound='ActionRunner[Any, Any, Any, Any, Any, Any, Any]')

# %% compute.py
from striqt.analysis.lib.typing import TAR

_SC = TypeVar('_SC', bound='specs.SensorCapture', contravariant=True)
_SP = TypeVar('_SP', bound='specs.Peripherals', covariant=True)


# %% peripherals.py
@runtime_checkable
class Peripherals(Protocol[_SP, _SC]):
    @abstractmethod
    def __init__(self, spec: specs.Sweep[Any, _SP, _SC, Any]): ...

    def open(self): ...

    def close(self): ...

    def setup(self, captures: Sequence[_SC], loops: Sequence[specs.LoopSpec]): ...

    def arm(self, capture: _SC): ...

    def acquire(self, capture: _SC) -> dict[str, typing.Any]: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, exc_type, exc_val, exc_tb): ...


# %% sources/base.py
@runtime_checkable
class SourceBackend(Protocol[_SS, SC]):
    """a backend that controls one source device and streams IQ into capture buffers.

    An implementation may declare the class attribute `acquisition_info_cls` as the
    `AcquisitionInfo` subclass that `package_iq` attaches to each acquisition. An
    implementation without the attribute attaches `AcquisitionInfo`.

    An implementation may declare the class attribute `post_acquire` as a function
    of ``(spec, iq, samples)`` that sets values on the acquisition `iq` from the
    source spec and the acquired samples, without the device. The implementation
    calls the function in `package_iq`.

    An implementation may declare the class attribute `live_stream` as False when
    the samples of a read do not depend on the time of the read, as for a generated
    waveform or a file. An implementation without the attribute has a live stream.
    """

    @abstractmethod
    def __init__(self, spec): ...

    @abstractmethod
    def get_info(self) -> specs.SourceInfo: ...

    @abstractmethod
    def get_id(self) -> str: ...

    def get_name(self) -> str | None:
        """return the hostname of the computer that hosts the source device.

        The return value is None for a source without a host computer of its own.
        The base implementation returns None.
        """
        return None

    @abstractmethod
    def get_resampler(self, capture: SC) -> ResamplerDesign: ...

    @abstractmethod
    def setup(self, *, rx_ports: tuple[int, ...] | None = None) -> None: ...

    @abstractmethod
    def arm(self, capture: SC) -> SC | None: ...

    @abstractmethod
    def trigger(self, overlaps: tuple[int, int] = (0, 0)) -> None: ...

    @abstractmethod
    def read(
        self,
        buffers: list[Array],
        offset: int,
        count: int,
        timeout_sec: float | None,
        *,
        on_overflow: specs.types.OnOverflow = 'except',
    ) -> tuple[int, int]:
        """fill `count` samples of the armed capture into each buffer from `offset`.

        The first read of a capture begins one lead overlap before the record.

        Args:
            buffers: one array per port of the armed capture, in capture port order
            offset: the index in each buffer of the first sample written
            count: the number of samples requested per port
            timeout_sec: the maximum wait (in s) for `count` samples, or None to
                wait indefinitely
            on_overflow: ``'except'`` to raise on a stream overflow, ``'ignore'`` to
                continue

        Returns:
            the number of samples written per port, and the time (in ns) of the
            sample at ``buffers[i][offset]``

        Raises:
            OverflowError: if the stream overflowed and `on_overflow` is ``'except'``
        """
        ...

    def prepare_retrigger(self):
        pass

    def disarm(self) -> None:
        """stop streaming until the next `trigger`.

        The tuning of `arm` is kept. The base implementation does nothing.
        """

    def power_units(self) -> sw.units.PowerUnits:
        """return the unit of the squared magnitude of the IQ after `voltage_scale`.

        The base implementation returns ``'a.u.'``.
        """
        return 'a.u.'

    def package_iq(
        self,
        iq: specs.AcquiredIQ,
        samples: Array,
        time_ns: int | None,
    ) -> specs.AcquiredIQ:
        return iq

    @abstractmethod
    def close(self):
        pass


if typing.TYPE_CHECKING:
    from striqt.analysis.lib.typing import Array, FileStream, ZarrStore
    from striqt.waveform.fourier import ResamplerDesign

    PassThroughWrapper: TypeAlias = typing.Callable[[Callable[P, R]], Callable[P, R]]

    # %% base.py

    class ResamplerKws(TypedDict, total=False, closed=True):
        bw_lo: float
        min_oversampling: float
        window: str
        min_fft_size: int

    # %% resources.py
    from striqt.analysis.lib.register import KwArgCache

    from .compute.datasets import DelayedDataset
    from .resources import Resources

    class SourceOpenCallback(Protocol):
        def __call__(self, sweep: specs.Sweep, source_id: str) -> None: ...

    AnalyzedCallback: TypeAlias = Callable[[DelayedDataset], None]

    PromptCallback: TypeAlias = Callable[[str], str]

    class SweepCallbacksKws(TypedDict, total=False, closed=True):
        """the hooks of `SweepCallbacks`, as the keywords of `ConnectionManager.set_callbacks`"""

        on_source_opened: Optional[SourceOpenCallback]
        on_analyzed: Optional[AnalyzedCallback]
        on_sink_cached: Optional[CachedCallback]
        select_analysis: Optional[AnalysisSelector]
        prompt: Optional[PromptCallback]

    AnalysisSelector: TypeAlias = Callable[
        [specs.SensorCapture, specs.AnalysisGroup], specs.AnalysisGroup
    ]

    class CachedCallback(Protocol):
        def __call__(
            self,
            resources: Resources,
            cache: KwArgCache,
            capture: specs.SensorCapture,
            result: Any,
            **kwargs: Any,
        ) -> None: ...


if TYPE_CHECKING:
    _TCls = TypeVar('_TCls')

    class ClassDecorator(Protocol):
        def __call__(self, cls: type[_TCls], /) -> type[_TCls]: ...


def hint_signature(
    func: Callable[PT, Any],
) -> Callable[[Callable[..., R]], Callable[PT, R]]:
    """give the decorated function the static parameter types of `func`.

    Args:
        func: a callable with the signature to expose, such as a spec type

    Returns:
        a decorator that returns the decorated function unchanged, with the static
        type of the parameters replaced
    """
    return lambda f: f
