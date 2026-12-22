from __future__ import annotations as __

import time
from typing import TYPE_CHECKING, Any, ClassVar

from striqt.analysis.lib.util import np

from ... import specs
from .. import util
from ..typing import SC, SS, SourceBackend

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    import striqt.waveform as sw
    from striqt.waveform.lib.typing import DTypeLike

    from ..typing import Array


class ReceiveStreamError(IOError):
    pass


class AcquisitionOverrunError(RuntimeError):
    """the acquisition queue has no free slot for a burst segment from a source with
    a live stream under ``bursts.on_gap='except'``."""


def has_live_stream(source: SourceBackend[Any, Any]) -> bool:
    """return whether the samples read from `source` depend on the time of the read.

    Returns:
        the `live_stream` class attribute of the class of `source`; True for a
        class without the attribute
    """
    return getattr(type(source), 'live_stream', True)


def acquisition_info_cls(
    source_cls: type[SourceBackend[Any, Any]] | None,
) -> type[specs.AcquisitionInfo]:
    """return the `AcquisitionInfo` subclass produced by `source_cls`.

    Args:
        source_cls: a source backend class, or `None`

    Returns:
        the `acquisition_info_cls` class attribute of `source_cls`; `AcquisitionInfo`
        when `source_cls` is `None` or declares no such attribute
    """
    return getattr(source_cls, 'acquisition_info_cls', specs.AcquisitionInfo)


class NoSource(SourceBackend[specs.NoSource, specs.SensorCapture]):
    """fast paths to acquire empty buffers"""

    live_stream: ClassVar[bool] = False
    _samples_elapsed = 0
    post_acquire_hook: Callable[[specs.AcquiredIQ, Array], None] | None = None
    """the function called by `package_iq` with the acquisition and the acquired
    samples; None selects no call"""

    def __init__(self, spec: specs.NoSource):
        self.spec = spec

    @util.cached_property
    def about(self):
        return specs.structs.SourceInfo(num_rx_ports=self.spec.num_rx_ports)

    def close(self):
        pass

    def get_id(self) -> str:
        return 'null'

    def get_info(self):
        return specs.SourceInfo(num_rx_ports=self.spec.num_rx_ports)

    def reset_sample_counter(self, value=0):
        self._sync_time_source()
        self._samples_elapsed = value
        self._sample_start_index = value

    def _sync_time_source(self):
        self._sync_time_ns = time.time_ns()

    def setup(self, rx_ports: tuple[int, ...] | None = None):
        self.reset_sample_counter()

    def trigger(self, overlaps=(0, 0)):
        self._overlaps = overlaps

    def arm(self, capture):
        self._capture = capture
        self.reset_sample_counter()

    def read(
        self, buffers, offset, count, timeout_sec=None, *, on_overflow='except'
    ) -> tuple[int, int]:
        assert self._capture is not None

        fs = float(self.get_resampler(self._capture)['fs_sdr'])
        sample_period_ns = 1_000_000_000 / fs
        timestamp_ns = self._sync_time_ns + round(
            self._samples_elapsed * sample_period_ns
        )

        self._samples_elapsed += count

        return count, round(timestamp_ns)

    def get_resampler(self, capture: specs.SensorCapture) -> sw.ResamplerDesign:
        from ..compute import design_resampler

        mcr = self.spec.master_clock_rate
        return design_resampler(capture, mcr)

    def package_iq(
        self,
        iq: specs.AcquiredIQ,
        samples: Array,
        time_ns: int | None,
    ) -> specs.AcquiredIQ:
        """call `post_acquire_hook` with `iq` and `samples`, when the hook is not None.

        Returns:
            `iq`
        """
        if self.post_acquire_hook is not None:
            self.post_acquire_hook(iq, samples)
        return iq


class VirtualSource(SourceBackend[SS, SC]):
    """a source that reads samples from `get_waveform` on a synthetic time base.

    The time base is 0 at corrected sample 0 of the first armed capture. A re-arm
    continues the time base: the first sample read after `arm` is stamped at the end
    time of the samples read before the re-arm.
    """

    live_stream: ClassVar[bool] = False

    setup_spec: SS
    _samples_elapsed = 0
    _sync_time_ns = 0
    """the time (in ns) of corrected sample 0 of the armed capture"""
    _stream_end_ns = 0
    _origin_pending = False
    _overlaps: tuple[int, int] = (0, 0)
    _capture: SC

    def __init__(self, spec: SS):
        self.setup_spec = spec

    def reset_sample_counter(self, value: int = 0) -> None:
        """restart the sample counter at `value`.

        The next read is stamped at the end time of the samples read so far.
        """
        self._sync_time_source()
        self._samples_elapsed = value

    def get_waveform(
        self,
        count: int,
        start_index: int,
        *,
        port: int = 0,
        xp: ModuleType,
        dtype: DTypeLike = 'complex64',
    ) -> Array:
        """return `count` samples of `port` starting at source sample `start_index`.

        Index 0 is the first sample of the corrected capture, and negative indices
        are in the lead-overlap pre-roll. A source with no samples before index 0
        fills the pre-roll with zeros.

        Args:
            count: the number of samples, at the source sample rate
            start_index: the source-rate index of the first sample; negative in the
                pre-roll
            port: the port number of the armed capture
            xp: the array namespace of the result
            dtype: the dtype of the result

        Returns:
            a 1-D array of `count` samples in the `xp` namespace with dtype `dtype`

        Raises:
            NotImplementedError: in the base class
        """
        raise NotImplementedError

    def setup(self, rx_ports: tuple[int, ...] | None = None):
        self.reset_sample_counter()

    def arm(self, capture: SC) -> None:
        # the elapsed samples convert to time at the source rate of the capture that
        # produced the samples, so the reset precedes the change of `_capture`
        self.reset_sample_counter()
        self._capture = capture

    def trigger(self, overlaps=(0, 0)):
        self._overlaps = overlaps

    def read(
        self,
        buffers: list[Array],
        offset: int,
        count: int,
        timeout_sec: float | None = None,
        *,
        on_overflow: specs.types.OnOverflow = 'except',
    ) -> tuple[int, int]:
        assert self._capture is not None

        ports = specs.captures.ensure_tuple(self._capture.port)

        start_index = self._samples_elapsed - self._overlaps[0]

        if self._origin_pending:
            # the lead overlap of the re-armed capture arrives in `trigger`, after
            # `arm`, so the origin is placed here rather than at the reset
            self._sync_time_ns = self._stream_end_ns - self._sample_time_ns(
                -self._overlaps[0]
            )
            self._origin_pending = False

        for port, buf in zip(ports, buffers):
            values = self.get_waveform(
                count, start_index, port=port, xp=getattr(self, 'xp', np)
            )
            buf[offset : (offset + count)] = values

        timestamp_ns = self._sync_time_ns + self._sample_time_ns(start_index)

        self._samples_elapsed += count

        return count, timestamp_ns

    def _sample_time_ns(self, index: int) -> int:
        """return the time (in ns) of source sample `index` after the time origin.

        Index 0 is the first sample of the corrected waveform. The result is negative
        in the lead-overlap pre-roll and is rounded to 1 ns.
        """
        fs = float(self.get_resampler(self._capture)['fs_sdr'])
        return round(index * 1_000_000_000 / fs)

    def _sync_time_source(self) -> None:
        """record the end time (in ns) of the samples read since the last reset.

        The next `read` stamps its first sample at this end time. Nothing changes
        when no capture is armed or no samples were read since the last reset.
        """
        capture = getattr(self, '_capture', None)
        if capture is None or self._samples_elapsed == 0:
            return
        index = self._samples_elapsed - self._overlaps[0]
        self._stream_end_ns = self._sync_time_ns + self._sample_time_ns(index)
        self._origin_pending = True

    def get_resampler(self, capture) -> sw.ResamplerDesign:
        from ..compute import design_resampler

        return design_resampler(capture, self.setup_spec.master_clock_rate)
