from __future__ import annotations as __

import collections
import contextlib
import contextvars
import dataclasses
import functools
import io
import itertools
import logging
import math
import sys
import threading
import time
import types
from collections.abc import Callable, Generator, Iterable
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import striqt.waveform as sw
from striqt.waveform.lib.util import (
    array_api_compat as array_api_compat,
    lazy_import as lazy_import,
    lru_cache as lru_cache,
    np as np,
    pd as pd,
    qualified_name as qualified_name,
    xr as xr,
)

if TYPE_CHECKING:
    from typing import TypeVar

    from typing_extensions import Self

    from striqt.waveform.lib.typing import ArrayLike

    from .. import specs

    F = TypeVar('F', bound=Callable[..., Any])

    cached_property = property
else:
    from functools import cached_property as cached_property

_compute_lock = threading.RLock()
_logger_adapters = {}


# additional logging levels
from logging import INFO as INFO

PERFORMANCE_INFO = 15
PERFORMANCE_DETAIL = 12


class StriqtLogger(logging.LoggerAdapter):
    _screen_handler: logging.StreamHandler

    EXTRA_DEFAULTS: ClassVar[dict[str, Any]] = {
        'capture_index': 0,
        'capture_progress': 'control',
        'capture_count': 'unknown',
        'capture': None,
    }

    def __init__(self, name_suffix: str, extra: dict[str, Any] | None = None) -> None:
        _logger = logging.getLogger(f'striqt.{name_suffix}')
        super().__init__(_logger, self.EXTRA_DEFAULTS | (extra or {}))
        _logger_adapters[name_suffix] = self


def get_logger(name_suffix) -> StriqtLogger:
    return _logger_adapters[name_suffix]


def isroundmod(value: float, div, atol=1e-6) -> bool:
    ratio = value / div
    try:
        if not math.isfinite(ratio):
            return False
        return abs(math.remainder(ratio, 1)) <= atol
    except TypeError:
        import numpy as np

        return np.abs(np.rint(ratio) - ratio) <= atol


StriqtLogger('analysis')


def show_messages(
    level: int | None,
    colors: bool | None = None,
    logger_names: tuple[str, ...] | Literal['all'] = 'all',
):
    """set the level of each striqt logger and write its records to `sys.stderr`.

    Each call removes the stream handler that an earlier call attached to the logger.

    Args:
        level: the lowest `logging` level written to the stream; None selects a
            logger level of `logging.CRITICAL` without a stream handler
        colors: True selects ANSI color codes in the output; None selects color codes
            when `sys.stderr` is a terminal
        logger_names: the name of each logger after the ``striqt.`` prefix; ``'all'``
            selects every `StriqtLogger` instance
    """

    if logger_names == 'all':
        logger_names = tuple(_logger_adapters.keys())

    for name in logger_names:
        logger = _logger_adapters[name]

        # clear any stale handlers
        if hasattr(logger, '_screen_handler'):
            logger.logger.removeHandler(logger._screen_handler)

        if level is None:
            logger.setLevel(logging.CRITICAL)
            logger.logger.setLevel(logging.CRITICAL)
            continue

        logger.setLevel(level)
        logger.logger.setLevel(level)

        logger._screen_handler = logging.StreamHandler()
        logger._screen_handler.setLevel(level)

        if colors or (colors is None and sys.stderr.isatty()):
            log_fmt = '\x1b[32m{asctime}\x1b[0m \x1b[1;30m{name:>15s}\x1b[0m \x1b[34m{capture_progress} \x1b[0m {message}'
        else:
            log_fmt = '{levelname:^7s} {asctime} • {capture_progress}: {message}'
        formatter = logging.Formatter(log_fmt, style='{', datefmt='%X')
        # formatter.default_msec_format = '%s.%03d'

        logger._screen_handler.setFormatter(formatter)
        logger.logger.addHandler(logger._screen_handler)


# %% Stage timing
capture_index_var: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    'striqt_capture_index', default=None
)
"""the index of the capture under acquisition, analysis, or sinking in the current
thread or task, or None outside a sweep"""


@dataclasses.dataclass(frozen=True)
class StageRecord:
    """the timing of one pass through a `stage` block"""

    name: str
    """the label given to the `stage` block at construction"""
    start: float
    """the `time.perf_counter` reading (in s) at entry"""
    elapsed: float
    """the duration (in s) of the block"""
    capture_index: int | None
    """the value of `capture_index_var` at exit, or None outside a sweep"""
    thread: str
    """the name of the thread that ran the block"""


class StageCollector:
    """the process-wide store of the `StageRecord` entries that `stage` blocks
    append while `enabled`.

    Records accumulate in a bounded deque until a `drain` call. `append` and
    `drain` may be called from several threads at once.
    """

    MAXLEN = 100_000
    """the number of records kept; the oldest is dropped beyond this"""

    def __init__(self) -> None:
        self.enabled = False
        """False drops the record of every `stage` exit"""
        self._records: collections.deque[StageRecord] = collections.deque(
            maxlen=self.MAXLEN
        )
        self._lock = threading.Lock()

    def append(self, record: StageRecord) -> None:
        """store `record`."""
        with self._lock:
            self._records.append(record)

    def drain(self, capture_index: int | None = None, /) -> list[StageRecord]:
        """remove and return stored records in order of entry.

        Args:
            capture_index: None selects every record; an index selects the records
                with that `StageRecord.capture_index` and leaves the rest stored
        """
        with self._lock:
            if capture_index is None:
                records = list(self._records)
                self._records.clear()
                return records
            keep: list[StageRecord] = []
            out: list[StageRecord] = []
            for record in self._records:
                (out if record.capture_index == capture_index else keep).append(record)
            self._records.clear()
            self._records.extend(keep)
            return out

    @contextlib.contextmanager
    def collecting(self, enabled: bool = True) -> Generator[None, None, None]:
        """set `enabled` for the block and restore the prior value on exit.

        Yields:
            None, once, for the body of the ``with`` block
        """
        prior = self.enabled
        self.enabled = enabled
        try:
            yield
        finally:
            self.enabled = prior


collector = StageCollector()
"""the collector that every `stage` block appends to"""


def summarize(records: Iterable[StageRecord]) -> dict[str, float]:
    """return the total `elapsed` (in s) of `records` by `name`, in order of first
    appearance."""
    totals: dict[str, float] = {}
    for record in records:
        totals[record.name] = totals.get(record.name, 0.0) + record.elapsed
    return totals


_nvtx: Any = None
_tracer: Any = None


def enable_nvtx(enabled: bool = True) -> bool:
    """switch the NVTX range that each `stage` block pushes on entry and pops on exit.

    Returns:
        True when ranges are emitted; False when `enabled` is False or cupy is not
        importable
    """
    global _nvtx
    if not enabled:
        _nvtx = None
        return False
    try:
        import cupy.cuda.nvtx  # ty: ignore[import-not-found]
    except ImportError:
        _nvtx = None
        return False
    _nvtx = cupy.cuda.nvtx
    return True


def set_tracer(tracer: Any | None) -> None:
    """set the tracer with a ``log_event(name)`` context manager that each `stage`
    block enters, such as a ``viztracer.VizTracer``; None disables tracing."""
    global _tracer
    _tracer = tracer


def _rename_code(code: types.CodeType, name: str) -> types.CodeType:
    fields = {'co_name': name}
    if hasattr(code, 'co_qualname'):
        fields['co_qualname'] = name
    return cast(Any, code).replace(**fields)


class stage:
    """a timing marker for a block of code or a function.

    An instance is a context manager and a decorator. Each pass through the block
    appends one `StageRecord` to `collector` when `collector.enabled`, is an NVTX
    range when `enable_nvtx` is active, and is a tracer event when `set_tracer`
    holds a tracer. Exceptions propagate unchanged. The decorator form wraps each
    call in a fresh instance. The code name of the wrapper frame is `name`, the name
    that cProfile and sampling profilers list.
    """

    __slots__ = ('_event', '_t0', 'log_level', 'logger_suffix', 'name')

    def __init__(
        self,
        name: str,
        *,
        log_level: int | None = None,
        logger_suffix: str = 'analysis',
    ) -> None:
        """store the marker settings; nothing is timed until entry.

        Args:
            name: the `StageRecord.name`, the NVTX range name, and the tracer event
                name
            log_level: when set, one record at this level on the `logger_suffix`
                logger after each pass that ends without an exception, with the
                elapsed time (in s) in its ``stage_time`` field; None logs nothing
            logger_suffix: the `StriqtLogger` suffix that `log_level` records go to
        """
        self.name = name
        self.log_level = log_level
        self.logger_suffix = logger_suffix
        self._t0 = 0.0
        self._event: Any = None

    def __enter__(self) -> Self:
        if _nvtx is not None:
            _nvtx.RangePush(self.name)
        if _tracer is not None:
            self._event = _tracer.log_event(self.name)
            self._event.__enter__()
        self._t0 = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> None:
        elapsed = time.perf_counter() - self._t0
        if self._event is not None:
            self._event.__exit__(exc_type, exc, tb)
            self._event = None
        if _nvtx is not None:
            _nvtx.RangePop()
        if collector.enabled:
            collector.append(
                StageRecord(
                    self.name,
                    self._t0,
                    elapsed,
                    capture_index_var.get(),
                    threading.current_thread().name,
                )
            )
        if self.log_level is None or exc_type is not None:
            return
        logger = get_logger(self.logger_suffix)
        if logger.isEnabledFor(self.log_level):
            logger.log(
                self.log_level,
                f'{self.name} finished in {elapsed:.3f} s',
                {'stage_name': self.name, 'stage_time': elapsed},
            )

    def __call__(self, func: F) -> F:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with stage(
                self.name, log_level=self.log_level, logger_suffix=self.logger_suffix
            ):
                return func(*args, **kwargs)

        wrapper.__code__ = _rename_code(wrapper.__code__, self.name)
        functools.update_wrapper(wrapper, func)
        return cast(Any, wrapper)


@contextlib.contextmanager
def compute_lock(array=None):
    is_cupy = sw.is_cupy_array(array)
    get_lock = array is None or is_cupy
    if get_lock:
        _compute_lock.acquire()
    try:
        yield
    finally:
        if get_lock:
            _compute_lock.release()


@contextlib.contextmanager
def hold_logger_outputs():
    """point the screen handler of each logger at the current `sys.stderr` until exit.

    Yields:
        None, once, for the body of the ``with`` block
    """

    streams = {}

    for name, adapter in _logger_adapters.items():
        if not hasattr(adapter, '_screen_handler'):
            continue
        streams[name] = adapter._screen_handler.stream
        # `contextlib.redirect_stderr` does not update the stream reference of a
        # handler
        adapter._screen_handler.stream = sys.stderr

    try:
        yield
    finally:
        for name, stream in streams.items():
            _logger_adapters[name]._screen_handler.stream = stream


_input_lock = threading.RLock()


def blocking_input(prompt: str | None = None, /) -> str:
    """read one line from stdin under a lock, with other output deferred.

    Output written to `sys.stderr`, `sys.stdout`, and the screen log handlers while
    the read is in progress is buffered and written after the read completes. One
    thread reads at a time.

    Args:
        prompt: text written to the original stdout before the read, or None for
            no prompt

    Returns:
        the line read, without the trailing newline

    Raises:
        EOFError: when stdin is closed
    """

    stderr = io.StringIO()
    stdout = io.StringIO()

    try:
        with (
            _input_lock,
            contextlib.redirect_stderr(stderr),
            contextlib.redirect_stdout(stdout),
            hold_logger_outputs(),
        ):
            assert isinstance(sys.__stdout__, io.TextIOWrapper)
            if prompt is not None:
                sys.__stdout__.write(prompt)
                sys.__stdout__.flush()
            response = input()
    finally:
        output = stderr.getvalue()
        if output:
            sys.stderr.write(output)
            sys.stderr.flush()

        output = stdout.getvalue()
        if output:
            sys.stdout.write(output)
            sys.stdout.flush()

    return response


def ordered_set_union(*args: Iterable[Any]) -> list[Any]:
    """perform a set union on the supplied iterables.

    Maintains ordering in the same way as dict/OrderedDict.
    """
    return list(dict.fromkeys(itertools.chain.from_iterable(args)))


def elementwise_atol(tolerance: specs.Tolerance, expected_dB: ArrayLike) -> np.ndarray:
    """return the per-element absolute tolerance, in dB, on a dB-valued output.

    The tolerance of an element grows with the depth of the element below the peak
    of `expected_dB`. At the peak the tolerance is `tolerance.on_peak.peak`. Below
    the peak the tolerance follows
    `striqt.waveform.power_analysis.off_peak_dB_tolerance` and reaches +inf at a
    depth of `off_peak_dBc.peak`. Without `off_peak_dBc`, the tolerance is
    `on_peak.peak` at every element.

    Args:
        tolerance: the budget, of which `on_peak.peak` and `off_peak_dBc` are read
        expected_dB: the expected output values, in dB, with the nanmax as the peak

    Returns:
        a float64 numpy array of the shape of `expected_dB`, in dB: no element is
        below `tolerance.on_peak.peak`, elements at or beyond a depth of
        `off_peak_dBc.peak` are +inf, and elements are nan where `expected_dB` is
        nan
    """
    import numpy as np

    expected_dB = np.asarray(expected_dB, dtype='float64')
    if tolerance.off_peak_dBc is None:
        return np.full(expected_dB.shape, tolerance.on_peak.peak)
    # the amplitude error at the peak, as a fraction of the peak amplitude
    err = 10 ** (tolerance.off_peak_dBc.peak / 20)
    additive = tolerance.on_peak.peak - 20 * math.log10(1 + err)
    depth = np.nanmax(expected_dB) - expected_dB
    return np.asarray(additive + sw.power_analysis.off_peak_dB_tolerance(depth, err))
