from __future__ import annotations as __

import contextlib
import datetime
import functools
import logging
import os
import sys
import threading
import time
from collections.abc import Generator, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

import striqt.analysis as sa
from striqt.waveform.lib.util import lazy_import as lazy_import

if TYPE_CHECKING:
    import concurrent.futures
    from typing import Callable

    import exceptiongroup

    from .typing import P, PassThroughWrapper, R, TypeVar

    cached_property = property

    _T = TypeVar('_T')

else:
    from functools import cached_property as cached_property

    exceptiongroup = sa.util.lazy_import('exceptiongroup')


# %% Concurrency
threadpool: concurrent.futures.ThreadPoolExecutor
_cancel_threads = threading.Event()


class ThreadInterruptRequest(Exception):
    """Raised in a thread to indicate the owning thread requested termination"""


@contextlib.contextmanager
def share_thread_interrupts():
    try:
        yield
    finally:
        _cancel_threads.clear()


def cancel_threads() -> None:
    """request that each worker thread stop at its next interrupt check.

    `propagate_thread_interrupts` does not raise in the main thread, so the request
    does not end a sweep iterated in the main thread. The request is cleared on exit
    from the enclosing `share_thread_interrupts` context.
    """
    _cancel_threads.set()


def propagate_thread_interrupts() -> None:
    """raise `ThreadInterruptRequest` in a worker thread after `cancel_threads`.

    A call in the main thread returns without raising.

    Raises:
        ThreadInterruptRequest: in a worker thread, while a request from
            `cancel_threads` is set
    """
    if threading.current_thread() == threading.main_thread():
        return

    if _cancel_threads.is_set():
        raise ThreadInterruptRequest()


def __getattr__(name):
    if name == 'threadpool':
        import concurrent.futures

        thread_pool = globals()[name] = concurrent.futures.ThreadPoolExecutor()
        return thread_pool
    else:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


class ExceptionStack:
    """context manager that collects the exceptions raised in `defer` blocks.

    The collected exceptions are raised by `handle`, on exit from the context, and
    on garbage collection. With `cancel_on_except`, `cancel_threads` runs on each
    exception in a `defer` block.
    """

    def __init__(self, group_label: str | None = None, cancel_on_except: bool = False):
        if group_label is None:
            self.group_label = 'exceptions raised by multiple threads'
        else:
            self.group_label = group_label

        self.exceptions: list[BaseException] = []
        self.cancel = cancel_on_except

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.handle()

    def __del__(self):
        self.handle()

    @contextlib.contextmanager
    def defer(self):
        try:
            yield
        except BaseException as ex:
            if self.cancel:
                cancel_threads()
            self.exceptions.append(ex)

    def handle(self) -> None:
        """raise the deferred exceptions and clear the stack.

        No deferred exception: nothing is raised. One exception other than an
        interrupt: that exception is raised. Several: an `ExceptionGroup` of those
        exceptions is raised, labeled with `group_label`. `ThreadInterruptRequest`
        and `KeyboardInterrupt` are raised only when no other exception was deferred,
        and never inside an `ExceptionGroup`. A `KeyboardInterrupt` takes precedence
        over a `ThreadInterruptRequest`. The stack is empty after the call.
        """
        exc_list = self.exceptions
        if len(exc_list) == 0:
            return

        INT_TYPES = (ThreadInterruptRequest, KeyboardInterrupt)

        ints = [exc for exc in exc_list if isinstance(exc, INT_TYPES)]
        non_ints = [exc for exc in exc_list if not isinstance(exc, INT_TYPES)]

        self.exceptions = []

        if len(non_ints) == 1:
            raise non_ints[0]
        elif len(non_ints) > 1:
            raise exceptiongroup.ExceptionGroup(self.group_label, non_ints)  # ty: ignore[invalid-argument-type]
        else:
            for int in ints:
                # prefer keyboardinterrupts
                if isinstance(int, KeyboardInterrupt):
                    raise int
            raise ints[0]


def await_and_ignore(
    futures: Iterable[concurrent.futures.Future], except_msg: str | None = None
):
    exc = ExceptionStack(except_msg)
    try:
        for fut in futures:
            with exc.defer():
                fut.result()
    finally:
        exc.handle()


# %% traceback and exception handling
_handling_tracebacks = False


class DebugOnException:
    def __init__(self, enable: bool = False, verbose: bool = False):
        self.enable = enable
        self.verbose = verbose
        self.prev = None
        self.lock = threading.RLock()

    def __enter__(self):
        global _handling_tracebacks
        _handling_tracebacks = True
        return self

    def __exit__(self, *args):
        self.run(*args)
        global _handling_tracebacks
        _handling_tracebacks = False

    def run(self, etype, exc, tb):
        triplet = (etype, exc, tb)

        with self.lock:
            if (
                triplet == (None, None, None)
                or self.prev == triplet
                or isinstance(exc, KeyboardInterrupt)
            ):
                return

            if not hasattr(sys, 'last_value'):
                sys.last_value = exc
            if not hasattr(sys, 'last_traceback'):
                sys.last_traceback = tb

            from . import tracebacks

            if self.verbose:
                handler = tracebacks.VerboseTB(call_pdb=self.enable, include_vars=True)
            else:
                handler = tracebacks.FormattedTB(call_pdb=self.enable)

            if isinstance(exc, exceptiongroup.ExceptionGroup):
                print(
                    '▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀'
                )
                print('Exception in owning thread\n')
                handler(etype, exc, tb)
                for n, sub_exc in enumerate(exc.exceptions):
                    print(
                        '▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀'
                    )
                    print(
                        f'Exception {n + 1}/{len(exc.exceptions)} in spawned threads\n'
                    )
                    handler(type(sub_exc), sub_exc, sub_exc.__traceback__)
            else:
                handler(etype, exc, tb)

            self.prev = triplet


def retry(
    excs: type[BaseException] | Iterable[type[BaseException]],
    tries: int,
    *,
    delay: float = 0,
    backoff: float = 0,
    exception_func: Callable[..., None] = lambda *args, **kws: None,
    logger: logging.Logger | logging.LoggerAdapter | None = None,
) -> PassThroughWrapper[P, R]:
    """return a decorator that repeats a call on the exceptions `excs`.

    The decorated function is called up to `tries` times. The result of the first
    call that raises no exception in `excs` is returned. An exception in `excs` on
    the last call is raised. Before each repeated call, `exception_func` is called
    with the arguments of the call. The thread then sleeps for the current delay.

    Args:
        excs: the exception class, or classes, that trigger a repeat
        tries: the maximum number of calls, at least 1
        delay: the sleep (in s) before the second call
        backoff: the factor applied to the sleep after each repeat
        exception_func: called with the arguments of the call before each repeat
        logger: logs at INFO on the first repeat when given

    Raises:
        ValueError: if `tries` is less than 1

    Examples:
        Repeat a telnet connection up to 5 times on `ConnectionRefusedError`:

        >>> @retry(ConnectionRefusedError, tries=5)
        ... def open(host, port):
        ...     t = telnetlib.Telnet()
        ...     t.open(host, port, 5)
        ...     return t
    """

    if tries < 1:
        raise ValueError(f'tries must be at least 1, but got {tries!r}')

    if isinstance(excs, type) and issubclass(excs, BaseException):
        excs = (excs,)
    else:
        excs = tuple(cast('Iterable[type[BaseException]]', excs))

    def decorator(f: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(f)
        def do_retry(*args: P.args, **kwargs: P.kwargs) -> R:
            notified = False
            active_delay = delay
            remaining = tries
            while True:
                try:
                    return f(*args, **kwargs)
                except excs as e:
                    remaining -= 1
                    if remaining == 0:
                        raise
                    if not notified and logger is not None:
                        etype = type(e).__qualname__
                        msg = f"caught '{etype}' on first call to '{do_retry.__name__}' - repeating the call {tries - 1} more times or until no exception is raised"

                        logger.info(msg)

                        notified = True
                    exception_func(*args, **kwargs)
                    time.sleep(active_delay)
                    active_delay = active_delay * backoff

        return do_retry

    return decorator


# %% Logging
_LOG_LEVEL_NAMES = {
    'debug': logging.DEBUG,
    'info': logging.INFO,
    'warning': logging.WARNING,
    'error': logging.ERROR,
    'critical': logging.CRITICAL,
}


sa.util.StriqtLogger('sweep')
sa.util.StriqtLogger('source')
sa.util.StriqtLogger('sink')
sa.util.StriqtLogger('periph')
sa.util.show_messages(logging.INFO)


def log_verbosity(verbose: int = 0):
    names = ('sweep', 'source', 'analysis', 'sink', 'periph')
    if verbose == -1:
        sa.util.show_messages(logging.WARNING, logger_names=names)
    elif verbose == 0:
        sa.util.show_messages(logging.INFO, logger_names=names)
    elif verbose == 1:
        sa.util.show_messages(sa.util.PERFORMANCE_INFO, logger_names=names)
    elif verbose == 2:
        sa.util.show_messages(sa.util.PERFORMANCE_DETAIL, logger_names=names)
    else:
        sa.util.show_messages(logging.DEBUG, logger_names=names)


def log_record(name_suffix: str, level: int, msg: str, **fields: Any) -> None:
    """log `msg` at `level` on the ``striqt.<name_suffix>`` logger with `fields` as
    attributes of the record.

    The capture fields of the logger adapter (`capture_index`, `capture_progress`)
    stay on the record. Nothing is logged when `level` is disabled.
    """
    logger = sa.util.get_logger(name_suffix)
    if not logger.isEnabledFor(level):
        return
    extra = dict(logger.extra) if isinstance(logger.extra, dict) else {}
    extra.update(fields)
    logger.logger.log(level, msg, extra=extra)


_MALLOC_ENVIRONMENT = (
    'MALLOC_MMAP_MAX_',
    'MALLOC_TRIM_THRESHOLD_',
    'MALLOC_TOP_PAD_',
    'GLIBC_TUNABLES',
)

# the (parameter, value) arguments for 3 `mallopt` calls. glibc defines the parameter
# constants in malloc/malloc.h:
# - M_MMAP_MAX (-4) set to 0: allocation with mmap is disabled
# - M_TRIM_THRESHOLD (-1) set to -1: the heap is not trimmed
# - M_TOP_PAD (-2) set to 1 << 28: each growth of the heap requests 256 MiB of extra
#   memory
_MALLOPT_SETTINGS = ((-4, 0), (-1, -1), (-2, 1 << 28))


@functools.cache
def retain_freed_heap() -> bool:
    """set the glibc allocator of the process to keep freed memory in the heap.

    The call sets 3 `mallopt` parameters: allocation with `mmap` is disabled, the heap
    is not trimmed, and each growth of the heap requests 256 MiB of extra memory. An
    allocation after the call reuses the pages of freed memory, so the resident set
    of the process does not shrink. The parameters are global to the process and are
    not restored. The parameters are set at the first call in a process. A later call
    returns the value of the first call without a call to `mallopt`.

    `mallopt` is not called when the platform is not Linux, when the C library is not
    glibc, or when the environment has one of the variables ``MALLOC_MMAP_MAX_``,
    ``MALLOC_TRIM_THRESHOLD_``, ``MALLOC_TOP_PAD_``, and ``GLIBC_TUNABLES``.

    Logs on ``striqt.source`` at DEBUG when the parameters are set.

    Returns:
        True when `mallopt` accepted the 3 parameters, and False otherwise
    """
    if not sys.platform.startswith('linux'):
        return False
    if any(name in os.environ for name in _MALLOC_ENVIRONMENT):
        return False

    import ctypes

    libc = ctypes.CDLL(None)
    if not hasattr(libc, 'gnu_get_libc_version') or not hasattr(libc, 'mallopt'):
        return False

    libc.mallopt.argtypes = (ctypes.c_int, ctypes.c_int)
    libc.mallopt.restype = ctypes.c_int
    accepted = [libc.mallopt(param, value) == 1 for param, value in _MALLOPT_SETTINGS]
    if all(accepted):
        log_record(
            'source',
            logging.DEBUG,
            'glibc allocator set to keep freed memory in the heap',
        )
    return all(accepted)


@contextlib.contextmanager
def log_capture_context(
    name_suffix: str, /, capture_index: int = 0, capture_count: float | None = None
) -> Generator[None, None, None]:
    """tag the log records and `sa.util.stage` records of the block with a capture.

    The `extra` dict of the `name_suffix` logger carries `capture_index`,
    `capture_count`, and the progress text for the block, and
    `sa.util.capture_index_var` holds `capture_index` in the calling thread or task.
    Both are restored on exit.

    Yields:
        None, once, for the body of the ``with`` block
    """
    logger = sa.util.get_logger(name_suffix)

    if isinstance(logger.extra, dict):
        extra: dict[str, object] = dict(logger.extra)
    else:
        extra = {}

    extra['capture_index'] = capture_index

    if capture_count is not None:
        extra['capture_count'] = capture_count

    count_text = extra.get('capture_count', 'unknown')
    extra['capture_count'] = count_text
    extra['capture_progress'] = f'{capture_index + 1}/{count_text}'

    unchanged = logger.extra
    logger.extra = extra
    token = sa.util.capture_index_var.set(capture_index)
    try:
        yield
    finally:
        sa.util.capture_index_var.reset(token)
        logger.extra = unchanged


class _JSONFormatter(logging.Formatter):
    _last: ClassVar[list] = []

    def __init__(self):
        super().__init__(style='{')
        self.t0 = time.time()

    @staticmethod
    def json_serialize_dates(obj):
        """JSON serializer for objects not serializable by default json code"""

        if isinstance(obj, (datetime.datetime, datetime.date)):
            return obj.isoformat()
        raise TypeError(f'Type {type(obj).__qualname__} not serializable')

    def format(self, record: logging.LogRecord):
        """Return a YAML string for each logger record"""
        import json

        if isinstance(record.args, dict):
            kwargs = record.args
        else:
            kwargs = {}

        msg = dict(
            message=record.msg,
            time=datetime.datetime.fromtimestamp(record.created),
            elapsed_seconds=record.created - self.t0,
            level=record.levelname,
            object=getattr(record, 'object', None),
            object_log_name=getattr(record, 'owned_name', None),
            source_file=record.pathname,
            source_line=record.lineno,
            process=record.process,
            thread=record.threadName,
            **kwargs,
        )

        if record.threadName != 'MainThread':
            msg['thread'] = record.threadName

        etype, einst, exc_tb = sys.exc_info()
        if etype is not None:
            import traceback

            msg['exception'] = traceback.format_exception_only(etype, einst)[0].rstrip()
            msg['traceback'] = ''.join(traceback.format_tb(exc_tb)).splitlines()

        self._last.append((record, msg))

        return json.dumps(msg, indent=True, default=self.json_serialize_dates)


def log_to_file(log_path: str | Path, level_name: str):
    import logging.handlers

    class _RotatingJSONFileHandler(logging.handlers.RotatingFileHandler):
        def __init__(self, path, *args, **kws):
            path = Path(path)
            if path.exists() and path.stat().st_size > 2:
                self.empty = False
            else:
                self.empty = True

            super().__init__(path, *args, **kws)

            if self.stream:
                self.stream.write('[\n')

        def emit(self, record: logging.LogRecord):
            if self.stream and not self.empty:
                self.stream.write(',\n')
            self.empty = False
            super().emit(record)

        def close(self):
            if self.stream:
                self.stream.write('\n]')
            super().close()

    Path(log_path).parent.mkdir(exist_ok=True, parents=True)

    logger = logging.getLogger('striqt')
    formatter = _JSONFormatter()
    handler = _RotatingJSONFileHandler(
        log_path, maxBytes=50_000_000, backupCount=5, encoding='utf8'
    )

    handler.setFormatter(formatter)
    # show_messages sets a level on each striqt.* child logger, so a level on this
    # parent logger would not gate the records. The handler level does
    handler.setLevel(_LOG_LEVEL_NAMES[level_name])

    striqt_logger = cast(Any, logger)
    if hasattr(logger, '_striqt_handler'):
        logger.removeHandler(striqt_logger._striqt_handler)

    logger.addHandler(handler)
    striqt_logger._striqt_handler = handler
