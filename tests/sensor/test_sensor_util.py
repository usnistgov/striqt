"""striqt.sensor.lib.util: the pipeline offset iterator, thread interrupt sharing,
deferred exception handling, retry, and the logging helpers
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading

import exceptiongroup
import pytest
import yaml

import striqt.analysis as sa
from striqt.sensor.lib import util

ExceptionGroup = exceptiongroup.ExceptionGroup


@pytest.fixture(autouse=True)
def clear_thread_interrupts():
    util._cancel_threads.clear()
    yield
    util._cancel_threads.clear()


def raised(exc):
    """return `exc` with a traceback attached, as a caught exception has"""
    try:
        raise exc
    except BaseException as ex:
        return ex


def raise_inside(context, exc):
    with context:
        raise exc


def run_in_thread(func):
    """call `func` in a worker thread.

    Returns:
        ``('ok', result)`` or ``('raised', exception)``
    """
    outcome = []

    def target():
        try:
            outcome.append(('ok', func()))
        except BaseException as ex:
            outcome.append(('raised', ex))

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    return outcome[0]


# %% thread interrupts and the thread pool
class TestThreadInterrupts:
    def test_main_thread_never_raises(self):
        util.cancel_threads()
        assert util.propagate_thread_interrupts() is None

    def test_worker_thread_raises_when_cancelled(self):
        assert run_in_thread(util.propagate_thread_interrupts) == ('ok', None)
        util.cancel_threads()
        status, exc = run_in_thread(util.propagate_thread_interrupts)
        assert status == 'raised'
        assert isinstance(exc, util.ThreadInterruptRequest)

    def test_share_context_clears_on_exit(self):
        with util.share_thread_interrupts():
            util.cancel_threads()
            assert util._cancel_threads.is_set()
        assert not util._cancel_threads.is_set()

        def cancel_then_fail():
            with util.share_thread_interrupts():
                util.cancel_threads()
                raise RuntimeError

        with pytest.raises(RuntimeError):
            cancel_then_fail()
        assert not util._cancel_threads.is_set()


# %% ExceptionStack / await_and_ignore


class ResolvesWhenAwaited(concurrent.futures.Future):
    """a future that stays pending until `result` is first requested, and then
    resolves to ``'late'``"""

    def result(self, timeout=None):
        if not self.done():
            self.set_result('late')
        return super().result(timeout)


class TestExceptionStack:
    def test_single_exception_is_reraised_at_exit(self):
        stack = util.ExceptionStack()

        def defer_one_failure():
            with stack:
                with stack.defer():
                    raise ValueError('one')
                with stack.defer():
                    pass

        with pytest.raises(ValueError, match='one'):
            defer_one_failure()
        assert stack.exceptions == []

        with stack, stack.defer():
            pass

    def test_multiple_exceptions_form_a_group(self):
        stack = util.ExceptionStack('label')
        with stack.defer():
            raise ValueError('one')
        with stack.defer():
            raise TypeError('two')

        with pytest.raises(ExceptionGroup) as info:
            stack.handle()
        assert info.value.message == 'label'
        assert [type(e) for e in info.value.exceptions] == [ValueError, TypeError]

    @pytest.mark.parametrize(
        'raised, expected',
        [
            ((util.ThreadInterruptRequest, ValueError), ValueError),
            ((util.ThreadInterruptRequest, KeyboardInterrupt), KeyboardInterrupt),
            ((util.ThreadInterruptRequest,), util.ThreadInterruptRequest),
        ],
        ids=['error', 'keyboard_interrupt', 'alone'],
    )
    def test_interrupts_yield_to_other_exceptions(self, raised, expected):
        stack = util.ExceptionStack()
        for exc in raised:
            with stack.defer():
                raise exc
        with pytest.raises(expected):
            stack.handle()

    def test_cancel_on_except(self):
        # the deferred exceptions are cleared because ExceptionStack.__del__ calls
        # handle(), which would re-raise them when the stack is garbage collected
        stack = util.ExceptionStack(cancel_on_except=True)
        with stack.defer():
            raise ValueError
        assert util._cancel_threads.is_set()
        stack.exceptions.clear()

        stack = util.ExceptionStack()
        util._cancel_threads.clear()
        with stack.defer():
            raise ValueError
        assert not util._cancel_threads.is_set()
        stack.exceptions.clear()


class TestAwaitAndIgnore:
    @pytest.fixture
    def pool(self):
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            yield pool

    @staticmethod
    def fail(exc):
        raise exc

    def test_all_succeed(self, pool):
        futures = [pool.submit(lambda i=i: i) for i in range(3)]
        assert util.await_and_ignore(futures) is None

    def test_single_failure(self, pool):
        futures = [pool.submit(lambda: 1), pool.submit(self.fail, ValueError('x'))]
        with pytest.raises(ValueError, match='x'):
            util.await_and_ignore(futures)

    def test_awaits_every_future_and_groups_failures(self, pool):
        """a future after the first failure is still awaited, and the failures form
        one group"""
        first_failure = pool.submit(self.fail, ValueError('first'))
        late_success = ResolvesWhenAwaited()
        second_failure = pool.submit(self.fail, TypeError('second'))
        futures = [first_failure, late_success, second_failure]
        with pytest.raises(ExceptionGroup) as info:
            util.await_and_ignore(futures, 'arm sensor')

        assert info.value.message == 'arm sensor'
        assert {type(e) for e in info.value.exceptions} == {ValueError, TypeError}
        assert all(fut.done() for fut in futures)
        assert late_success.result() == 'late'


# %% DebugOnException
class TestDebugOnException:
    @pytest.mark.parametrize('verbose', [False, True], ids=['plain', 'verbose'])
    def test_prints_traceback_and_propagates(self, capsys, verbose):
        with pytest.raises(ValueError, match='boom'):
            raise_inside(util.DebugOnException(verbose=verbose), ValueError('boom'))
        out = capsys.readouterr().out
        assert 'ValueError' in out and 'boom' in out
        assert not util._handling_tracebacks

    def test_exception_group_lists_members(self, capsys):
        group = ExceptionGroup(
            'threads', [raised(ValueError('one')), raised(TypeError('two'))]
        )
        with pytest.raises(ExceptionGroup):
            raise_inside(util.DebugOnException(), group)
        out = capsys.readouterr().out
        assert 'one' in out and 'two' in out

    def test_silent_cases(self, capsys):
        handler = util.DebugOnException()
        handler.run(None, None, None)
        with pytest.raises(KeyboardInterrupt):
            raise_inside(handler, KeyboardInterrupt())
        assert capsys.readouterr().out == ''

    def test_repeated_triplet_printed_once(self, capsys):
        handler = util.DebugOnException()
        try:
            raise ValueError('once')
        except ValueError as ex:
            triplet = (type(ex), ex, ex.__traceback__)
        handler.run(*triplet)
        first = capsys.readouterr().out
        handler.run(*triplet)
        assert 'once' in first
        assert capsys.readouterr().out == ''


# %% retry
class Flaky:
    __name__ = 'flaky'

    def __init__(self, failures, exc=ConnectionError):
        self.failures = failures
        self.exc = exc
        self.calls = []

    def __call__(self, *args, **kws):
        self.calls.append((args, kws))
        if len(self.calls) <= self.failures:
            raise self.exc(f'failure {len(self.calls)}')
        return 'ok'


class TestRetry:
    def test_succeeds_after_failures(self):
        flaky = Flaky(2)
        wrapped = util.retry(ConnectionError, tries=3)(flaky)
        assert wrapped(1, k=2) == 'ok'
        assert flaky.calls == [((1,), {'k': 2})] * 3
        assert wrapped.__name__ == 'flaky'
        assert wrapped.__wrapped__ is flaky

    def test_raises_after_last_try(self):
        flaky = Flaky(5)
        wrapped = util.retry((ConnectionError, TimeoutError), tries=3)(flaky)
        with pytest.raises(ConnectionError, match='failure 3'):
            wrapped()
        assert len(flaky.calls) == 3

    def test_rejects_tries_below_one_at_decoration(self):
        with pytest.raises(ValueError, match='tries'):
            util.retry(ConnectionError, tries=0)

    def test_single_try_is_a_plain_call(self):
        original = ConnectionError('only failure')
        calls = []

        def fails(*args, **kws):
            calls.append((args, kws))
            raise original

        wrapped = util.retry(ConnectionError, tries=1)(fails)
        with pytest.raises(ConnectionError) as excinfo:
            wrapped(1, k=2)
        assert calls == [((1,), {'k': 2})]
        assert excinfo.value is original

    def test_other_exceptions_propagate_immediately(self):
        flaky = Flaky(5, exc=KeyError)
        wrapped = util.retry(ConnectionError, tries=3)(flaky)
        with pytest.raises(KeyError):
            wrapped()
        assert len(flaky.calls) == 1

    def test_exception_func_and_logger(self, caplog):
        flaky = Flaky(2)
        hook_calls = []
        records_at_hook = []
        logger = logging.getLogger('test-retry')

        def retry_records():
            return [r for r in caplog.records if r.name == 'test-retry']

        def hook(*a, **k):
            hook_calls.append((a, k))
            records_at_hook.append(len(retry_records()))

        wrapped = util.retry(
            ConnectionError, tries=4, exception_func=hook, logger=logger
        )(flaky)

        with caplog.at_level(logging.INFO, logger='test-retry'):
            assert wrapped('a', b=1) == 'ok'

        assert hook_calls == [(('a',), {'b': 1})] * 2
        assert [r.levelno for r in retry_records()] == [logging.INFO]
        assert records_at_hook == [1, 1]

    def test_delay_and_backoff(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr(util.time, 'sleep', sleeps.append)
        flaky = Flaky(3)
        util.retry(ConnectionError, tries=4, delay=0.1, backoff=2)(flaky)()
        assert sleeps == pytest.approx([0.1, 0.2, 0.4])

    def test_exhausted_tries_sleep_only_between_tries(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr(util.time, 'sleep', sleeps.append)
        tries = 4
        wrapped = util.retry(ConnectionError, tries=tries, delay=0.1)(Flaky(tries))
        with pytest.raises(ConnectionError):
            wrapped()
        assert len(sleeps) == tries - 1


# %% logging helpers
LOGGER_NAMES = ('sweep', 'source', 'analysis', 'sink', 'periph')


class TestLogVerbosity:
    @pytest.mark.parametrize(
        'verbose, level',
        [
            (-1, logging.WARNING),
            (0, logging.INFO),
            (1, sa.util.PERFORMANCE_INFO),
            (2, sa.util.PERFORMANCE_DETAIL),
            (3, logging.DEBUG),
        ],
    )
    def test_levels(self, verbose, level, subtests):
        util.log_verbosity(verbose)
        for name in LOGGER_NAMES:
            with subtests.test(msg=name):
                assert sa.util.get_logger(name).logger.level == level


class TestLogCaptureContext:
    def test_sets_progress_and_restores(self):
        logger = sa.util.get_logger('sink')
        before = logger.extra
        with util.log_capture_context('sink', capture_index=2, capture_count=5):
            assert logger.extra['capture_index'] == 2
            assert logger.extra['capture_count'] == 5
            assert logger.extra['capture_progress'] == '3/5'
        assert logger.extra is before

    def test_sets_and_restores_the_capture_index_var(self):
        assert sa.util.capture_index_var.get() is None
        with util.log_capture_context('sink', capture_index=2, capture_count=5):
            assert sa.util.capture_index_var.get() == 2
            with util.log_capture_context('sink', capture_index=3):
                assert sa.util.capture_index_var.get() == 3
            assert sa.util.capture_index_var.get() == 2
        assert sa.util.capture_index_var.get() is None

    def test_restores_after_exception(self):
        logger = sa.util.get_logger('sink')
        before = logger.extra
        context = util.log_capture_context('sink', capture_index=1, capture_count=2)
        with pytest.raises(RuntimeError):
            raise_inside(context, RuntimeError())
        assert logger.extra is before

    def test_count_defaults_to_the_current_extra(self):
        logger = sa.util.get_logger('sink')
        count = logger.extra['capture_count']
        with util.log_capture_context('sink', capture_index=0):
            assert logger.extra['capture_progress'] == f'1/{count}'

        fresh = sa.util.StriqtLogger('test-fresh-suffix')
        try:
            with util.log_capture_context('test-fresh-suffix', capture_index=0):
                assert fresh.extra['capture_progress'] == '1/unknown'
        finally:
            del sa.util._logger_adapters['test-fresh-suffix']

    def test_count_carries_from_outer_context(self):
        logger = sa.util.get_logger('sweep')
        with util.log_capture_context('sweep', capture_index=0, capture_count=9):
            with util.log_capture_context('sweep', capture_index=4):
                assert logger.extra['capture_progress'] == '5/9'
            assert logger.extra['capture_progress'] == '1/9'


class TestLogToFile:
    @pytest.fixture
    def striqt_logger(self):
        return logging.getLogger('striqt')

    def test_writes_yaml_records(self, tmp_path, striqt_logger):
        path = tmp_path / 'logs' / 'sweep.json'
        util.log_to_file(path, 'info')
        handler = striqt_logger._striqt_handler
        assert handler in striqt_logger.handlers
        assert handler.level == logging.INFO

        # records from the striqt.* adapters propagate up to the file handler. The
        # JSON formatter merges a dict argument into the record
        sink = sa.util.get_logger('sink')
        sink.info('started', {'radio': 'ab12'})
        sink.debug('filtered out')
        try:
            raise RuntimeError('acquisition failed')
        except RuntimeError:
            sink.error('stream error')
        striqt_logger.removeHandler(handler)
        handler.close()

        records = yaml.safe_load(path.read_text())
        assert [r['message'] for r in records] == ['started', 'stream error']
        assert records[0]['level'] == 'INFO'
        assert records[0]['radio'] == 'ab12'
        assert records[0]['source_file'].endswith('test_sensor_util.py')
        assert records[0]['elapsed_seconds'] >= 0
        assert 'RuntimeError: acquisition failed' == records[1]['exception']
        assert any('raise RuntimeError' in line for line in records[1]['traceback'])

    def test_repeat_call_replaces_the_handler(self, tmp_path, striqt_logger):
        util.log_to_file(tmp_path / 'a.json', 'debug')
        first = striqt_logger._striqt_handler
        util.log_to_file(tmp_path / 'b.json', 'warning')
        assert first not in striqt_logger.handlers
        assert striqt_logger._striqt_handler in striqt_logger.handlers
        assert striqt_logger._striqt_handler.level == logging.WARNING
        first.close()


# %% retain_freed_heap

# the (parameter, value) arguments for M_MMAP_MAX (-4), M_TRIM_THRESHOLD (-1), and
# M_TOP_PAD (-2), with the parameter constants of malloc/malloc.h in glibc
MALLOPT_SETTINGS = [(-4, 0), (-1, -1), (-2, 268435456)]
ALLOCATOR_VARIABLES = [
    'MALLOC_MMAP_MAX_',
    'MALLOC_TRIM_THRESHOLD_',
    'MALLOC_TOP_PAD_',
    'GLIBC_TUNABLES',
]


class FakeMallopt:
    """a `mallopt` that records its ``(param, value)`` calls and returns `status`."""

    def __init__(self, status: int) -> None:
        self.status = status
        self.calls: list[tuple[int, int]] = []

    def __call__(self, param: int, value: int) -> int:
        self.calls.append((param, value))
        return self.status


class FakeGlibc:
    def __init__(self, status: int = 1) -> None:
        self.mallopt = FakeMallopt(status)
        self.gnu_get_libc_version = lambda: b'2.27'


class FakeOtherLibc:
    def __init__(self) -> None:
        self.mallopt = FakeMallopt(1)


@pytest.fixture
def patch_libc(monkeypatch):
    """return a function that patches `ctypes.CDLL`, `sys.platform`, and the
    allocator variables of the environment for an uncached call of
    `retain_freed_heap`, and returns the fake C library."""
    import ctypes
    import sys

    def patch(lib=None, *, platform: str = 'linux', env: tuple[str, ...] = ()):
        lib = FakeGlibc() if lib is None else lib
        monkeypatch.setattr(sys, 'platform', platform)
        monkeypatch.setattr(ctypes, 'CDLL', lambda name: lib)
        for name in ALLOCATOR_VARIABLES:
            monkeypatch.delenv(name, raising=False)
        for name in env:
            monkeypatch.setenv(name, '1')
        return lib

    return patch


def test_retain_freed_heap_sets_the_3_mallopt_parameters_on_glibc(patch_libc):
    lib = patch_libc()

    assert util.retain_freed_heap.__wrapped__() is True
    assert lib.mallopt.calls == MALLOPT_SETTINGS


@pytest.mark.parametrize('name', ALLOCATOR_VARIABLES)
def test_retain_freed_heap_leaves_an_allocator_set_by_the_environment(patch_libc, name):
    lib = patch_libc(env=(name,))

    assert util.retain_freed_heap.__wrapped__() is False
    assert lib.mallopt.calls == []


def test_retain_freed_heap_sets_nothing_off_linux(patch_libc):
    lib = patch_libc(platform='darwin')

    assert util.retain_freed_heap.__wrapped__() is False
    assert lib.mallopt.calls == []


def test_retain_freed_heap_sets_nothing_without_glibc(patch_libc):
    lib = patch_libc(FakeOtherLibc())

    assert util.retain_freed_heap.__wrapped__() is False
    assert lib.mallopt.calls == []


def test_retain_freed_heap_is_false_when_mallopt_rejects_a_parameter(patch_libc):
    lib = patch_libc(FakeGlibc(status=0))

    assert util.retain_freed_heap.__wrapped__() is False
    assert lib.mallopt.calls == MALLOPT_SETTINGS
