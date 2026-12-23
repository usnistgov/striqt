"""waveform/lib/tuning.py: the cupy settings, the glibc heap settings, and the
selection of both by `tune_compute`.
"""

from __future__ import annotations

import pytest

from striqt.waveform.lib import tuning

# %% has_transparent_huge_pages


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('always [madvise] never\n', True),
        ('[always] madvise never\n', True),
        ('always madvise [never]\n', False),
    ],
    ids=['madvise', 'always', 'never'],
)
def test_has_transparent_huge_pages_follows_the_selected_mode(
    monkeypatch, tmp_path, text, expected
):
    path = tmp_path / 'enabled'
    path.write_text(text)
    monkeypatch.setattr(tuning, 'TRANSPARENT_HUGE_PAGES_PATH', path)

    assert tuning.has_transparent_huge_pages() is expected


def test_has_transparent_huge_pages_is_false_without_the_kernel_file(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(tuning, 'TRANSPARENT_HUGE_PAGES_PATH', tmp_path / 'missing')

    assert tuning.has_transparent_huge_pages() is False


# %% tune_compute


@pytest.fixture
def tuning_calls(monkeypatch):
    """replace `configure_cupy`, `has_transparent_huge_pages`, and `retain_freed_heap`
    in the tuning module with doubles.

    Returns:
        a dict with 3 keys: ``'calls'`` lists the names of the `configure_cupy` and
        `retain_freed_heap` calls in order, ``'huge_pages'`` is the return value of
        `has_transparent_huge_pages`, and ``'retained'`` is the return value of
        `retain_freed_heap`
    """
    state = {'calls': [], 'huge_pages': False, 'retained': True}

    def configure_cupy():
        state['calls'].append('configure_cupy')

    def has_transparent_huge_pages():
        return state['huge_pages']

    def retain_freed_heap():
        state['calls'].append('retain_freed_heap')
        return state['retained']

    monkeypatch.setattr(tuning, 'configure_cupy', configure_cupy)
    monkeypatch.setattr(
        tuning, 'has_transparent_huge_pages', has_transparent_huge_pages
    )
    monkeypatch.setattr(tuning, 'retain_freed_heap', retain_freed_heap)
    return state


@pytest.mark.parametrize(
    ('array_backend', 'huge_pages', 'retained', 'calls', 'expected'),
    [
        (
            'cupy',
            False,
            True,
            ['configure_cupy', 'retain_freed_heap'],
            tuning.ComputeTuning(cupy_configured=True, freed_heap_retained=True),
        ),
        (
            'numpy',
            False,
            True,
            ['retain_freed_heap'],
            tuning.ComputeTuning(cupy_configured=False, freed_heap_retained=True),
        ),
        (
            'numpy',
            True,
            True,
            [],
            tuning.ComputeTuning(cupy_configured=False, freed_heap_retained=False),
        ),
        (
            'numpy',
            False,
            False,
            ['retain_freed_heap'],
            tuning.ComputeTuning(cupy_configured=False, freed_heap_retained=False),
        ),
    ],
    ids=['cupy', 'numpy', 'huge_pages_available', 'heap_not_retained'],
)
def test_tune_compute_applies_and_reports_the_settings_of_the_host(
    tuning_calls, array_backend, huge_pages, retained, calls, expected
):
    tuning_calls['huge_pages'] = huge_pages
    tuning_calls['retained'] = retained

    result = tuning.tune_compute(array_backend)

    assert tuning_calls['calls'] == calls
    assert result == expected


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

    assert tuning.retain_freed_heap.__wrapped__() is True
    assert lib.mallopt.calls == MALLOPT_SETTINGS


@pytest.mark.parametrize('name', ALLOCATOR_VARIABLES)
def test_retain_freed_heap_leaves_an_allocator_set_by_the_environment(patch_libc, name):
    lib = patch_libc(env=(name,))

    assert tuning.retain_freed_heap.__wrapped__() is False
    assert lib.mallopt.calls == []


def test_retain_freed_heap_sets_nothing_off_linux(patch_libc):
    lib = patch_libc(platform='darwin')

    assert tuning.retain_freed_heap.__wrapped__() is False
    assert lib.mallopt.calls == []


def test_retain_freed_heap_sets_nothing_without_glibc(patch_libc):
    lib = patch_libc(FakeOtherLibc())

    assert tuning.retain_freed_heap.__wrapped__() is False
    assert lib.mallopt.calls == []


def test_retain_freed_heap_is_false_when_mallopt_rejects_a_parameter(patch_libc):
    lib = patch_libc(FakeGlibc(status=0))

    assert tuning.retain_freed_heap.__wrapped__() is False
    assert lib.mallopt.calls == MALLOPT_SETTINGS
