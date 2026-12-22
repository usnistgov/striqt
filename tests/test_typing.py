"""the signatures that ty infers at the keyword-unpacking sites of striqt.

ty must report no diagnostic for a probe under `tests/ty_probes/`. A probe asserts
the type of an accepted call with `assert_type` and marks a rejected call with
``# ty: ignore[<rule>]``, which ty reports as unused when ty accepts the call. The
probe over the registered measurements is generated from `register.registry`.
"""

from __future__ import annotations

import fractions
import pathlib
import re
import subprocess
import sys

import pytest

import striqt.analysis as sa
from striqt.analysis.lib.register import registry as analysis_registry

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PROBE_DIR = pathlib.Path(__file__).with_name('ty_probes')


def ty_check(target: pathlib.Path | str) -> subprocess.CompletedProcess[str]:
    # --project is required. Without it ty takes the target's directory as the
    # project, so [tool.ty] in pyproject.toml does not apply
    command = [
        sys.executable,
        '-m',
        'ty',
        'check',
        str(target),
        '--output-format',
        'concise',
        '--project',
        str(REPO_ROOT),
        '--python',
        sys.prefix,
    ]
    return subprocess.run(
        command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120, check=False
    )


def assert_checks_clean(target: pathlib.Path | str) -> None:
    proc = ty_check(target)
    assert proc.returncode == 0, proc.stdout + proc.stderr


# %% probes under tests/ty_probes
PROBES = sorted(PROBE_DIR.glob('probe_*.py'))
DIAGNOSTIC = re.compile(r'^(?P<path>.+?):\d+:\d+: ')


@pytest.fixture(scope='session')
def probe_diagnostics() -> dict[str, list[str]]:
    """return the diagnostics that ty reports in each probe file under `PROBE_DIR`,
    keyed by file name."""
    proc = ty_check(PROBE_DIR)
    found: dict[str, list[str]] = {probe.name: [] for probe in PROBES}
    for line in proc.stdout.splitlines():
        match = DIAGNOSTIC.match(line)
        if match and pathlib.Path(match['path']).name in found:
            found[pathlib.Path(match['path']).name].append(line)
    assert proc.returncode == 0 or any(found.values()), proc.stdout + proc.stderr
    return found


@pytest.mark.parametrize('probe', PROBES, ids=lambda p: p.stem[len('probe_') :])
def test_probe_checks_clean(
    probe: pathlib.Path, probe_diagnostics: dict[str, list[str]]
) -> None:
    assert probe_diagnostics[probe.name] == []


# %% hint_keywords
def measurement_call(
    func: str, required: list[str], *extra: str, iq: str = 'iq'
) -> str:
    """return the source of a call of `func` on `iq` with every `required` field set
    to ``anything()`` unless `extra` names the field."""
    kws = [f'{name}=anything()' for name in required if not _named(name, extra)]
    return f'{func}({iq}, cap, {", ".join([*kws, *extra])})'


def _named(name: str, extra: tuple[str, ...]) -> bool:
    return any(e.startswith(f'{name}=') for e in extra)


def _accepts_any(hint: object) -> bool:
    """return True for a field that ty types as `Any` in the constructor of a spec.

    ty types each constructor parameter of a pydantic model with the lax input type
    of the field, but has no lax input type for `fractions.Fraction`.
    """
    return fractions.Fraction in sa.specs.helpers.resolve_hint(hint).members


def registry_probe() -> str:
    """return the source of a probe calling every registered measurement.

    The probe asserts the `as_xarray` return types of valid calls on an array and on
    an `AcquiredIQ`, and marks as rejected an unknown keyword and an ``object()`` for
    each spec field.
    """
    modules = sorted({
        info.func.__module__ for info in analysis_registry.measurements.values()
    })
    lines = [
        'from typing import Any',
        'from typing_extensions import assert_type',
        'import numpy as np',
        'import xarray as xr',
        'import striqt.analysis as sa',
        'from striqt.analysis.lib.dataarrays import DelayedDataArray',
        *[f'import {module}' for module in modules],
        '',
        '',
        'def anything() -> Any: ...',
        '',
        '',
        'def probe(iq: np.ndarray, cap: sa.specs.Capture) -> None:',
    ]
    for spec_type, info in analysis_registry.measurements.items():
        if info.base is not None:
            # a spec type registered with `remap` has no function of its own
            continue
        func = f'{info.func.__module__}.{info.name}'
        fields = sa.specs.helpers.spec_fields(spec_type)
        required = [f.name for f in fields if f.required]
        acquired = (
            "sa.AcquiredIQ(x=iq, capture=cap, power_units='mW', dynamic_range_dB=None)"
        )
        lines += [
            f'    assert_type({measurement_call(func, required)}, xr.DataArray)',
            '    assert_type(',
            f'        {measurement_call(func, required, iq=acquired)},',
            '        xr.DataArray,',
            '    )',
            '    assert_type(',
            f'        {measurement_call(func, required, "as_xarray=" + repr("delayed"))},',
            '        DelayedDataArray,',
            '    )',
            (
                f'    {measurement_call(func, required, "__bogus__=1")}'
                '  # ty: ignore[no-matching-overload]'
            ),
            *[
                (
                    f'    {measurement_call(func, required, f.name + "=object()")}'
                    '  # ty: ignore[invalid-argument-type]'
                )
                for f in fields
                if not _accepts_any(f.type)
            ],
        ]
    return '\n'.join(lines) + '\n'


def test_every_measurement_exposes_its_spec_fields(tmp_path: pathlib.Path) -> None:
    probe = tmp_path / 'probe_registry.py'
    probe.write_text(registry_probe())
    assert_checks_clean(probe)
