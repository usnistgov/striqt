"""tests of the click commands in ``[project.scripts]``."""

import sys
from pathlib import Path

import click
import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    tomllib = None

PYPROJECT = Path(__file__).parent.parent / 'pyproject.toml'
CLI_DIR = Path(__file__).parent.parent / 'src' / 'striqt' / 'cli'


def console_script_targets() -> list[str]:
    if tomllib is None:
        return []
    with open(PYPROJECT, 'rb') as stream:
        scripts = tomllib.load(stream)['project']['scripts']
    return sorted(scripts.values())


def cli_modules() -> set[str]:
    """return the qualified name of each package under `striqt.cli` and of each module under `striqt.cli` with a name that does not start with an underscore"""
    names = {p.stem for p in CLI_DIR.glob('*.py') if not p.stem.startswith('_')}
    names |= {p.parent.name for p in CLI_DIR.glob('*/__init__.py')}
    return {f'striqt.cli.{name}' for name in names}


# %% cli


@pytest.mark.skipif(tomllib is None, reason='tomllib requires python >= 3.11')
def test_console_scripts_are_listed() -> None:
    targets = console_script_targets()
    assert {t.split(':')[0] for t in targets} == cli_modules()


@pytest.mark.parametrize('target', console_script_targets())
def test_cli_help_describes_the_command(target: str) -> None:
    import importlib

    import click

    module_name, attr = target.split(':')
    cli = getattr(importlib.import_module(module_name), attr)

    assert isinstance(cli, click.Command)
    assert isinstance(cli.help, str) and cli.help.strip(), f'{target} has no help'
    # a description passed as the command name has spaces and leaves `help` empty
    assert ' ' not in (cli.name or ''), f'{target} name {cli.name!r} is a description'


# %% zip_zarr


@pytest.mark.parametrize(
    ('flag', 'expected'),
    [
        ('-r', {'remove': True, 'force': False}),
        ('--remove', {'remove': True, 'force': False}),
        ('-f', {'remove': False, 'force': True}),
        ('--force', {'remove': False, 'force': True}),
    ],
)
def test_zip_zarr_flag_enables_its_option(
    flag: str,
    expected: dict[str, bool],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from click.testing import CliRunner

    from striqt.cli import zip_zarr

    calls: list[dict[str, bool]] = []
    monkeypatch.setattr(
        zip_zarr, 'zip_zarr', lambda *args, **kwargs: calls.append(kwargs)
    )
    store = tmp_path / 'in.zarr'
    store.mkdir()

    result = CliRunner().invoke(zip_zarr.cli, [str(store), flag])

    assert result.exit_code == 0
    assert calls == [expected]


# %% rechunk_zarr


@pytest.mark.parametrize(('level', 'accepted'), [(0, True), (9, True), (10, False)])
def test_rechunk_zarr_accepts_a_compression_level_from_0_to_9(
    level: int, accepted: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from click.testing import CliRunner

    from striqt.cli import rechunk_zarr

    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(rechunk_zarr, 'run', lambda *args: calls.append(args))
    store = tmp_path / 'in.zarr'
    store.mkdir()

    result = CliRunner().invoke(
        rechunk_zarr.cli, [str(store), '--compression', str(level)]
    )

    if accepted:
        assert result.exit_code == 0
        (args,) = calls
        assert (args[0], args[-1]) == (str(store), level)
    else:
        assert result.exit_code == click.UsageError.exit_code
        assert calls == []
