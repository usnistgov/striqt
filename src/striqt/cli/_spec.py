from __future__ import annotations as __

import os
from typing import TYPE_CHECKING

import click

if TYPE_CHECKING:
    from pathlib import Path

    import striqt.sensor as ss


def read_spec_or_exit(
    path: str | Path, *, output_path: str | None = None
) -> ss.specs.ActionBase:
    """decode the action spec in the yaml or json file at `path` through `read_spec`.

    Args:
        path: the yaml or json spec file
        output_path: replaces `sink.path` of the spec when given

    Raises:
        click.ClickException: if `read_spec` raises a `ValueError`, e.g., for a
            suffix of `path` other than ``.yaml``, ``.yml``, or ``.json``, or for a
            file that does not validate
        click.ClickException: if `path` or the `extensions` directory does not
            exist, or the extension module cannot be imported or raises a
            `TypeError`
    """
    # `PYDANTIC_ERRORS_INCLUDE_URL=0` removes the documentation link under each
    # failure in the text of a `pydantic.ValidationError`
    os.environ.setdefault('PYDANTIC_ERRORS_INCLUDE_URL', '0')

    import striqt.sensor as ss

    try:
        return ss.read_spec(path, output_path=output_path)
    except (ValueError, OSError, ImportError, TypeError) as ex:
        raise click.ClickException(str(ex)) from ex


def binding_name(spec: ss.specs.ActionBase) -> str:
    """return the name of the action binding of `spec`.

    Returns:
        the name of the `CapturePlan` class for a `DeployedCapturePlan`, and the
        name of the class of `spec` otherwise
    """
    spec_cls = type(spec)
    return (getattr(spec_cls, 'plan_cls', None) or spec_cls).__name__
