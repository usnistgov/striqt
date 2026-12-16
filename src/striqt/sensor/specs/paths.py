"""`str.format` fields for sink and calibration paths in a sweep specification"""

from __future__ import annotations as __

import string
from datetime import datetime
from pathlib import Path
from typing import Callable

import striqt.analysis as sa

from . import structs


@sa.util.lru_cache()
def get_format_fields(s: str, exclude: tuple[str, ...] = ()) -> list[str]:
    """list the field names of a `str.format` template in order of use.

    An auto-numbered ``{}`` is listed as ``''``. A repeated field is listed once per
    use.

    Args:
        s: the template, in `str.format` syntax
        exclude: field names omitted from the list
    """
    formatter = string.Formatter()
    return [
        name
        for _, name, *_ in formatter.parse(s)
        if name is not None and name not in exclude
    ]


@sa.util.lru_cache()
def get_path_fields(
    sweep: structs.ActionSpec,
    *,
    source_id: str | Callable[[], str],
    spec_path: Path | str | None = None,
    source_name: str | None = None,
) -> dict[str, str]:
    """return the ``{field_name}`` values for sink and calibration path templates.

    The return value has the keys in these 6 list items:

    - ``start_time``: the time of the first call with equal arguments, formatted as
      ``%Y%m%d-%Hh%Mm%S``;
    - ``sensor_binding``: the type name of `sweep`;
    - ``source_id``: the hex id of the source;
    - ``source_name``: `source_name`, or an empty string when `source_name` is None;
    - ``spec_name`` and ``parent_name``: the stem of `spec_path` and the name of the
      directory of `spec_path`, when `spec_path` is given;
    - the keys returned by `path_fields`, when `sweep` is a `CapturePlan` with a
      `CaptureAdjuster`. `path_fields` is called on that `CaptureAdjuster` with the
      hex id of the source. Where `path_fields` returns a key from an earlier item,
      the key is set to the value from `path_fields`.

    Args:
        source_id: hex id of the open source, or a callable that returns the id
        spec_path: the path of the file from which `sweep` was decoded; None
            selects a return value without ``spec_name`` and ``parent_name``
        source_name: the name of the open source; None for a source without a name

    Returns:
        a dict of the string value of each path field, keyed by field name
    """

    assert isinstance(sweep, structs.ActionSpec)

    if isinstance(source_id, str):
        id_ = source_id
    else:
        id_ = source_id()

    fields = {}
    fields['start_time'] = datetime.now().strftime('%Y%m%d-%Hh%Mm%S')
    fields['sensor_binding'] = type(sweep).__name__
    if spec_path is not None:
        fields['spec_name'] = Path(spec_path).stem
        fields['parent_name'] = Path(spec_path).parent.absolute().name
    fields['source_id'] = id_
    fields['source_name'] = '' if source_name is None else source_name

    if isinstance(sweep, structs.CapturePlan):
        adjuster = sweep.capture_adjuster()
        if adjuster is not None:
            fields.update(adjuster.path_fields(id_))

    return fields


class PathFormatter:
    def __init__(
        self,
        sweep: structs.ActionSpec,
        spec_path: Path | str | None = None,
        id_timeout: float = 5,
    ):
        self.sweep_spec = sweep
        if spec_path is None:
            self.spec_path = spec_path
        else:
            self.spec_path = Path(spec_path).resolve()
        self.id_timeout = id_timeout

    def __call__(self, path: str | Path) -> str:
        path_fields = get_format_fields(str(path))
        if len(path_fields) == 0:
            return str(path)

        from ..lib.controller import lookup

        id_ = lookup.id(self.sweep_spec.source, timeout=self.id_timeout)
        name = lookup.name(self.sweep_spec.source, timeout=self.id_timeout)
        path = Path(path).expanduser()

        fields = get_path_fields(
            self.sweep_spec, source_id=id_, spec_path=self.spec_path, source_name=name
        )

        try:
            path = Path(str(path).format(**fields))
        except KeyError as ex:
            key = ex.args[0]
            available = tuple(fields.keys())
            raise KeyError(
                f'sink path format field {key!r}, only {available!r} are allowed'
            ) from ex

        return str(path)
