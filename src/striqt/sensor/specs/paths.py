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


def get_path_fields(
    sweep: structs.ActionSpec,
    *,
    source_id: str | Callable[[], str],
    spec_path: Path | str | None = None,
    source_name: str | None = None,
    sensor_name: str | None = None,
    start_time: datetime | None = None,
) -> dict[str, str]:
    """return the ``{field_name}`` values for sink and calibration path templates.

    The return value has up to 7 keys:

    - ``start_time``: `start_time`, formatted as ``%Y%m%d-%Hh%Mm%S``;
    - ``binding``: the type name of `sweep`;
    - ``source_id``: the hex id of the source;
    - ``source_name``: `source_name`, or an empty string when `source_name` is None;
    - ``sensor_name``: `sensor_name`, or an empty string when `sensor_name` is None;
    - ``spec_name`` and ``parent_name``: the stem of `spec_path` and the name of the
      directory of `spec_path`, when `spec_path` is given.

    Args:
        sweep: the action spec with the type name returned as ``binding``
        source_id: hex id of the open source, or a callable that returns the id
        spec_path: the path of the file from which `sweep` was decoded; None
            selects a return value without ``spec_name`` and ``parent_name``
        source_name: the name of the open source; None for a source without a name
        sensor_name: the `name` in the ``sensor`` block of the spec resolved for the
            open source; None for a spec without a sensor name
        start_time: the local time of the start of the run; None selects the time
            of the call

    Returns:
        a dict of the string value of each path field, keyed by field name
    """

    assert isinstance(sweep, structs.ActionSpec)

    if isinstance(source_id, str):
        id_ = source_id
    else:
        id_ = source_id()

    if start_time is None:
        start_time = datetime.now()

    fields = {}
    fields['start_time'] = start_time.strftime('%Y%m%d-%Hh%Mm%S')
    fields['binding'] = type(sweep).__name__
    if spec_path is not None:
        fields['spec_name'] = Path(spec_path).stem
        fields['parent_name'] = Path(spec_path).parent.absolute().name
    fields['source_id'] = id_
    fields['source_name'] = '' if source_name is None else source_name
    fields['sensor_name'] = '' if sensor_name is None else sensor_name

    return fields


class PathFormatter:
    start_time: datetime
    """the local time at construction, formatted into the ``{start_time}`` path field"""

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
        self.start_time = datetime.now()
        self._sensor_names: dict[tuple[str, str | None], str | None] = {}

    def _sensor_name(self, source_id: str, source_name: str | None) -> str | None:
        """return the `name` in the ``sensor`` block of the spec resolved for a source.

        Returns:
            the name, or None for a spec type without a `sensor` field

        Raises:
            ValidationError: if the spec has `by_source` entries and no key equal to
                `source_id` or `source_name`
        """
        from . import action

        key = (source_id, source_name)
        if key not in self._sensor_names:
            resolved = action.resolve_source_entry(
                self.sweep_spec, source_id, source_name
            )
            sensor = getattr(resolved, 'sensor', None)
            self._sensor_names[key] = None if sensor is None else sensor.name
        return self._sensor_names[key]

    def __call__(self, path: str | Path) -> str:
        """return `path` with each ``{field_name}`` replaced by its path field.

        The call blocks until the controller for the source of the spec has stored
        the source id, when `path` has a field. The ``{sensor_name}`` field is read
        from the return value of `action.resolve_source_entry` for the id and the name of
        the source.

        Raises:
            KeyError: if `path` has a field that `get_path_fields` does not return
            ValidationError: if `path` has the ``{sensor_name}`` field, and the spec
                has `by_source` entries and no key equal to the id or the name of the
                source
        """
        path_fields = get_format_fields(str(path))
        if len(path_fields) == 0:
            return str(path)

        from ..lib.controller import lookup

        id_ = lookup.id(self.sweep_spec.source, timeout=self.id_timeout)
        name = lookup.name(self.sweep_spec.source, timeout=self.id_timeout)
        path = Path(path).expanduser()

        fields = get_path_fields(
            self.sweep_spec,
            source_id=id_,
            spec_path=self.spec_path,
            source_name=name,
            sensor_name=self._sensor_name(id_, name)
            if 'sensor_name' in path_fields
            else None,
            start_time=self.start_time,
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
