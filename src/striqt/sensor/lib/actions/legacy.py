"""action specs that set capture fields from an `adjust_captures` mapping"""

from __future__ import annotations as __

import dataclasses
import json
from collections import ChainMap, defaultdict
from collections.abc import Hashable, Mapping
from typing import Annotated, Any, Literal, Optional, Union, cast

from pydantic import Field, model_validator
from typing_extensions import Self

import striqt.analysis as sa
from striqt.analysis.specs.helpers import Meta, SpecValidationError, frozendict

from ... import specs
from ..typing import SA, SC, SP, SS

# %% spec types


class _Unset:
    """the type of the `UNSET` sentinel"""

    def __repr__(self) -> str:
        return 'UNSET'


UNSET: Any = _Unset()


class CaptureRemap(specs.SpecBase):
    """a lookup from the value of other capture fields to the value of one capture field.

    The lookup maps each value of the capture fields named by the key to the value of
    the adjusted field. With several key fields, a key value is a tuple.
    A tuple key value is written in YAML as the JSON array string of the tuple.
    """

    key: Union[str, tuple[str, ...]]
    lookup: frozendict[Union[tuple[Any, ...], Any], Any]
    required: bool = True
    default: Any = UNSET

    @model_validator(mode='after')
    def _validate_capture_remap(self) -> Self:
        if not isinstance(self.key, tuple) or len(self.key) == 1:
            return self

        lookup = dict(self.lookup)
        for k in self.lookup:
            if not isinstance(k, tuple):
                try:
                    new_key = tuple(json.loads(k))
                except (ValueError, TypeError) as ex:
                    raise SpecValidationError(
                        f'Expected a JSON array string as the key for fields '
                        f'{self.key!r}, got `{k!r}`',
                        ('.lookup',),
                    ) from ex
                lookup[new_key] = lookup.pop(k)
        lookup = sa.specs.helpers.freeze(lookup)
        self.__dict__['lookup'] = lookup
        return self

    def to_dict(self, unfreeze: bool = False, allow_tuple_keys: bool = True) -> dict:
        """return the field values as builtins, without `default` when `default` is `UNSET`."""
        map = super().to_dict(unfreeze, allow_tuple_keys)
        if self.default is UNSET:
            del map['default']
        return map


_CaptureMapScalarType = Union[float, int, str, bool, None]
_AdjustSourceCapturesMap = frozendict[str, Union[CaptureRemap, _CaptureMapScalarType]]
AdjustCapturesType = frozendict[
    Union[specs.types.SourceID, Literal['defaults']], _AdjustSourceCapturesMap
]


AdjustCaptures = Annotated[
    AdjustCapturesType,
    Meta(
        "Remaps of capture fields by source id (or 'defaults'), keyed by the value "
        'of another capture field; lookup keys are converted to the type of the '
        'keyed field'
    ),
]


@dataclasses.dataclass(frozen=True)
class RemapAdjuster:
    """a `CaptureAdjuster` that applies an `adjust_captures` mapping."""

    adjust: AdjustCapturesType
    """the values of capture fields by source id or ``'defaults'``, each a fixed value
    or a `CaptureRemap`"""

    def updates(
        self, capture: Mapping[str, Any], source_id: Optional[specs.types.SourceID]
    ) -> dict[str, Any]:
        return adjust_captures(capture, self.adjust, source_id)

    def path_fields(self, source_id: Optional[specs.types.SourceID]) -> dict[str, str]:
        return _get_source_capture_adjustments(self.adjust, source_id)


class LegacySweep(specs.Sweep[SS, SP, SC, SA]):
    """a `Sweep` with `adjust_captures` applied to each expanded capture.

    A field named in both a loop of `loops` and `adjust_captures` is set to the loop
    value.
    """

    adjust_captures: AdjustCaptures = Field(default_factory=frozendict)

    def model_post_init(self, context: Any, /) -> None:
        # `model_post_init` runs before the ``mode='after'`` validators of the base
        # class, so those validators expand the captures with the converted lookup keys
        super().model_post_init(context)
        self.__dict__['adjust_captures'] = _convert_label_lookup_keys(self)

    def capture_adjuster(self) -> Optional[specs.sequencing.CaptureAdjuster]:
        return _remap_adjuster(self.adjust_captures)


class LegacyManualYFactorCalibration(specs.ManualYFactorCalibration[SS, SP, SC, SA]):
    """a `ManualYFactorCalibration` with `adjust_captures` applied to each capture."""

    adjust_captures: AdjustCaptures = Field(default_factory=frozendict)

    def model_post_init(self, context: Any, /) -> None:
        # `model_post_init` runs before the ``mode='after'`` validators of the base
        # class, so those validators expand the captures with the converted lookup keys
        super().model_post_init(context)
        self.__dict__['adjust_captures'] = _convert_label_lookup_keys(self)

    def capture_adjuster(self) -> Optional[specs.sequencing.CaptureAdjuster]:
        return _remap_adjuster(self.adjust_captures)


def _remap_adjuster(adjust: AdjustCapturesType) -> Optional[RemapAdjuster]:
    if len(adjust) == 0:
        return None
    return RemapAdjuster(adjust)


def sweep_type_for(
    action_type: type[specs.ActionSpec[Any, Any, Any]],
) -> type[specs.Sweep[Any, Any, Any, Any]]:
    """return `LegacySweep` for a `LegacyManualYFactorCalibration` subclass, or `Sweep`."""
    if issubclass(action_type, LegacyManualYFactorCalibration):
        return LegacySweep
    return specs.Sweep


def remap_key_fields(
    spec: specs.ActionSpec[Any, Any, Any], source_id: Optional[specs.types.SourceID]
) -> dict[str, str]:
    """map each capture field that keys a `CaptureRemap` to the remapped field.

    Args:
        spec: a `LegacySweep` or a `LegacyManualYFactorCalibration`; any other spec
            selects an empty result
        source_id: the hex id that selects a block of `adjust_captures` applied on
            top of ``'defaults'``; None selects the ``'defaults'`` block only

    Returns:
        a dict from the name of each key field to the name of the first field with
        a `CaptureRemap` on that key
    """
    if not isinstance(spec, (LegacySweep, LegacyManualYFactorCalibration)):
        return {}
    return dict(_get_capture_adjust_dependencies(spec.adjust_captures, source_id))


def without_adjustments(
    sweep: specs.Sweep[SS, SP, SC, SA],
) -> specs.Sweep[SS, SP, SC, SA]:
    """return `sweep` with `adjust_captures` replaced by an empty mapping.

    A `sweep` that is not a `LegacySweep` is returned unchanged.
    """
    if isinstance(sweep, LegacySweep):
        return sweep.replace(adjust_captures={})
    return sweep


# %% evaluation


def adjust_captures(
    capture: Mapping[str, Any],
    adjust_spec: AdjustCapturesType,
    source_id: specs.types.SourceID | None,
) -> dict[str, Any]:
    """return the capture field values that `adjust_spec` sets for `capture`."""

    if not isinstance(capture, (dict, frozendict)):
        raise TypeError(
            f'Expected `capture` as a mapping, got `{type(capture).__name__}`'
        )

    fields = _get_capture_adjust_fields(adjust_spec, source_id)

    ret = {}
    key_lookup = ChainMap(ret, capture)  # type: ignore

    def get_key(fields: str | tuple[str, ...], name: str):
        if not isinstance(fields, tuple):
            field = fields
        elif len(fields) == 1:
            field = fields[0]
        else:
            values = [get_key(f, name) for f in fields]
            size = max(len(obj) if isinstance(obj, tuple) else 1 for obj in values)
            values = (specs.captures.ensure_tuple(v, size) for v in values)
            return tuple(zip(*values))
        try:
            value = key_lookup.get(field)
        except KeyError:
            raise KeyError(f'no such key {field!r} for field {name!r}')
        return value

    def do_lookup(
        lookup_spec: CaptureRemap,
        key,
        field_default: str | CaptureRemap | None,
    ):
        def lookup_one(k: Hashable) -> Any:
            try:
                return lookup_spec.lookup[k]
            except KeyError:
                if lookup_spec.default != UNSET:
                    return lookup_spec.default

                if isinstance(field_default, CaptureRemap):
                    default = field_default.default
                    required = field_default.required
                else:
                    default = UNSET
                    required = False

                if default != UNSET:
                    return default
                elif not lookup_spec.required or required:
                    return UNSET
                else:
                    raise SpecValidationError(
                        f'Object missing a lookup entry for key `{k!r}`',
                        (
                            '.adjust_captures',
                            f'[{source_id!r}]',
                            f'.{field}',
                            '.lookup',
                        ),
                    )

        if isinstance(key, tuple) and len(key) > 1:
            values = tuple(lookup_one(k) for k in key)
            if any(v == UNSET for v in values):
                return UNSET
            return values
        return lookup_one(key[0] if isinstance(key, tuple) else key)

    defaults = adjust_spec.get('defaults', {})
    default_fields = {k: v for k, v in defaults.items() if isinstance(v, CaptureRemap)}
    for field, lookup_spec in fields.items():
        if not isinstance(lookup_spec, CaptureRemap):
            ret[field] = lookup_spec
            continue

        key = get_key(lookup_spec.key, field)
        v = do_lookup(lookup_spec, key, field_default=default_fields.get(field, None))
        if v != UNSET:
            ret[field] = v

    return ret


@sa.util.lru_cache()
def list_capture_adjustments(
    spec: specs.CapturePlan[Any, Any, Any, Any], source_id: str
) -> dict[str, tuple[Any, ...]]:
    """list the unique values of each adjusted capture field across the plan of `spec`.

    The values of a field named in both a loop and `adjust_captures` are the loop
    values, in loop order. A capture does not contribute a value for a field left
    unadjusted in that capture by a `CaptureRemap` miss.

    Args:
        spec: a `LegacySweep`; any other spec selects an empty result
        source_id: the hex id that selects a block of `adjust_captures`; a field in
            both that block and the ``'defaults'`` block is set to the value from the
            block of `source_id`

    Returns:
        a dict keyed by field name, with the unique values in first-seen order as a
        tuple per field
    """
    if not isinstance(spec, LegacySweep):
        return {}

    adjust = spec.adjust_captures
    adjusted_fields = tuple(_get_capture_adjust_fields(adjust, source_id))
    lookup_fields = _list_capture_adjustments(adjust, source_id=source_id)
    only_fields = adjusted_fields + lookup_fields

    captures = specs.sequencing.loop_captures(
        spec, only_fields=only_fields, source_id=source_id
    )
    cdicts = cast(tuple[dict[str, Any], ...], specs.sequencing._to_builtins(captures))
    result: defaultdict[str, dict[Any, None]] = defaultdict(dict)

    for capture, cdict in zip(captures, cdicts):
        # `loop_captures` sets a field named in both a loop and `adjust_captures` to
        # the loop value, so each listed value is read from the expanded capture
        resolved = adjust_captures(cdict, adjust, source_id=source_id)
        for name in resolved:
            result[name][getattr(capture, name)] = None

    return {name: tuple(v.keys()) for name, v in result.items()}


def _convert_label_lookup_keys(
    sweep: LegacySweep | LegacyManualYFactorCalibration,
) -> AdjustCapturesType:
    """coerce the `adjust_captures` lookup keys of `sweep` to the keyed field types.

    Raises:
        SpecValidationError: if a source key is neither ``'defaults'`` nor a hex id,
            if a block is not a mapping, if a field is reserved or unknown for the
            capture type, or if a lookup key does not convert to the type of the
            keyed field
    """

    result = {}
    capture_cls = specs.captures.get_capture_type(type(sweep))

    field_types = sa.specs.helpers.get_capture_field_types(capture_cls)
    adjust_map = sweep.adjust_captures

    cls_repr = sa.util.qualified_name(capture_cls)

    for source_id, lookup_map in adjust_map.items():
        at_source = ('.adjust_captures', f'[{source_id!r}]')

        if not isinstance(lookup_map, (dict, frozendict)):
            raise SpecValidationError(
                'Expected `object` mapping capture field names to values', at_source
            )

        if source_id != 'defaults':
            try:
                bytes.fromhex(source_id)
            except ValueError:
                raise SpecValidationError(
                    'Expected `defaults` or a hex source id', at_source
                )

        result[source_id] = {}
        lookup_types = dict(field_types)
        for field, v in lookup_map.items():
            if field == 'port' or field in sa.specs.helpers.field_names(specs.Capture):
                raise SpecValidationError(
                    f'Object contains reserved capture field `{field}`', at_source
                )
            if field not in field_types:
                raise SpecValidationError(
                    f'Object contains unknown field `{field}` for capture type '
                    f'`{cls_repr}`',
                    at_source,
                )
            elif not isinstance(v, CaptureRemap):
                result[source_id][field] = v
                lookup_types[field] = str
                continue
            elif not isinstance(v.key, tuple):
                if v.key not in lookup_types:
                    continue
                key_type = lookup_types[v.key]
            elif len(v.key) == 1:
                key_type = lookup_types[v.key[0]]
            elif all(kc in lookup_types for kc in v.key):
                key_type = tuple[tuple(lookup_types[kc] for kc in v.key)]
            else:
                continue
            lookup = {}
            try:
                for k, value in v.lookup.items():
                    lookup_key = sa.specs.helpers.convert(k, key_type)
                    lookup[lookup_key] = value
            except SpecValidationError as ex:
                keys = specs.captures.ensure_tuple(v.key)
                names = ', '.join(f'`{k}`' for k in keys)
                plural = 'fields' if len(keys) > 1 else 'field'
                raise SpecValidationError(
                    f'Expected lookup keys matching the type of capture '
                    f'{plural} {names}',
                    at_source + (f'.{field}', '.lookup'),
                ) from ex

            result[source_id][field] = CaptureRemap(
                key=v.key, lookup=lookup, default=v.default, required=v.required
            )
            lookup_types[field] = str

    fixed = sa.specs.helpers.convert(result, AdjustCapturesType)
    return sa.specs.helpers.freeze(fixed)


@sa.util.lru_cache()
def _get_capture_adjust_fields(
    spec: AdjustCapturesType, source_id: str | None
) -> dict[str, str | CaptureRemap | float | None]:
    fields = {}
    map = spec

    for name, value in map.get('defaults', {}).items():
        if name not in fields:
            fields[name] = value

    if isinstance(source_id, str):
        source_fields = map.get(source_id, {})
        fields.update(source_fields)

    return fields


@sa.util.lru_cache()
def _get_capture_adjust_dependencies(
    spec: AdjustCapturesType, source_id: str | None
) -> dict[str, str]:
    adjust_specs = _get_capture_adjust_fields(spec, source_id)
    deps = {}
    for name, s in adjust_specs.items():
        if not isinstance(s, CaptureRemap):
            continue
        for k in specs.captures.ensure_tuple(s.key):
            deps.setdefault(k, name)
    return deps


def _get_source_capture_adjustments(
    spec: AdjustCapturesType,
    source_id: str | None,
) -> dict[str, Any]:
    ret = {}
    fields = _get_capture_adjust_fields(spec, source_id)

    for field, lookup_spec in fields.items():
        if isinstance(lookup_spec, str):
            ret[field] = lookup_spec

    return ret


@sa.util.lru_cache()
def _list_capture_adjustments(
    spec: AdjustCapturesType, source_id: str | None
) -> tuple[str, ...]:
    ret = set()
    fields = _get_capture_adjust_fields(spec, source_id)
    for lookup_spec in fields.values():
        if not isinstance(lookup_spec, CaptureRemap):
            continue

        for name in specs.captures.ensure_tuple(lookup_spec.key):
            if name not in fields:
                ret.add(name)

    return tuple(ret)
