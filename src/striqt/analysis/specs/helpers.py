"""validation, conversion, and type hint introspection of the spec classes.

The spec classes are `pydantic.BaseModel` subclasses."""

from __future__ import annotations as __

import ast
import contextlib
import dataclasses
import fractions
import functools
import math
import re
import types
from collections.abc import (
    Generator,
    ItemsView,
    Iterable,
    Iterator,
    KeysView,
    Mapping,
    ValuesView,
)
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    ForwardRef,
    Literal,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

import jsonpointer
import numpy as np
import pydantic
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined, core_schema

from striqt.waveform.lib import util

_T = TypeVar('_T')
_G = TypeVar('_G', bound='structs.AnalysisGroup')
_S = TypeVar('_S', bound='structs.SpecBase')
_K = TypeVar('_K')
_V = TypeVar('_V')


if TYPE_CHECKING:
    import typing_extensions
    from typing_extensions import Concatenate

    from striqt.waveform.lib.typing import LRUWrapped

    from . import structs

    _P = typing_extensions.ParamSpec('_P')
    _R = TypeVar('_R', covariant=True)


class frozendict(Mapping[_K, _V]):
    """
    An immutable dictionary that supports hashing
    """

    __slots__ = ['_dict', '_hash']
    _dict: dict[_K, _V]
    _hash: int | None

    @classmethod
    def fromkeys(cls, seq: Iterable[_K], value: _V | None = None) -> frozendict[_K, _V]:
        return cls(dict.fromkeys(seq, value))

    def __new__(cls, *args: Any, **kwargs: Any) -> frozendict[_K, _V]:
        inst = super().__new__(cls)
        inst._dict = cast('dict[_K, _V]', dict(*args, **kwargs))
        inst._hash = None
        return inst

    def __reduce__(self) -> tuple[Any, ...]:
        return (self.__class__, (self._dict,))

    def __getitem__(self, key: _K) -> _V:
        return self._dict[key]

    def __contains__(self, key: object) -> bool:
        return key in self._dict

    def copy(self) -> frozendict[_K, _V]:
        return self.__class__(self)

    def __iter__(self) -> Iterator[_K]:
        return iter(self._dict)

    def __len__(self) -> int:
        return len(self._dict)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self._dict!r})'

    def __hash__(self) -> int:
        if self._hash is not None:
            return self._hash

        self._hash = hash(frozenset(self._dict.items()))
        return self._hash

    def __eq__(self, other: object) -> bool:
        if isinstance(other, frozendict):
            return self._dict == other._dict
        if isinstance(other, Mapping):
            return self._dict == dict(other.items())
        return NotImplemented

    def __or__(self, other: Any) -> frozendict[_K, _V]:
        if not isinstance(other, (dict, self.__class__)):
            return NotImplemented
        new = dict(self)
        new.update(other)
        return self.__class__(new)

    def __ror__(self, other: Any) -> dict[Any, Any]:
        if isinstance(other, dict):
            return other | self._dict
        elif isinstance(other, frozendict):
            return other._dict | self._dict
        elif hasattr(other, '__len__') or hasattr(other, '__iter__'):
            return dict(other) | self._dict
        else:
            raise TypeError('unsupported mapping')

    def __ior__(self, other: Any) -> frozendict[_K, _V]:
        raise TypeError(f"'{self.__class__.__name__}' object is frozen")

    def items(self) -> ItemsView[_K, _V]:
        return self._dict.items()

    def keys(self) -> KeysView[_K]:
        return self._dict.keys()

    def values(self) -> ValuesView[_V]:
        return self._dict.values()

    def update(self, other: dict[_K, _V], /):
        raise TypeError(f"'{self.__class__.__name__}' object is frozen")

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        # pydantic validates a `frozendict[K, V]` field as a ``dict[K, V]``, then
        # `freeze` returns the dict as a `frozendict`
        args = get_args(source) or (Any, Any)
        inner = handler.generate_schema(dict[args[0], args[1]])
        return core_schema.no_info_after_validator_function(
            freeze,
            inner,
            serialization=core_schema.plain_serializer_function_ser_schema(dict),
        )


def Meta(
    standard_name: str,
    units: str | None = None,
    *,
    description: str | None = None,
    **kws: Any,
) -> Any:
    """return the field annotation that sets the `standard_name` and `units` attrs.

    Args:
        standard_name: the `standard_name` attr of the field in xarray output
        units: the `units` attr; None selects a field without a `units` attr
        description: the text rendered in the schema reference; None selects
            `standard_name`
        **kws: keywords forwarded to `pydantic.Field`, e.g., the bounds ``gt`` and
            ``ge``
    """
    extra: dict[str, Any] = {'standard_name': standard_name}
    if units is not None:
        # xarray objects with units == None cannot be saved to netcdf;
        # in this case, omit
        extra['units'] = units
    if description is None:
        description = standard_name
    return pydantic.Field(description=description, json_schema_extra=extra, **kws)


_CONSTRAINTS = (
    'gt',
    'ge',
    'lt',
    'le',
    'multiple_of',
    'min_length',
    'max_length',
    'pattern',
)


def meta_extra(meta: FieldInfo) -> dict[str, Any]:
    """return the `standard_name` and `units` attrs set by `Meta` on `meta`."""
    extra = meta.json_schema_extra
    if not isinstance(extra, dict):
        return {}
    return {k: v for k, v in extra.items() if k != 'per_port'}


def meta_constraints(meta: FieldInfo) -> dict[str, Any]:
    """return the constraints of `meta` that are set, keyed by constraint name."""
    found: dict[str, Any] = {}
    for item in meta.metadata:
        for key in _CONSTRAINTS:
            value = getattr(item, key, None)
            if value is not None:
                found.setdefault(key, value)
    return found


# %% type hint introspection
# the `Annotated` metadata that marks a `PerPort` type
PER_PORT: Any = pydantic.Field(json_schema_extra={'per_port': True})


def _marks_per_port(meta: Any) -> bool:
    if meta is PER_PORT:
        return True
    # pydantic merges the marker of a top-level field hint into the field info
    extra = getattr(meta, 'json_schema_extra', None)
    return (
        isinstance(meta, FieldInfo) and isinstance(extra, dict) and 'per_port' in extra
    )


_NoneType = type(None)


@dataclasses.dataclass(frozen=True)
class ResolvedHint:
    """a field type hint with its `Annotated`, ``Optional``, and `PerPort` wrappers removed."""

    members: tuple[Any, ...]
    """the union members other than None, each without its `Annotated` wrapper"""
    metas: tuple[FieldInfo, ...]
    """the `Meta` objects of the wrappers, outermost first"""
    optional: bool
    """True when None is a member"""
    per_port: bool
    """True when an `Annotated` wrapper carries the `PER_PORT` marker"""


def is_union_origin(origin: Any) -> bool:
    """return True when `origin` is `typing.Union` or `types.UnionType`."""
    # types.UnionType, the origin of ``X | Y``, is absent on python 3.9
    union_type = getattr(types, 'UnionType', None)
    return origin is Union or (union_type is not None and origin is union_type)


def _is_variadic_tuple(hint: Any) -> bool:
    args = get_args(hint)
    return get_origin(hint) is tuple and len(args) == 2 and args[1] is Ellipsis


def _typevar_bound(var: TypeVar) -> Any:
    bound = var.__bound__
    if isinstance(bound, ForwardRef):
        bound = bound.__forward_arg__
    if isinstance(bound, str):
        # a bound written as a string (``bound='specs.Source'``) names an attribute of
        # an entry of `TYPES_NAMESPACE`
        head, *names = bound.split('.')
        found = TYPES_NAMESPACE.get(head, Any)
        for name in names:
            found = getattr(found, name, Any)
        return found
    return Any if bound is None else bound


def _unwrap(hint: Any, metas: list[FieldInfo]) -> tuple[list[Any], bool]:
    """return the union members of `hint` and whether a wrapper carries `PER_PORT`.

    The `Meta` objects of the wrappers are appended to `metas`, outermost
    first. A `TypeVar` is replaced by `_typevar_bound`.
    """
    origin = get_origin(hint)
    if origin is Annotated:
        args = get_args(hint)
        # typing flattens nested Annotated hints, so the outermost metadata is last
        metas.extend(
            m
            for m in reversed(args[1:])
            if isinstance(m, FieldInfo) and m is not PER_PORT
        )
        members, per_port = _unwrap(args[0], metas)
        return members, per_port or any(_marks_per_port(m) for m in args[1:])
    if is_union_origin(origin):
        members: list[Any] = []
        per_port = False
        for arg in get_args(hint):
            inner, flag = _unwrap(arg, metas)
            members.extend(inner)
            per_port = per_port or flag
        return members, per_port
    if isinstance(hint, TypeVar):
        return _unwrap(_typevar_bound(hint), metas)
    return [hint], False


def hint_attrs(hint: Any) -> dict[str, Any]:
    """return the `Meta` attrs (`standard_name`, `units`) of a field type hint.

    Where several `Meta` wrappers of `hint` set the same key, the key is set to the
    value that is not None from the outermost of those wrappers.
    """
    attrs: dict[str, Any] = {}
    for meta in resolve_hint(hint).metas:
        for key, value in meta_extra(meta).items():
            if value is not None:
                attrs.setdefault(key, value)
    return attrs


def resolve_hint(hint: Any) -> ResolvedHint:
    """strip the `Annotated`, ``Optional``, and `PerPort` wrappers of a field type hint.

    A `TypeVar` in `hint` resolves to the bound of the variable, and to `Any` for a
    variable without a bound.

    Args:
        hint: a type hint with its `Annotated` wrappers, as `spec_fields` returns it

    Returns:
        a `ResolvedHint` with the union members other than None in declaration
        order, the `Meta` objects outermost first, `optional` from a None
        member, and `per_port` from the `PER_PORT` marker; a variadic tuple member
        (the tuple side of `PerPort`) is dropped when a scalar member remains
    """
    metas: list[FieldInfo] = []
    members, per_port = _unwrap(hint, metas)
    optional = _NoneType in members
    members = [m for m in members if m is not _NoneType]
    scalars = [m for m in members if not _is_variadic_tuple(m)]
    if scalars:
        members = scalars
    return ResolvedHint(tuple(members), tuple(metas), optional, per_port)


def qualname(cls: type) -> str:
    """return the module-qualified name of `cls`, as ``module.QualName``."""
    return f'{cls.__module__}.{cls.__qualname__}'


@util.lru_cache()
def field_owners(cls: type) -> dict[str, type]:
    """return the spec class in the MRO of `cls` that first declares each field.

    The returned dict is cached and shared between calls. Callers must not mutate
    the dict.

    Returns:
        a dict keyed by field name in base-to-derived order
    """
    owners: dict[str, type] = {}
    for klass in reversed(cls.__mro__):
        fields = getattr(klass, '__pydantic_fields__', None)
        if not isinstance(fields, dict):
            continue
        for name in fields:
            owners.setdefault(name, klass)
    return owners


# %% field access
NODEFAULT: Any = PydanticUndefined

# the names that the string type hints of a spec class may use beyond the globals of
# the module that defines the class, e.g., the bound of a type variable
TYPES_NAMESPACE: dict[str, Any] = {}


@dataclasses.dataclass(frozen=True)
class SpecField:
    """the name, the type hint, and the default of one field of a spec class."""

    name: str
    """the key of the field in `to_dict`"""
    type: Any
    """the field type hint, with its `Annotated` wrappers"""
    default: Any
    """the default value; `NODEFAULT` for a required field or a field with a factory"""
    default_factory: Any
    """the callable that returns the default value; `NODEFAULT` when there is none"""

    @property
    def required(self) -> bool:
        """True when the field has neither a default nor a default factory"""
        return self.default is NODEFAULT and self.default_factory is NODEFAULT


def _declared_hints(cls: type) -> dict[str, Any]:
    """return the type hints of `cls` as written, or an empty dict when a name in
    the hints does not resolve in the module of the class that declares the hint."""
    try:
        return get_type_hints(cls, include_extras=True)
    except Exception:
        return {}


def _has_typevar(hint: Any) -> bool:
    if isinstance(hint, TypeVar):
        return True
    return any(_has_typevar(arg) for arg in get_args(hint))


@util.lru_cache()
def spec_fields(cls: type[structs.SpecBase]) -> tuple[SpecField, ...]:
    """return the fields of the spec class `cls`, in declaration order."""
    declared = _declared_hints(cls)
    fields = []
    for name, info in cls.model_fields.items():
        hint = declared.get(name)
        # a declared field hint of a parametrized generic class contains the type
        # variable, so the hint with the type argument is read from pydantic
        if hint is None or (_has_typevar(hint) and not _has_typevar(info.annotation)):
            hint = info.annotation
            if info.description is not None or info.json_schema_extra or info.metadata:
                # pydantic moves the outermost `Annotated` metadata into the field info
                hint = Annotated[hint, info]
        factory = NODEFAULT if info.default_factory is None else info.default_factory
        fields.append(SpecField(name, hint, info.default, factory))
    return tuple(fields)


def field_names(
    spec: structs.SpecBase | type[structs.SpecBase],
) -> tuple[str, ...]:
    """return the field names of a spec class or instance, in declaration order."""
    cls = spec if isinstance(spec, type) else type(spec)
    return tuple(cls.model_fields)


def tag_of(cls: type[structs.SpecBase]) -> tuple[str, str] | None:
    """return the name and the value of the tag field of `cls`, or None without a tag."""
    name = getattr(cls, '__tag_field__', None)
    if name is None or name not in cls.model_fields:
        return None
    value = cls.model_fields[name].default
    return (name, value) if isinstance(value, str) else None


# %% validation of (capture, analysis spec) combinations
class SpecValidationError(ValueError):
    """a failed validation of a spec, located by a field path."""

    def __init__(
        self,
        message: str,
        path: tuple[str, ...] = (),
        locations: tuple[str, ...] = (),
        others: tuple[SpecValidationError, ...] = (),
    ) -> None:
        """store the message and the paths of one failure.

        Args:
            message: the text of the failure, without a path
            path: the tokens of the field path from the root of the validated
                object, rendered as ``$.analysis.spectrogram`` before `message`
            locations: further paths at which the same failure is located,
                rendered after `message` as ``at ... on ...`` in the order given
            others: the further failures of the same validation
        """
        self.message = message
        self.path = tuple(path)
        self.locations = tuple(locations)
        self.others = tuple(others)
        super().__init__(str(self))

    def __str__(self) -> str:
        text = self.message
        if self.path:
            text = f'${"".join(self.path)}: {text}'
        if self.locations:
            text += ' - at ' + ' on '.join(f'${loc}' for loc in self.locations)
        return text

    def prepend(self, *parts: str) -> SpecValidationError:
        others = tuple(other.prepend(*parts) for other in self.others)
        return type(self)(
            self.message, tuple(parts) + self.path, self.locations, others
        )

    def at(self, *locations: str) -> SpecValidationError:
        """return a copy with `locations` prepended to the ``at ... on ...`` trailer"""
        return type(self)(
            self.message, self.path, tuple(locations) + self.locations, self.others
        )

    @property
    def errors(self) -> tuple[SpecValidationError, ...]:
        """this failure followed by `others`"""
        return (self, *self.others)


ValidationError = SpecValidationError

# the name of a mapping key or a field that a path writes as ``.name``
_PATH_NAME = re.compile(r'[^\W\d]\w*')
_PATH_TOKEN = re.compile(
    rf"""\.({_PATH_NAME.pattern})|\[(\d+)\]|\[('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")\]"""
)


def _key_token(key: str) -> str:
    """return the path token of the mapping key `key`.

    The token is ``.key`` for a key with the form of a Python identifier, and
    ``['key']`` with the repr of `key` otherwise.
    """
    if _PATH_NAME.fullmatch(key):
        return f'.{key}'
    return f'[{key!r}]'


def _token_key(token: str) -> str:
    """return the mapping key, field name, or index text written by the path `token`."""
    match = _PATH_TOKEN.fullmatch(token)
    if match is None:
        return token[1:]
    name, index, quoted = match.groups()
    if quoted is not None:
        return ast.literal_eval(quoted)
    return name or index


def json_pointer_of_path(path: str) -> str:
    """convert the path tokens that start `path` to a JSON pointer (RFC 6901).

    A ``.name`` token and an ``[index]`` token each give one reference token. A
    ``['key']`` token gives the mapping key, with ``~`` written as ``~0`` and ``/``
    as ``~1``.

    Args:
        path: a joined `SpecValidationError.path` or one entry of
            `SpecValidationError.locations`, e.g.,
            ``".by_source['radio-03'].captures[0].gain"``; the text after the
            leading run of tokens is not read

    References:
        P. Bryan, K. Zyp, and M. Nottingham, "JavaScript Object Notation (JSON)
        Pointer," RFC 6901, IETF, 2013. https://www.rfc-editor.org/rfc/rfc6901
    """
    keys = []
    position = 0
    while True:
        match = _PATH_TOKEN.match(path, position)
        if match is None:
            return jsonpointer.JsonPointer.from_parts(keys).path
        keys.append(_token_key(match.group()))
        position = match.end()


def pointers_of(error: SpecValidationError) -> tuple[str, list[str]]:
    """return the JSON pointer of the field `error` names and of its further locations."""
    return (
        json_pointer_of_path(''.join(error.path)),
        [json_pointer_of_path(location) for location in error.locations],
    )


def _child(node: Any, part: Any) -> tuple[Literal['key', 'field', 'index'] | None, Any]:
    """return the kind of address that `part` is in `node`, and the child at `part`.

    The kind is ``'key'`` for a key of a mapping, ``'field'`` for a field of a
    spec, ``'index'`` for an index in a list or tuple, and None otherwise.
    """
    from .structs import SpecBase

    if isinstance(node, Mapping) and part in node:
        return 'key', node[part]
    if isinstance(node, SpecBase) and part in type(node).model_fields:
        return 'field', getattr(node, part)
    if isinstance(node, (list, tuple)) and isinstance(part, int) and part < len(node):
        return 'index', node[part]
    return None, None


def _path_of_loc(loc: tuple[Any, ...], data: Any) -> tuple[str, ...]:
    """return the path tokens of the pydantic error location `loc` in the input `data`.

    A part of `loc` is kept when the part is a key, a field, or an index in `data`
    at the position of the part. The last part of `loc` is also kept when the part
    names a missing field. A string key of a mapping is written as ``.key`` when
    the key has the form of a Python identifier, and as ``['key']`` otherwise.
    """
    from .structs import SpecBase

    # pydantic writes the name of a union member and the tag of a discriminated union
    # as parts of `loc`
    path: list[str] = []
    node = data
    for position, part in enumerate(loc):
        kind, child = _child(node, part)
        if kind == 'key':
            path.append(_key_token(part) if isinstance(part, str) else f'[{part!r}]')
        elif kind == 'field':
            path.append(f'.{part}')
        elif kind == 'index':
            path.append(f'[{part}]')
        if kind is not None:
            node = child
        elif (
            position == len(loc) - 1
            and isinstance(part, str)
            and isinstance(node, (Mapping, SpecBase))
        ):
            path.append(f'.{part}')
    return tuple(path)


def _ends_with_tag(loc: tuple[Any, ...], data: Any) -> bool:
    """return whether the last part of `loc` is the tag of a discriminated union member.

    A part is a tag when 2 conditions hold for the object in `data` at the earlier
    parts of `loc`. The part is a string equal to a value in the object. Further,
    the part is not a key or a field of the object.
    """
    from .structs import SpecBase

    node = data
    for part in loc[:-1]:
        kind, child = _child(node, part)
        if kind is not None:
            node = child
    last = loc[-1] if loc else None
    if not isinstance(last, str):
        return False
    if isinstance(node, SpecBase):
        node = {name: getattr(node, name) for name in type(node).model_fields}
    if not isinstance(node, Mapping) or last in node:
        return False
    return any(isinstance(v, str) and v == last for v in node.values())


def from_pydantic(ex: pydantic.ValidationError, data: Any) -> SpecValidationError:
    """convert the failures in `ex` to a `SpecValidationError`.

    A `SpecValidationError` raised by a validator keeps its message and locations.

    Args:
        ex: the failures of one validation of `data`
        data: the input of the validation; a part of a failure location is kept in
            the path when the part is a key, a field, or an index in `data`

    Returns:
        the first failure in `ex`, with the remaining failures in `others`
    """
    converted: list[SpecValidationError] = []
    for error in ex.errors(include_url=False):
        path = _path_of_loc(error['loc'], data)
        original = error.get('ctx', {}).get('error')
        if isinstance(original, SpecValidationError):
            if _ends_with_tag(error['loc'], data):
                path = path[:-1]
            converted.extend(e.prepend(*path) for e in original.errors)
            continue
        kind = error['type']
        if kind == 'missing' and path:
            message = f'Object missing required field `{_token_key(path[-1])}`'
            path = path[:-1]
        elif kind == 'extra_forbidden' and path:
            message = f'Object contains unknown field `{_token_key(path[-1])}`'
            path = path[:-1]
        elif original is not None:
            message = str(original)
        else:
            message = error['msg']
        converted.append(SpecValidationError(message, path))
    first = converted[0]
    return SpecValidationError(
        first.message, first.path, first.locations, tuple(converted[1:])
    )


@contextlib.contextmanager
def validation_path(*parts: str) -> Generator[None, None, None]:
    """prepend `parts` to the field path of a validation failure raised in the block.

    Yields:
        None, once, for the body of the ``with`` block

    Raises:
        SpecValidationError: in place of a `SpecValidationError`, `ValueError`, or
            `TypeError` raised in the block, with `parts` joined ahead of the field
            path of the original exception
    """

    try:
        yield
    except SpecValidationError as ex:
        raise ex.prepend(*parts) from ex.__cause__
    except (ValueError, TypeError) as ex:
        raise SpecValidationError(str(ex), parts) from ex


def enabled_specs(group: structs.AnalysisGroup) -> dict[str, structs.Analysis]:
    """return the specs of the enabled measurements of `group`.

    Returns:
        the value of each field of `group` that is not None, keyed by field name
        in declaration order
    """
    specs = {name: getattr(group, name) for name in field_names(group)}
    return {name: spec for name, spec in specs.items() if spec is not None}


def narrow_analysis_group(group: _G, names: Iterable[str]) -> _G:
    """return a copy of `group` with only the measurements in `names` enabled.

    Args:
        group: sets the type of the return value and the values of the kept fields
        names: the field names to keep; each must be an enabled field of `group`

    Returns:
        an instance of ``type(group)`` with the kept fields at the values of `group`
        and every other field at the default None

    Raises:
        KeyError: if a name in `names` is not an enabled field of `group`
    """
    enabled = enabled_specs(group)
    missing = [name for name in names if name not in enabled]
    if missing:
        raise KeyError(f'{missing!r} are not enabled fields of {type(group).__name__}')
    return type(group)(**{name: enabled[name] for name in names})


@util.lru_cache(4096)
def convert_spec_cached(spec_cls: type[_S], spec: structs.SpecBase) -> _S:
    """project `spec` onto the fields declared by `spec_cls`.

    The return value is cached in a process-global `lru_cache` of 4096 entries,
    keyed by `spec_cls` and `spec`.
    `clear_caches` empties the cache.

    Returns:
        an instance of `spec_cls` with the matching fields of `spec`, or `spec`
        itself when ``type(spec)`` is `spec_cls`

    Raises:
        ValidationError: when `spec_cls` rejects the field values read from `spec`
    """
    return convert_spec(spec, type=spec_cls)


@overload
def lru_cache_on_converted(
    spec_type: type[structs.SpecBase], /, *, maxsize: int | None = 128
) -> Callable[
    [Callable[Concatenate[Any, _P], _R]],
    LRUWrapped[Concatenate[structs.SpecBase, _P], _R],
]:
    pass


@overload
def lru_cache_on_converted(
    capture_type: type[structs.SpecBase],
    spec_type: type[structs.SpecBase],
    /,
    *,
    maxsize: int | None = 128,
) -> Callable[
    [Callable[Concatenate[Any, Any, _P], _R]],
    LRUWrapped[Concatenate[structs.SpecBase, structs.SpecBase, _P], _R],
]:
    pass


def lru_cache_on_converted(
    *spec_types: type[structs.SpecBase], maxsize: int | None = 128
) -> Callable[[Callable[..., _R]], LRUWrapped[..., _R]]:
    """cache the decorated function after conversion of the leading arguments.

    Each of the first ``len(spec_types)`` positional arguments is converted with
    `convert_spec_cached` before the cache lookup. Calls that differ only in fields
    not declared by the target types read the same cache entry. Each of those
    arguments must be hashable and convertible by `convert_spec`. The wrapper of the
    decorated function exposes `cache_clear` and `cache_info`. `clear_caches` clears
    the cache of the wrapper.

    Args:
        spec_types: the target struct type of each leading positional argument, in
            order
        maxsize: the maximum count of entries in the cache of the wrapper; None
            selects a cache without a bound

    Returns:
        a decorator that returns the caching wrapper of the decorated function

    Raises:
        TypeError: from the wrapper, when fewer than ``len(spec_types)`` arguments
            are passed by position
    """

    def wrapper(func: Callable[..., _R]) -> LRUWrapped[..., _R]:
        cached = util.lru_cache(maxsize)(func)

        @functools.wraps(func)
        def wrapped(*args: Any, **kwargs: Any) -> _R:
            if len(args) < len(spec_types):
                raise TypeError(
                    f'{func.__name__} needs its first {len(spec_types)} argument(s) '  # ty: ignore[missing-attribute]
                    'passed by position, since they are converted before the cache '
                    'lookup'
                )

            converted = tuple(
                convert_spec_cached(spec_cls, arg)
                for spec_cls, arg in zip(spec_types, args)
            )

            return cached(*converted, *args[len(spec_types) :], **kwargs)

        # functools.wraps does not copy these from the lru_cache wrapper
        cast(Any, wrapped).cache_clear = cached.cache_clear
        cast(Any, wrapped).cache_info = cached.cache_info

        return cast('LRUWrapped[..., _R]', wrapped)

    return wrapper


@util.lru_cache()
def get_capture_type_attrs(capture_cls: type[structs.SpecBase]) -> dict[str, Any]:
    """return the `Meta` attrs (`standard_name`, `units`) of each field in `capture_cls`.

    A key set by several `Meta` wrappers of one field takes the value of the
    outermost wrapper. The returned dict is cached and shared between calls.
    Callers must not mutate the dict.
    """
    return {name: hint_attrs(hint) for name, hint in field_types(capture_cls).items()}


@util.lru_cache()
def field_types(cls: type[structs.SpecBase]) -> dict[str, Any]:
    """return the annotated type of each field in the spec class `cls`, keyed by field name.

    The returned dict is cached and shared between calls. Callers must not mutate
    the dict.
    """
    return {field.name: field.type for field in spec_fields(cls)}


get_capture_field_types = field_types


def to_jsonable(obj: Any, *, nonfinite: Literal['null', 'str'] = 'null') -> Any:
    """return `obj` with each tuple as a list and each non-finite float replaced.

    Args:
        obj: a tree of dicts, lists, tuples, and scalars, as `to_builtins` returns it
        nonfinite: ``'null'`` selects None in place of an inf or nan float, and
            ``'str'`` selects the `str` of the float, e.g., ``'inf'``

    Returns:
        a tree with a dict for each dict, with the keys unchanged, and a list for
        each list or tuple; an object other than a float, dict, list, or tuple is
        returned unchanged
    """
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        # JSON has no literal for inf or nan
        return None if nonfinite == 'null' else str(obj)
    if isinstance(obj, dict):
        return {k: to_jsonable(v, nonfinite=nonfinite) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [to_jsonable(v, nonfinite=nonfinite) for v in obj]
    return obj


@overload
def to_builtins(
    obj: structs.SpecBase, frozen: Literal[True]
) -> frozendict[str, Any]: ...


@overload
def to_builtins(
    obj: structs.SpecBase, frozen: bool | None = None
) -> dict[str, Any]: ...


@overload
def to_builtins(obj: Any, frozen: bool | None = None) -> Any: ...


def to_builtins(obj: Any, frozen: bool | None = None) -> Any:
    """return `obj` with each spec, mapping, and sequence as a builtin container.

    A spec is converted to a mapping of its field values, keyed by field name. The
    field named by the `__tag_field__` of the spec class is the first key. The
    mapping has no key for a field value of None when the `__omit_none__` of the spec
    class is true. The container types are selected by `frozen`:

    - None: a dict for each spec, dict, and `frozendict`, and a tuple for each tuple
      and list
    - False: a dict for each spec, dict, and `frozendict`, and a list for each tuple
      and list
    - True: a `frozendict` for each spec, dict, and `frozendict`, and a tuple for
      each tuple and list

    A `fractions.Fraction` is returned as a string. Any other object that is not an
    int or a bool is returned as a float when the object has a `__float__` method.
    """
    return _to_builtins(obj, frozen, _spec_base())


@functools.cache
def _spec_base() -> type[structs.SpecBase]:
    # `structs` imports this module, so `SpecBase` is imported at the first call. An
    # import statement in `to_builtins` adds about 0.7 us to each call on python 3.9,
    # so the return value is cached.
    from .structs import SpecBase

    return SpecBase


def _to_builtins(
    obj: Any, frozen: bool | None, spec_base: type[structs.SpecBase]
) -> Any:
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, spec_base):
        cls = obj.__class__
        items = obj.__dict__
        tag = cls.__tag_field__
        if tag is not None and tag in items:
            items = {tag: items[tag], **items}
        if cls.__omit_none__:
            items = {key: value for key, value in items.items() if value is not None}
        obj = items
    if isinstance(obj, (dict, frozendict)):
        converted = {
            key: _to_builtins(value, frozen, spec_base) for key, value in obj.items()
        }
        return frozendict(converted) if frozen else converted
    if isinstance(obj, (tuple, list)):
        if frozen is False:
            return [_to_builtins(v, frozen, spec_base) for v in obj]
        return tuple([_to_builtins(v, frozen, spec_base) for v in obj])
    if isinstance(obj, fractions.Fraction):
        return str(obj)
    if hasattr(obj, '__float__'):
        return float(obj)
    return obj


def _decimal_fraction(value: Any) -> Any:
    if isinstance(value, float):
        # a YAML/JSON float is the author's decimal (.001), not its binary expansion
        return fractions.Fraction(value).limit_denominator(10**10)
    return value


# ty reads the validator classes of pydantic 2.14 as `object` under the python 3.9
# rules, so a type with a validator is declared to ty as the validated type
if TYPE_CHECKING:
    Fraction = fractions.Fraction
else:
    Fraction = Annotated[
        fractions.Fraction, pydantic.BeforeValidator(_decimal_fraction)
    ]


def json_schema(cls: type[structs.SpecBase]) -> dict[str, Any]:
    """return the JSON schema of the spec class `cls`."""
    return cls.model_json_schema()


@overload
def freeze(obj: dict[_K, _V]) -> frozendict[_K, _V]:
    pass


@overload
def freeze(obj: tuple[_V, ...] | list[_V]) -> tuple[_V, ...]:
    pass


@overload
def freeze(obj: _T) -> _T:
    pass


def freeze(
    obj: Mapping[_K, _V] | tuple[_V, ...] | list[_V] | _T,
) -> frozendict[_K, _V] | tuple[_V, ...] | _T:
    """convert each list and dict in `obj`, including `obj`, to a tuple or `frozendict`."""
    if isinstance(obj, (list, tuple)):
        return tuple([freeze(v) for v in obj])
    if isinstance(obj, (dict, frozendict)):
        return frozendict({k: freeze(v) for k, v in obj.items()})
    return cast('_T', obj)


@overload
def unfreeze(obj: Mapping[_K, _V]) -> dict[_K, _V]:
    pass


@overload
def unfreeze(obj: tuple[_V, ...] | list[_V]) -> list[_V]:
    pass


@overload
def unfreeze(obj: _V) -> _V:
    pass


def unfreeze(
    obj: Mapping[_K, _V] | tuple[_V, ...] | list[_V] | _V,
) -> dict[_K, _V] | list[_V] | _V:
    """convert each tuple and `frozendict` in `obj`, including `obj`, to a list or dict."""
    if isinstance(obj, (list, tuple)):
        return [unfreeze(v) for v in obj]
    if isinstance(obj, (dict, frozendict)):
        return {k: unfreeze(v) for k, v in obj.items()}
    return cast('_V', obj)


@util.lru_cache()
def _adapter(type_: Any) -> pydantic.TypeAdapter[Any]:
    return pydantic.TypeAdapter(type_)


def convert(obj: Any, type_: Any) -> Any:
    """return `obj` converted to the type hint `type_`.

    Raises:
        SpecValidationError: when `obj` does not convert to `type_`
    """
    try:
        return _adapter(type_).validate_python(obj)
    except pydantic.ValidationError as ex:
        raise from_pydantic(ex, obj) from None


def convert_spec(other: structs.SpecBase, type: type[_S], **overrides: Any) -> _S:
    """return the spec `other` converted to an instance of `type`.

    The return value is `other` when ``type(other)`` is `type` and `overrides` is
    empty. Otherwise the return value is constructed from the attributes of `other`
    with the names of the fields of `type`.

    Args:
        other: the spec with the values to convert
        type: the spec class of the return value
        **overrides: values of the fields of `type`, keyed by field name; a field
            named in both `other` and `overrides` is set to the value in `overrides`
    """
    if other.__class__ is type and not overrides:
        return cast('_S', other)
    copied = {
        k: getattr(other, k)
        for k in type.model_fields
        if k not in overrides and hasattr(other, k)
    }
    return type(**copied, **overrides)


# %% field type introspection
_COORD_DEFAULTS: dict[Any, Any] = {
    float: 0.0,
    bool: False,
    int: 0,
    str: '',
    dict: {},
    frozendict: {},
}


def infer_coord_info(hint: Any) -> tuple[dict[str, Any], Any]:
    """return the `Meta` attrs and a default coordinate value for a field type hint.

    The attrs are the return value of `hint_attrs`. The value is
    determined by the type under the `Meta`, ``Optional``, and `PerPort` wrappers,
    in 3 cases:

    - a float, bool, int, str, or dict type: 0.0, False, 0, ``''``, or ``{}``
    - a `Literal` type: the Python type of the first value of the `Literal`
    - `numpy.datetime64`: the epoch, with ns resolution

    Returns:
        an ``(attrs, value)`` tuple of the attrs dict and the default value

    Raises:
        TypeError: if the hint is a union with a member count other than 1 after
            None and variable-length tuples are removed, or if the member is not
            one of the types listed above
    """
    resolved = resolve_hint(hint)
    attrs = hint_attrs(hint)

    if len(resolved.members) != 1:
        raise TypeError(
            f'cannot determine xarray type for union of types {resolved.members!r}'
        )

    (member,) = resolved.members
    origin = get_origin(member)
    if origin is Literal:
        return attrs, type(get_args(member)[0])
    if origin is not None:
        member = origin
    if member in _COORD_DEFAULTS:
        return attrs, _COORD_DEFAULTS[member]
    if member is np.datetime64:
        return attrs, np.datetime64(0, 'ns')
    raise TypeError(f'unsupported field type {member!r}')
