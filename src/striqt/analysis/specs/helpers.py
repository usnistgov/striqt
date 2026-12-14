"""support for the spec structs.

Conversions between dicts, structs, and other structs go through `msgspec.convert`
with ``strict=False`` and a decode hook that reads a `fractions.Fraction` from a
float or a string."""

from __future__ import annotations as __

import contextlib
import dataclasses
import fractions
import functools
import re
import types
from collections.abc import (
    Collection,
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
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    overload,
)

import msgspec
from msgspec import inspect as mi

from striqt.waveform.lib import util

_T = TypeVar('_T')
_S = TypeVar('_S', bound=msgspec.Struct)
_G = TypeVar('_G', bound='structs.AnalysisGroup')
_K = TypeVar('_K')
_V = TypeVar('_V')


if TYPE_CHECKING:
    import typing_extensions
    from typing_extensions import Concatenate

    from striqt.waveform.lib.typing import LRUWrapped

    from . import structs

    _P = typing_extensions.ParamSpec('_P')
    _R = TypeVar('_R', covariant=True)

    class _MetaP(typing_extensions.Protocol[_P, _R]):
        def __call__(
            self,
            standard_name: str,
            units: str | None = None,
            *args: _P.args,
            **kws: _P.kwargs,
        ) -> _R: ...

    def _like_meta(
        _: Callable[_P, _R], /
    ) -> Callable[[_MetaP[_P, _R]], _MetaP[_P, _R]]:
        def impl(x: _MetaP[_P, _R]) -> _MetaP[_P, _R]:
            return x

        return impl

else:

    def _like_meta(_):
        def impl(x):
            return x

        return impl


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

        h = 0
        for key, value in self.items():
            try:
                h ^= hash((key, value))
            except TypeError:
                raise TypeError(f'unhashable frozendict entry {(key, value)!r}')
        self._hash = h

        return self._hash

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


@_like_meta(msgspec.Meta)
def Meta(
    standard_name: str,
    units: str | None = None,
    *,
    description: str | None = None,
    **kws,
) -> msgspec.Meta:
    """return the field annotation that sets the `standard_name` and `units` attrs.

    Args:
        standard_name: the `standard_name` attr of the field in xarray output
        units: the `units` attr; None writes no units attr
        description: the text rendered in the schema reference; None selects
            `standard_name`
        **kws: constraints forwarded to `msgspec.Meta` (``gt``, ``ge``, ...)
    """
    extra = {'standard_name': standard_name}
    if units is not None:
        # xarray objects with units == None cannot be saved to netcdf;
        # in this case, omit
        extra['units'] = units
    if description is None:
        description = standard_name
    return msgspec.Meta(description=description, extra=extra, **kws)


# %% type hint introspection
class _PerPortMarker:
    """the `Annotated` metadata that marks a `PerPort` type"""

    def __repr__(self) -> str:
        return 'PER_PORT'


PER_PORT = _PerPortMarker()

_NoneType = type(None)


@dataclasses.dataclass(frozen=True)
class ResolvedHint:
    """a field type hint with its `Annotated`, ``Optional``, and `PerPort` wrappers removed."""

    members: tuple[Any, ...]
    """the union members other than None, each without its `Annotated` wrapper"""
    metas: tuple[msgspec.Meta, ...]
    """the `msgspec.Meta` objects of the wrappers, outermost first"""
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


def _typevar_bound(var: TypeVar, bounds: Mapping[str, Any] | None) -> Any:
    if bounds is not None and var.__name__ in bounds:
        return bounds[var.__name__]
    bound = var.__bound__
    # a bound written as a string (``bound='specs.Source'``) is a `ForwardRef` with no
    # namespace here; `bounds` supplies the type in its place
    if bound is None or isinstance(bound, (str, ForwardRef)):
        return Any
    return bound


def _unwrap(
    hint: Any, bounds: Mapping[str, Any] | None, metas: list[msgspec.Meta]
) -> tuple[list[Any], bool]:
    """return the union members of `hint` and whether a wrapper carries `PER_PORT`.

    The `msgspec.Meta` objects of the wrappers are appended to `metas`, outermost
    first. A `TypeVar` is replaced by `_typevar_bound`.
    """
    origin = get_origin(hint)
    if origin is Annotated:
        args = get_args(hint)
        # typing flattens nested Annotated hints, so the outermost metadata is last
        metas.extend(m for m in reversed(args[1:]) if isinstance(m, msgspec.Meta))
        members, per_port = _unwrap(args[0], bounds, metas)
        return members, per_port or any(m is PER_PORT for m in args[1:])
    if is_union_origin(origin):
        members: list[Any] = []
        per_port = False
        for arg in get_args(hint):
            inner, flag = _unwrap(arg, bounds, metas)
            members.extend(inner)
            per_port = per_port or flag
        return members, per_port
    if isinstance(hint, TypeVar):
        return _unwrap(_typevar_bound(hint, bounds), bounds, metas)
    return [hint], False


def resolve_hint(hint: Any, *, bounds: Mapping[str, Any] | None = None) -> ResolvedHint:
    """strip the `Annotated`, ``Optional``, and `PerPort` wrappers of a field type hint.

    Args:
        hint: a type hint with its `Annotated` wrappers, as `msgspec.structs.fields`
            resolves it
        bounds: the type that replaces each `TypeVar` in `hint`, keyed by the name
            of the variable; a variable absent from `bounds` resolves to its
            ``bound`` when that is a type, else to `Any`

    Returns:
        a `ResolvedHint` with the union members other than None in declaration
        order, the `msgspec.Meta` objects outermost first, `optional` from a None
        member, and `per_port` from the `PER_PORT` marker; a variadic tuple member
        (the tuple side of `PerPort`) is dropped when a scalar member remains
    """
    metas: list[msgspec.Meta] = []
    members, per_port = _unwrap(hint, bounds, metas)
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
    """return the struct class in the MRO of `cls` that first declares each field.

    The returned dict is cached and shared between calls. Callers must not mutate
    the dict.

    Returns:
        a dict keyed by field name in base-to-derived order
    """
    owners: dict[str, type] = {}
    for klass in reversed(cls.__mro__):
        fields = getattr(klass, '__struct_fields__', None)
        if not isinstance(fields, tuple):
            continue
        for name in fields:
            owners.setdefault(name, klass)
    return owners


# %% validation of (capture, analysis spec) combinations
class SpecValidationError(msgspec.ValidationError):
    """a spec validation failure with a msgspec-style field path.

    `path` is the chain of field accesses from the document root, rendered as
    msgspec renders a path (``$.analysis.spectrogram``) ahead of `message`.
    `locations` are further roots at which the same failure is located, rendered
    as an ``at ... on ...`` trailer in the order given.
    """

    def __init__(
        self,
        message: str,
        path: tuple[str, ...] = (),
        locations: tuple[str, ...] = (),
    ) -> None:
        self.message = message
        self.path = tuple(path)
        self.locations = tuple(locations)
        super().__init__(str(self))

    def __str__(self) -> str:
        text = self.message
        if self.path:
            text = f'${"".join(self.path)}: {text}'
        if self.locations:
            text += ' - at ' + ' on '.join(f'${loc}' for loc in self.locations)
        return text

    def prepend(self, *parts: str) -> SpecValidationError:
        return type(self)(self.message, tuple(parts) + self.path, self.locations)

    def at(self, *locations: str) -> SpecValidationError:
        """return a copy with `locations` prepended to the ``at ... on ...`` trailer"""
        return type(self)(self.message, self.path, tuple(locations) + self.locations)


_PATH_TOKEN = re.compile(r'\.([A-Za-z_]\w*)|\[(\d+)\]')


def json_pointer_of_path(path: str) -> str:
    """return the JSON pointer of the msgspec path tokens that start `path`.

    `path` is a joined `SpecValidationError.path` or one of its `locations`, such as
    ``'.captures[0].gain'``; the tokens end at the first character that is neither a
    ``.name`` nor an ``[index]``, so a description after the tokens is not read.
    """
    pointer = []
    position = 0
    while True:
        match = _PATH_TOKEN.match(path, position)
        if match is None:
            return ''.join(pointer)
        name, index = match.groups()
        pointer.append(f'/{name or index}')
        position = match.end()


def pointers_of(error: SpecValidationError) -> tuple[str, list[str]]:
    """return the JSON pointer of the field `error` names and of its further locations."""
    return (
        json_pointer_of_path(''.join(error.path)),
        [json_pointer_of_path(location) for location in error.locations],
    )


@contextlib.contextmanager
def validation_path(*parts: str) -> Generator[None, None, None]:
    """prepend `parts` to the field path of a validation failure raised in the block.

    Yields:
        None, once, for the body of the ``with`` block

    Raises:
        SpecValidationError: in place of a `SpecValidationError`, `ValueError`,
            `TypeError`, or `msgspec.ValidationError` raised in the block, with
            `parts` joined ahead of the field path of the original exception
    """

    try:
        yield
    except SpecValidationError as ex:
        raise ex.prepend(*parts) from ex.__cause__
    except (ValueError, TypeError, msgspec.ValidationError) as ex:
        raise SpecValidationError(str(ex), parts) from ex


# %% struct composition
def compose(base: type[_S], *mixins: type[msgspec.Struct]) -> type[_S]:
    """return a frozen, keyword-only subclass of `base` with the fields of `mixins`.

    A field that `base` and a mix-in both declare with equal type and default is
    declared once. Only fields are copied from a mix-in.

    Args:
        base: the single base class of the returned class
        mixins: struct types with the fields to add, in the order of the added fields

    Returns:
        a struct type named for `base` and `mixins`, in the module of `base`

    Raises:
        TypeError: when a mix-in declares a field of `base`, or of an earlier mix-in,
            with a different type or default, or when the class body of a mix-in
            defines `__post_init__` or a non-field attribute with a name that does
            not start with ``__``
    """
    declared = {f.name: f for f in msgspec.structs.fields(base)}
    fields: list[tuple[str, Any, Any]] = []
    for mixin in mixins:
        extras = {
            name
            for name in vars(mixin)
            if not name.startswith('__') and name not in mixin.__struct_fields__
        }
        if '__post_init__' in vars(mixin):
            extras.add('__post_init__')
        if extras:
            raise TypeError(
                f'{mixin.__name__} defines {sorted(extras)!r}, which a composed '
                'struct does not inherit'
            )
        for field in msgspec.structs.fields(mixin):
            ref = declared.setdefault(field.name, field)
            if ref is not field:
                if (ref.type, ref.default, ref.default_factory) != (
                    field.type,
                    field.default,
                    field.default_factory,
                ):
                    raise TypeError(
                        f'{mixin.__name__}.{field.name} differs in type or default '
                        f'from the field already declared for {base.__name__}'
                    )
                continue
            kws: dict[str, Any] = {}
            if field.default is not msgspec.NODEFAULT:
                kws['default'] = field.default
            if field.default_factory is not msgspec.NODEFAULT:
                kws['default_factory'] = field.default_factory
            if field.encode_name != field.name:
                kws['name'] = field.encode_name
            fields.append((field.name, field.type, msgspec.field(**kws)))

    name = '_'.join(
        ['', base.__name__.lstrip('_'), 'with']
        + [mixin.__name__.lstrip('_') for mixin in mixins]
    )
    cls = msgspec.defstruct(
        name,
        fields,
        bases=(base,),
        module=base.__module__,
        kw_only=True,
        frozen=True,
    )
    return cast('type[_S]', cls)


# %% struct field subsets
@dataclasses.dataclass(frozen=True)
class SpecSubset:
    """the field relation between a struct decorated with `subset_of` and its base."""

    base: type[msgspec.Struct]
    """the struct type with the reference fields"""
    without: frozenset[str]
    """names of the `base` fields that the subset omits"""
    optional: frozenset[str]
    """names of the kept fields widened to ``Optional`` with default ``None``"""


_spec_subsets: dict[type[msgspec.Struct], SpecSubset] = {}


def subset_of(
    base: type[msgspec.Struct],
    *,
    without: Collection[str] = (),
    optional: Collection[str] = (),
) -> Callable[[type[_S]], type[_S]]:
    """verify at class creation that a struct has the fields of `base` except `without`.

    Each field of the decorated struct must match the field of `base` with the same
    name in annotated type and default. A field named in `optional` is instead
    annotated ``Optional[<base type>]`` with default ``None``. The decorator records
    the relation for `spec_subset`.

    Args:
        base: the struct type with the reference fields
        without: names of `base` fields that the decorated struct omits
        optional: names of kept fields that the decorated struct widens to
            ``Optional`` with a ``None`` default

    Returns:
        a decorator that returns the decorated class unchanged

    Raises:
        TypeError: from the returned decorator, when the fields, annotated types, or
            defaults of the decorated class differ from those of `base` minus
            `without`, or when `without` or `optional` names a field that does not
            exist
    """
    without = frozenset(without)
    optional = frozenset(optional)

    def decorate(cls: type[_S]) -> type[_S]:
        base_fields = {f.name: f for f in msgspec.structs.fields(base)}
        fields = {f.name: f for f in msgspec.structs.fields(cls)}
        label = f'{cls.__name__} as a subset of {base.__name__}'

        problems: list[str] = []
        if not without <= set(base_fields):
            problems.append(
                f'without names unknown fields {sorted(without - set(base_fields))!r}'
            )
        expected = set(base_fields) - without
        if not optional <= expected:
            problems.append(
                f'optional names fields outside the subset {sorted(optional - expected)!r}'
            )
        if missing := expected - set(fields):
            problems.append(f'missing fields {sorted(missing)!r}')
        if extra := set(fields) - expected:
            problems.append(f'unexpected fields {sorted(extra)!r}')

        for name in sorted(expected & set(fields)):
            field, ref = fields[name], base_fields[name]
            if name in optional:
                if field.default is not None or set(get_args(field.type)) != {
                    ref.type,
                    type(None),
                }:
                    problems.append(
                        f'{name!r} is not Optional[{ref.type!r}] with default None'
                    )
            elif field.type != ref.type:
                problems.append(
                    f'{name!r} type {field.type!r} differs from {ref.type!r}'
                )
            elif field.default != ref.default:
                problems.append(
                    f'{name!r} default {field.default!r} differs from {ref.default!r}'
                )

        if problems:
            raise TypeError(f'{label}: ' + '; '.join(problems))

        _spec_subsets[cls] = SpecSubset(base, without, optional)
        return cls

    return decorate


def spec_subset(cls: type[msgspec.Struct]) -> SpecSubset | None:
    """return the `SpecSubset` that `subset_of` recorded for `cls`, or None."""
    return _spec_subsets.get(cls)


def narrow_analysis_group(group: _G, names: Iterable[str]) -> _G:
    """return a copy of `group` with only the measurements in `names` enabled.

    Args:
        group: the analysis group to narrow, with ``omit_defaults=True``
        names: the field names to keep; each must be an enabled field of `group`

    Returns:
        an instance of ``type(group)`` with the kept fields at the values of `group`
        and every other field at the default None

    Raises:
        KeyError: if a name in `names` is not an enabled field of `group`
    """
    enabled = group.to_dict()
    missing = [name for name in names if name not in enabled]
    if missing:
        raise KeyError(f'{missing!r} are not enabled fields of {type(group).__name__}')
    kept = {name: enabled[name] for name in names}
    return type(group).from_dict(kept)


@util.lru_cache(4096)
def convert_spec_cached(spec_cls: type[_T], spec: Any) -> _T:
    """project `spec` onto the fields declared by `spec_cls`.

    Results are cached in a process-global `lru_cache` of 4096 entries.
    `clear_caches` empties the cache.

    Returns:
        an instance of `spec_cls` with the matching fields of `spec`, or `spec`
        itself when ``type(spec)`` is `spec_cls`

    Raises:
        msgspec.ValidationError: when `spec` lacks a required field of `spec_cls` or
            a field value does not convert to the annotated type
    """
    return convert_spec(spec, type=spec_cls)


def to_analysis_capture(capture: structs.Capture) -> structs.AnalysisCapture:
    """project a capture onto the fields of `AnalysisCapture`.

    Returns:
        an `AnalysisCapture` with the matching fields of `capture`, from the cache
        of `convert_spec_cached`, or `capture` itself when ``type(capture)`` is
        `AnalysisCapture`
    """
    from . import structs

    return convert_spec_cached(structs.AnalysisCapture, capture)


@overload
def lru_cache_on_converted(
    spec_type: type[msgspec.Struct], /, *, maxsize: int | None = 128
) -> Callable[
    [Callable[Concatenate[Any, _P], _R]], LRUWrapped[Concatenate[Any, _P], _R]
]:
    pass


@overload
def lru_cache_on_converted(
    capture_type: type[msgspec.Struct],
    spec_type: type[msgspec.Struct],
    /,
    *,
    maxsize: int | None = 128,
) -> Callable[
    [Callable[Concatenate[Any, Any, _P], _R]],
    LRUWrapped[Concatenate[Any, Any, _P], _R],
]:
    pass


def lru_cache_on_converted(
    *spec_types: type[msgspec.Struct], maxsize: int | None = 128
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


def _unwrap_type_info(type_: mi.Type) -> tuple[dict[str, Any], list[mi.Type]]:
    """strip the `Metadata` and ``Optional`` wrappers of `type_`.

    Returns:
        the ``extra`` dict of the outermost `Metadata`, or an empty dict, and the
        list of member types under the wrappers without ``None`` and variadic tuple
        members
    """
    attrs: dict[str, Any] | None = None
    types = [type_]

    while len(types) == 1:
        inner = types[0]
        if isinstance(inner, mi.Metadata):
            if attrs is None:
                attrs = inner.extra or {}
            types = [inner.type]
        elif isinstance(inner, mi.UnionType):
            skip = (mi.NoneType, mi.VarTupleType)
            types = [t for t in inner.types if not isinstance(t, skip)]
        else:
            break

    return attrs or {}, types


@util.lru_cache()
def get_capture_type_attrs(capture_cls: type[msgspec.Struct]) -> dict[str, Any]:
    """return the `Meta` attrs (`standard_name`, `units`) of each field in `capture_cls`.

    A key set by several `Meta` wrappers of one field takes the value of the
    outermost wrapper. The returned dict is cached and shared between calls.
    Callers must not mutate the dict.
    """
    attrs: dict[str, Any] = {}
    for name, hint in get_capture_field_types(capture_cls).items():
        field_attrs: dict[str, Any] = {}
        for meta in reversed(resolve_hint(hint).metas):
            field_attrs.update(meta.extra or {})
        attrs[name] = field_attrs
    return attrs


@util.lru_cache()
def get_capture_field_types(capture_cls: type[msgspec.Struct]) -> dict[str, Any]:
    """return the annotated type of each field in `capture_cls`, keyed by field name.

    The returned dict is cached and shared between calls. Callers must not mutate
    the dict.
    """
    return {field.name: field.type for field in msgspec.structs.fields(capture_cls)}


@util.lru_cache()
def _enc_hook(obj) -> Any:
    if isinstance(obj, frozendict):
        return obj._dict
    elif isinstance(obj, fractions.Fraction):
        return str(obj)
    elif hasattr(obj, '__float__'):
        return float(obj)
    else:
        return obj


@util.lru_cache()
def _enc_hook_no_tuple_keys(obj: Any) -> Any:
    """encode `obj` like `_enc_hook`, with tuple dict keys rendered as JSON arrays"""

    out = _enc_hook(obj)
    if isinstance(out, dict) and any(isinstance(k, tuple) for k in out):
        out = {
            msgspec.json.encode(list(k)).decode() if isinstance(k, tuple) else k: v
            for k, v in out.items()
        }
    return out


def _dec_hook(type_, obj):
    schema_cls = get_origin(type_) or type_

    if issubclass(schema_cls, (int, float)) and hasattr(obj, '__float__'):
        return float(obj)
    elif issubclass(schema_cls, fractions.Fraction):
        if isinstance(obj, float):
            # a YAML/JSON float is the author's decimal (.001), not its binary expansion
            return fractions.Fraction(obj).limit_denominator(10**10)
        return fractions.Fraction(obj)
    else:
        return obj


def _schema_hook(cls):
    if issubclass(cls, fractions.Fraction):
        return {'type': ['string', 'number']}
    elif issubclass(cls, frozendict):
        return {'type': 'object'}
    else:
        raise TypeError(f'no schema handler available for type {cls!r}')


def json_schema(cls: type[msgspec.Struct]) -> dict:
    return msgspec.json.schema(cls, schema_hook=_schema_hook)


@overload
def freeze(obj: dict[_K, _V], max_depth: int | None = None) -> frozendict[_K, _V]:
    pass


@overload
def freeze(
    obj: tuple[_V, ...] | list[_V], max_depth: int | None = None
) -> tuple[_V, ...]:
    pass


@overload
def freeze(obj: _T, max_depth: int | None = None) -> _T:
    pass


def freeze(
    obj: Mapping[_K, _V] | tuple[_V, ...] | list[_V] | _T,
    max_depth: int | None = None,
) -> frozendict[_K, _V] | tuple[_V, ...] | _T:
    """convert each list and dict in `obj`, including `obj`, to a tuple or `frozendict`.

    Args:
        max_depth: the number of nesting levels converted, or None for every level
    """
    if isinstance(obj, (list, tuple)):
        nd = None if max_depth is None else max_depth - 1
        if nd is None or nd > 0:
            ret = tuple([freeze(v, nd) for v in obj])
            return ret
        else:
            return tuple(obj)
    elif isinstance(obj, (dict, frozendict)):
        nd = None if max_depth is None else max_depth - 1
        if nd is None or nd > 0:
            mapping = {k: freeze(v, nd) for k, v in obj.items()}
            return frozendict(mapping)
        else:
            return frozendict(obj)
    else:
        return cast('_T', obj)


@overload
def unfreeze(obj: Mapping[_K, _V], max_depth: int | None = None) -> dict[_K, _V]:
    pass


@overload
def unfreeze(obj: tuple[_V, ...] | list[_V], max_depth: int | None = None) -> list[_V]:
    pass


@overload
def unfreeze(obj: _V, max_depth: int | None = None) -> _V:
    pass


def unfreeze(
    obj: Mapping[_K, _V] | tuple[_V, ...] | list[_V] | _V,
    max_depth: int | None = None,
) -> dict[_K, _V] | list[_V] | _V:
    """convert the tuple and `frozendict` values of `obj` to list and dict.

    Args:
        max_depth: the number of nesting levels converted, or None for every level

    Returns:
        a dict for a mapping, a list for a tuple or list, or `obj` unchanged
    """
    if isinstance(obj, (list, tuple)):
        nd = None if max_depth is None else max_depth - 1
        if nd is None or nd > 0:
            ret = [unfreeze(v, nd) for v in obj]
            return ret
        else:
            return list(obj)

    if isinstance(obj, (dict, frozendict)):
        nd = None if max_depth is None else max_depth - 1
        if nd is None or nd > 0:
            ret = {k: unfreeze(v, nd) for k, v in obj.items()}
            return ret
        else:
            return dict(obj)
    else:
        return cast('_V', obj)


def convert_dict(obj: Any, type: type[_T]) -> _T:
    return msgspec.convert(obj, type=type, strict=False, dec_hook=_dec_hook)


def convert_spec(other: Any, type: type[_T]) -> _T:
    return msgspec.convert(
        other, type=type, strict=False, from_attributes=True, dec_hook=_dec_hook
    )


def _inspect_container_depth(type_: msgspec.inspect.Type) -> int:
    """return the greatest depth of nested container types in `type_`.

    Returns:
        the count of nested dict, list, and tuple levels in `type_`, 0 for a type
        with no such level
    """
    from msgspec import inspect as mi

    if not isinstance(type_, mi.Type):
        type_ = mi.type_info(type_)

    if isinstance(type_, mi.DictType):
        return 1 + _inspect_container_depth(type_.value_type)
    elif isinstance(type_, mi.TupleType):
        return 1 + max(_inspect_container_depth(t) for t in type_.item_types)
    elif isinstance(type_, (mi.ListType, mi.VarTupleType)):
        return 1 + _inspect_container_depth(type_.item_type)
    elif isinstance(type_, mi.Metadata):
        return _inspect_container_depth(type_.type)
    elif isinstance(type_, mi.UnionType):
        return max(_inspect_container_depth(t) for t in type_.types)
    else:
        return 0


@functools.cache
def inspect_freeze_depths(spec_cls: type[msgspec.Struct]) -> dict[str, int]:
    """return the container nesting depth of each container field of `spec_cls`.

    Returns:
        the depth of nested dict, list, and tuple types in the field
        annotation, keyed by field name; a field with depth 0 has no key
    """

    fields = msgspec.structs.fields(spec_cls)
    depths = {}
    for field in fields:
        n = _inspect_container_depth(field.type)
        if n > 0:
            depths[field.name] = n
    return depths


# %% msgspec field type introspection
def infer_coord_info(
    type_: msgspec.inspect.Type, allow_timestamps=True
) -> tuple[dict, Any]:
    """return the `Meta` attrs and a default coordinate value for a msgspec field type.

    The attrs are the ``extra`` dict of the outermost `Meta` wrapper of the type,
    or an empty dict for a type without a `Meta` wrapper. The value is
    determined by the type under the `Meta` and ``Optional`` wrappers, in 3 cases:

    - a float, bool, int, str, or dict type: 0.0, False, 0, ``''``, or ``{}``
    - a `Literal` type: the Python type of the first value of the `Literal`
    - a custom type: the value selected by `allow_timestamps`

    Args:
        type_: the field type, as an annotation or as the `msgspec.inspect.Type` of
            the annotation
        allow_timestamps: True selects ``pandas.Timestamp(0)`` as the value for a
            custom type; False selects an instance of the custom type, constructed
            without arguments

    Returns:
        an ``(attrs, value)`` tuple of the attrs dict and the default value

    Raises:
        TypeError: if the type is a union with a member count other than 1 after None
            and variable-length tuples are removed, if `allow_timestamps` is False
            and the custom type cannot be constructed without arguments, or if the
            type is not a float, bool, int, str, dict, `Literal`, or custom type
    """
    if allow_timestamps or TYPE_CHECKING:
        # don't force pandas imports, for lazy import support
        from pandas import Timestamp
    else:
        Timestamp = None

    BUILTINS: dict[type[mi.Type], Any] = {
        mi.FloatType: 0.0,
        mi.BoolType: False,
        mi.IntType: 0,
        mi.StrType: '',
        mi.DictType: {},
    }

    if isinstance(type_, mi.Type):
        type_key = type_
    else:
        type_key = mi.type_info(type_)

    if isinstance(type_key, tuple(BUILTINS.keys())):
        # a subclass of a builtin type would match its base here
        return {}, BUILTINS[type(type_key)]
    elif isinstance(type_key, mi.CustomType):
        if Timestamp is not None:
            return {}, Timestamp(0)
        else:
            try:
                return {}, type_key.cls()
            except Exception as ex:
                name = type_key.cls.__qualname__
                raise TypeError(f'failed to make default for type {name!r}') from ex
    elif isinstance(type_key, mi.LiteralType):
        return {}, type(type_key.values[0])
    elif isinstance(type_key, (mi.Metadata, mi.UnionType)):
        attrs, types = _unwrap_type_info(type_key)
        if len(types) == 1:
            return attrs, infer_coord_info(types[0], allow_timestamps)[1]
        else:
            names = tuple(type(t).__qualname__ for t in types)
            raise TypeError(
                f'cannot determine xarray type for union of msgspec types {names!r}'
            )
    else:
        raise TypeError(f'unsupported msgspec field type {type_key!r}')
