"""registry of the action runner for each action spec type.

A bound spec class subclasses the action spec type of the binding. A runner registered
for the action spec type runs every bound spec of that type.
"""

from __future__ import annotations as __

from typing import TYPE_CHECKING, Any, Callable, cast

from ... import specs
from ..typing import TR

if TYPE_CHECKING:
    from .core import ActionRunner


class ActionRegistry(dict['type[specs.ActionSpec]', 'type[ActionRunner]']):
    """map from an action spec type to the runner implementation for the type."""

    def runner(
        self, spec_type: type[specs.ActionSpec[Any, Any, Any]]
    ) -> Callable[[type[TR]], type[TR]]:
        """return a decorator that registers a class as the runner of `spec_type`.

        The decorator returns the class unchanged.

        Raises:
            TypeError: on decoration, if a runner is already registered for `spec_type`
        """

        def wrapper(cls: type[TR]) -> type[TR]:
            if spec_type in self:
                raise TypeError(
                    f'an action runner is already registered for {spec_type!r}'
                )
            self[spec_type] = cls
            return cls

        return wrapper

    def lookup(
        self, spec: specs.ActionSpec | type[specs.ActionSpec]
    ) -> type[ActionRunner[Any, Any, Any, Any, Any, Any, Any]]:
        """return the runner of the first registered class in the MRO of the spec type.

        Args:
            spec: an action spec instance or an action spec type

        Raises:
            TypeError: if no class in the MRO of the spec type is registered
        """
        spec_type = spec if isinstance(spec, type) else type(spec)
        for cls in spec_type.__mro__:
            if cls in self:
                return self[cast('type[specs.ActionSpec]', cls)]
        raise TypeError(f'no action runner is registered for {spec_type!r}')


registry = ActionRegistry()


def runner_for(
    spec: specs.ActionSpec[Any, Any, Any],
) -> ActionRunner[Any, Any, Any, Any, Any, Any, Any]:
    """return an instance of the runner class registered for the first registered class in the MRO of ``type(spec)``.

    Raises:
        TypeError: if no class in the MRO of the type of `spec` is registered
    """
    return registry.lookup(spec)(spec)
