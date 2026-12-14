"""a class statement under TYPE_CHECKING exposes the fields of a composed struct"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
from typing_extensions import assert_type

from striqt.analysis.specs import helpers


class Grid(msgspec.Struct, frozen=True, kw_only=True):
    frequency_resolution: float


class Taper(msgspec.Struct, frozen=True, kw_only=True):
    window: str
    trim_stopband: bool = True


if TYPE_CHECKING:

    class _Fields(Grid, Taper, frozen=True, kw_only=True): ...

else:
    _Fields = helpers.compose(Grid, Taper)


class Spectrum(_Fields, frozen=True, kw_only=True):
    time_aperture: Optional[float] = None


def probe() -> None:
    spec = Spectrum(frequency_resolution=15e3, window='hann')
    assert_type(spec.frequency_resolution, float)
    assert_type(spec.window, str)
    assert_type(spec.trim_stopband, bool)
    assert_type(spec.time_aperture, Optional[float])
    assert_type(helpers.compose(Grid, Taper), type[Grid])

    Spectrum(frequency_resolution=15e3)  # ty: ignore[missing-argument]
    Spectrum(frequency_resolution=15e3, window=1)  # ty: ignore[invalid-argument-type]
    Spectrum(frequency_resolution=15e3, window='hann', bogus=1)  # ty: ignore[unknown-argument]
    Spectrum(15e3, 'hann')  # ty: ignore[too-many-positional-arguments, missing-argument]
