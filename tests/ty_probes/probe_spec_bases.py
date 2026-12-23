"""a spec class with 2 bases that declare fields exposes the fields of both"""

from __future__ import annotations

from typing_extensions import assert_type

import striqt.analysis as sa


class Grid(sa.specs.SpecBase):
    frequency_resolution: float


class Taper(sa.specs.SpecBase):
    window: str = 'hann'
    trim: bool = True


class Spectrum(Taper, Grid):
    pass


def probe() -> None:
    spec = Spectrum(frequency_resolution=15e3, window='hann')
    assert_type(spec.frequency_resolution, float)
    assert_type(spec.window, str)
    assert_type(spec.trim, bool)
    taper: Taper = spec
    grid: Grid = spec
    assert_type(taper.window, str)
    assert_type(grid.frequency_resolution, float)
    Spectrum(frequency_resolution=15e3, bogus=1)  # ty: ignore[unknown-argument]
    Spectrum(window='hann')  # ty: ignore[missing-argument]
