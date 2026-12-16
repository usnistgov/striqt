"""striqt.analysis.specs.types: the semantic field type aliases"""

from __future__ import annotations

from typing import Any, Optional, Union

import pytest
from pydantic.fields import FieldInfo

import striqt.sensor as ss
from striqt.analysis.specs.doc import parse_type_and_meta
from striqt.analysis.specs.types import PerPort, is_per_port

T = ss.specs.types

# %% PerPort


@pytest.mark.parametrize(
    'hint, expected',
    [
        (PerPort[float], True),
        (T.CenterFrequency, True),
        (Optional[PerPort[str]], True),
        (T.GainScalar, False),
        (Union[float, tuple[float, ...]], False),
    ],
    ids=['bare', 'annotated', 'optional', 'annotated_scalar', 'unmarked_union'],
)
def test_is_per_port_reads_the_marker_through_annotated_and_optional(
    hint: Any, expected: bool
) -> None:
    assert is_per_port(hint) is expected


def test_parse_type_and_meta_keeps_the_meta_and_drops_the_marker():
    clean, metas = parse_type_and_meta(T.Gain)
    assert clean == Union[float, tuple[float, ...]]
    assert all(isinstance(m, FieldInfo) for m in metas)
    assert metas[0].description == 'Gain setting for each channel'


@pytest.mark.parametrize(
    'kws',
    [
        {'port': 0, 'center_frequency': 1e9, 'gain': -10.0},
        {'port': (0, 1), 'center_frequency': 1e9, 'gain': (0.0, 5.0)},
    ],
    ids=['scalars', 'mixed'],
)
def test_per_port_fields_decode_scalars_and_tuples(kws: dict[str, Any]) -> None:
    capture = ss.specs.SoapyCapture(**kws)
    assert (capture.port, capture.center_frequency, capture.gain) == tuple(kws.values())
