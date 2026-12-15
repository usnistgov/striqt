"""a spec field annotated `frozendict` is a read-only mapping that accepts a dict"""

from __future__ import annotations

from typing import Any

from pydantic import Field
from typing_extensions import assert_type

import striqt.analysis as sa
from striqt.analysis.specs import frozendict


class Selection(sa.specs.SpecBase):
    select: frozendict[str, Any] = Field(default_factory=frozendict)


def probe() -> None:
    spec = Selection(select={'port': 0})
    assert_type(spec.select, frozendict[str, Any])
    assert_type(spec.select['port'], Any)
    Selection(select=frozendict(port=0))
    spec.select['port'] = 1  # ty: ignore[invalid-assignment]
