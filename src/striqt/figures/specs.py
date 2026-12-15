from __future__ import annotations as __

from collections.abc import Mapping
from typing import Any

from pydantic import field_validator, model_validator
from typing_extensions import Self

import striqt.analysis as sa
import striqt.sensor as ss


class SharedPlotOptions(ss.specs.SharedPlotOptions):
    @model_validator(mode='after')
    def _validate_shared_plot_options(self) -> Self:
        from .util import get_format_fields

        if self.row is not None:
            assert self.row != self.col
            assert self.row not in get_format_fields(self.filename_fmt)
            assert self.row not in get_format_fields(self.suptitle_fmt)
            assert self.row not in get_format_fields(self.col_label_format)
            assert self.row_label_format is not None
            assert self.col not in get_format_fields(self.row_label_format)
            if self.col_wrap is not None:
                raise sa.specs.ValidationError(
                    'col_wrap must be None if row is specified'
                )

        assert self.col not in get_format_fields(self.filename_fmt)
        assert self.col not in get_format_fields(self.suptitle_fmt)
        assert self.col
        return self


class DataOptions(ss.specs.DataOptions):
    @field_validator('select', mode='before')
    @classmethod
    def _evaluate_select(cls, select: Any) -> Any:
        from .util import literal_eval

        if not isinstance(select, Mapping):
            return select
        return {
            k: literal_eval(v) if isinstance(v, str) else v for k, v in select.items()
        }


class PlotOptions(ss.specs.PlotOptions):
    data: DataOptions
    plotter: SharedPlotOptions

    @model_validator(mode='after')
    def _validate_plot_options(self) -> Self:
        import inspect

        from .data_vars import data_var_plotters

        plotters = data_var_plotters()
        for name, kwargs in self.variables.items():
            if name not in plotters:
                raise KeyError(
                    f'not such plot func {name!r}. must be one of {list(plotters)!r}'
                )
            sig = inspect.signature(plotters[name])
            try:
                sig.bind(None, None, **kwargs)
            except Exception as ex:
                ex.args = (f'.variables[{name!r}]: function ' + ex.args[0],) + ex.args[
                    1:
                ]
                raise

        for n in self.data.groupby_dims:
            if n in (self.plotter.row, self.plotter.col):
                raise sa.specs.ValidationError(
                    'data.groupby_dims overlaps with plotter.row or plotter.col'
                )
        return self
