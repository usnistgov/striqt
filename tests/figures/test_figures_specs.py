"""striqt.figures.specs: validation of the plot option specs"""

from __future__ import annotations

import pytest
from conftest import error_locs

import striqt.analysis as sa
import striqt.figures as sf

# %% DataOptions


def test_data_options_evaluates_each_select_string_as_a_literal():
    opts = sf.specs.DataOptions(
        sweep_index=0, select={'port': '0', 'gain': '[1, 2]', 'frequency': 3.5}
    )

    assert dict(opts.select) == {'port': 0, 'gain': (1, 2), 'frequency': 3.5}
    hash(opts)
    assert sf.specs.DataOptions.from_dict(opts.to_dict()) == opts


def test_data_options_rejects_a_select_that_is_not_a_mapping():
    with pytest.raises(sa.specs.ValidationError) as excinfo:
        sf.specs.DataOptions(sweep_index=0, select=3)

    assert error_locs(excinfo) == [('select',)]
