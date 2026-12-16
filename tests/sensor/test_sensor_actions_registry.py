"""test the registration and the MRO lookup of `ActionRegistry`.

Each test of `runner` and `lookup` builds a private `ActionRegistry`. The last cell
reads the global registry.
"""

from __future__ import annotations

from typing import Callable

import pytest
from sweep_strategies import (
    SOURCE,
    CalSweepCls,
    SweepCls,
    make_calibration_sweep,
    make_cellular_sweep,
    make_sweep,
)
from synthetic_sources import cupy_sweep, scale_only

import striqt.sensor as ss
from striqt.sensor.lib import actions
from striqt.sensor.lib.actions.registry import ActionRegistry


class RunnerA:
    pass


class RunnerB:
    pass


class UnboundSweep(ss.specs.Sweep):
    """a `Sweep` subclass from which no binding is derived"""


# %% ActionRegistry.runner


def test_runner_registers_and_returns_the_class_unchanged():
    reg = ActionRegistry()
    assert reg.runner(spec_type=ss.specs.Sweep)(RunnerA) is RunnerA
    assert reg == {ss.specs.Sweep: RunnerA}


def test_duplicate_registration_raises():
    reg = ActionRegistry()
    reg.runner(spec_type=UnboundSweep)(RunnerA)
    with pytest.raises(TypeError):
        reg.runner(spec_type=UnboundSweep)(RunnerB)
    assert reg[UnboundSweep] is RunnerA


# %% ActionRegistry.lookup


@pytest.mark.parametrize(
    'spec',
    [SweepCls, make_sweep()],
    ids=['type', 'instance'],
)
def test_lookup_by_exact_type(spec):
    reg = ActionRegistry()
    reg.runner(spec_type=SweepCls)(RunnerA)
    assert reg.lookup(spec) is RunnerA


def test_lookup_returns_the_nearest_registered_base():
    reg = ActionRegistry()
    reg.runner(spec_type=ss.specs.Sweep)(RunnerA)
    reg.runner(spec_type=ss.specs.ManualYFactorCalibration)(RunnerB)
    assert reg.lookup(SweepCls) is RunnerA
    assert reg.lookup(CalSweepCls) is RunnerB


def test_lookup_of_an_unregistered_type_raises():
    reg = ActionRegistry()
    reg.runner(spec_type=ss.specs.ManualYFactorCalibration)(RunnerB)
    with pytest.raises(TypeError):
        reg.lookup(UnboundSweep)


# %% the global registry

REGISTERED_RUNNERS: dict[str, tuple[Callable[[], ss.specs.ActionSpec], type]] = {
    'sweep': (make_sweep, actions.SweepRunner),
    'calibration': (make_calibration_sweep, actions.ManualYFactorRunner),
    'cellular': (make_cellular_sweep, actions.Cellular5GNRSweepRunner),
    'warmup': (
        lambda: actions.warmup.derive_warmup_sweep(cupy_sweep((scale_only(),))),
        actions.SweepRunner,
    ),
}


@pytest.mark.parametrize('case', list(REGISTERED_RUNNERS), ids=list(REGISTERED_RUNNERS))
def test_each_bound_action_spec_has_its_runner(case: str) -> None:
    make_spec, runner_cls = REGISTERED_RUNNERS[case]
    assert actions.registry.lookup(make_spec()) is runner_cls


# %% runner_for


@pytest.mark.parametrize('case', list(REGISTERED_RUNNERS), ids=list(REGISTERED_RUNNERS))
def test_runner_for_constructs_the_registered_runner_from_the_spec(case: str) -> None:
    make_spec, runner_cls = REGISTERED_RUNNERS[case]
    spec = make_spec()
    runner = actions.runner_for(spec)
    assert type(runner) is runner_cls
    assert runner.spec is spec


def test_runner_for_an_unregistered_type_raises() -> None:
    with pytest.raises(TypeError):
        actions.runner_for(ss.specs.ActionSpec(source=SOURCE))
