"""evaluate xarray datasets from sensor (meta)data and calibrations"""

from __future__ import annotations as __

import warnings
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import msgspec

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib import register as sa_register
from striqt.analysis.lib.util import xr

from ... import specs
from . import corrections, datasets

if TYPE_CHECKING:
    from collections.abc import Generator

    from .datasets import DelayedDataset


SOURCE_ID_NAME = 'source_id'


@overload
def get_trigger_from_spec(
    setup: specs.Source,
    analysis: None = None,
    capture: specs.SensorCapture | None = None,
) -> None: ...


@overload
def get_trigger_from_spec(
    setup: specs.Source,
    analysis: specs.AnalysisGroup,
    capture: specs.SensorCapture | None = None,
) -> sa.Trigger: ...


@sa.util.lru_cache()
def get_trigger_from_spec(
    setup: specs.Source,
    analysis: specs.AnalysisGroup | None = None,
    capture: specs.SensorCapture | None = None,
) -> sa.Trigger | None:
    """return the signal trigger of `setup`, or None when `setup` sets none.

    A measurement name in ``setup.signal_trigger`` selects the spec of that
    measurement in `analysis`. An analysis group in ``setup.signal_trigger`` selects
    the 1 measurement spec in that group, with the acquisition fields set by
    `specs.sequencing.bind_acquisition_fields` when `capture` is not None.

    Args:
        analysis: the analysis evaluated on the capture; None is valid only without
            a measurement name in ``setup.signal_trigger``
        capture: the capture to align, or None to leave the acquisition fields of
            an analysis group in ``setup.signal_trigger`` unset

    Raises:
        ValueError: if ``setup.signal_trigger`` names a measurement and `analysis`
            is None or does not enable that measurement, or if an analysis group in
            ``setup.signal_trigger`` does not hold exactly 1 measurement spec
    """
    name = _get_signal_trigger_name(setup)
    if name is None:
        return None

    if isinstance(setup.signal_trigger, specs.AnalysisGroup):
        analysis = setup.signal_trigger
        if capture is not None:
            analysis = specs.sequencing.bind_acquisition_fields(
                analysis, capture, setup
            )

    if analysis is None:
        meas_name = sa_register.get_signal_trigger_measurement_name(name)
        raise ValueError(
            f'signal_trigger {meas_name!r} requires an analysis specification for {setup.signal_trigger!r}'
        )
    elif isinstance(analysis, specs.AnalysisGroup):
        return sa.Trigger.from_spec(name, analysis)
    elif isinstance(analysis, sa.specs.Analysis):
        return sa.Trigger(setup.signal_trigger, analysis)


@sa.util.lru_cache()
def _get_signal_trigger_name(setup: specs.Source) -> str | None:
    if isinstance(setup.signal_trigger, specs.AnalysisGroup):
        analysis = setup.signal_trigger
        meas = {
            name: meas for name, meas in analysis.to_dict().items() if meas is not None
        }
        if len(meas) != 1:
            raise ValueError(
                'specify exactly one trigger for an explicit signal_trigger'
            )
        return next(iter(meas.keys()))
    elif isinstance(setup.signal_trigger, str):
        return setup.signal_trigger
    else:
        return None


@overload
def analyze(
    iq: specs.AcquiredIQ,
    options: datasets.EvaluationOptions[Literal[True]],
) -> xr.Dataset: ...


@overload
def analyze(
    iq: specs.AcquiredIQ,
    options: datasets.EvaluationOptions[Literal['delayed']],
) -> datasets.DelayedDataset: ...


@overload
def analyze(
    iq: specs.AcquiredIQ,
    options: datasets.EvaluationOptions[Literal[False]],
) -> dict[str, sa.dataarrays.DelayedDataArray]: ...


@sa.util.stage('analyze')
def analyze(
    iq: specs.AcquiredIQ,
    options: datasets.EvaluationOptions,
) -> dict[str, sa.dataarrays.DelayedDataArray] | xr.Dataset | datasets.DelayedDataset:
    """run the analysis of ``options.sweep_spec`` on `iq`.

    The adjusted analysis is the return value of `specs.sequencing.bind_analysis`
    for ``options.sweep_spec.analysis``, `iq.capture`, and `iq.source_spec`.
    ``iq.source_spec.signal_trigger`` selects the signal trigger. A measurement name in `signal_trigger` selects the spec of that
    measurement in the adjusted analysis, and an analysis group in `signal_trigger`
    selects the 1 measurement spec in that group. When set,
    ``options.select_analysis`` receives the capture and the adjusted analysis and
    returns the analysis to evaluate. The signal trigger aligns the input of each
    measurement for which `MeasurementHooks.prefer_aligned` is True, whether or not
    the returned analysis enables the trigger measurement.

    `iq.x` is overwritten during resampling unless
    ``options.sweep_spec.options.reuse_iq`` is set. cupy arrays in `iq.extra_data`
    are replaced in place by numpy copies. ``options.cache_callback`` is called
    after each call to a cached function that is not served from the cache.

    The type of the return value is selected by ``options.as_xarray``:

    - False selects a dict of `DelayedDataArray` keyed by measurement name;
    - ``'delayed'`` selects a `DelayedDataset`;
    - True selects an `xr.Dataset`.

    The `DelayedDataset` and the `xr.Dataset` have the capture fields and the
    acquisition info as coordinates, and the entries of `iq.extra_data` as variables.

    Returns:
        a dict of `DelayedDataArray` keyed by measurement name, a `DelayedDataset`,
        or an `xr.Dataset`

    Raises:
        TypeError: if `iq.capture` is not a `SensorCapture`, or if `select_analysis`
            returns an object that is not an instance of the type of the adjusted
            analysis
        ValueError: if ``iq.source_spec.signal_trigger`` names a measurement that is
            not enabled in the adjusted analysis, or is an analysis group that does
            not hold exactly 1 measurement spec
    """

    if isinstance(iq.capture, specs.SensorCapture):
        capture = iq.capture
    else:
        raise TypeError('iq.capture must be a SensorCapture')

    analysis = specs.sequencing.bind_analysis(
        options.sweep_spec.analysis, capture, iq.source_spec
    )

    trigger = get_trigger_from_spec(iq.source_spec, analysis, capture)
    overwrite_x = not options.sweep_spec.options.reuse_iq

    if options.select_analysis is not None:
        selected = options.select_analysis(capture, analysis)
        if not isinstance(selected, type(analysis)):
            raise TypeError(
                f'select_analysis returned {type(selected).__name__}, not '
                f'{type(analysis).__name__}'
            )
        analysis = selected

    with sa_register.cache_context(capture, options.cache_callback):
        iq = corrections.attach_corrections(
            iq, signal_trigger=trigger, overwrite_x=overwrite_x
        )
        opts = msgspec.structs.replace(options, as_xarray='delayed')
        opts = cast(sa.EvaluationOptions[Literal['delayed']], opts)
        da_delayed = sa.analyze_by_spec(iq, analysis, capture, opts)

    if iq.source_spec.array_backend == 'cupy':
        for name, value in list(iq.extra_data.items()):
            if sw.is_cupy_array(value):
                iq.extra_data[name] = value.get()

    if not options.as_xarray:
        return da_delayed

    assert isinstance(iq.capture, specs.SensorCapture)

    ds_delayed = datasets.DelayedDataset(
        delayed=da_delayed,
        capture=iq.capture,
        config=options,
        extra_coords=iq.info,
        extra_data=iq.extra_data,
        pending_extra_data=iq.pending_extra_data,
    )

    if options.as_xarray == 'delayed':
        return ds_delayed
    else:
        return datasets.from_delayed(ds_delayed)


def prepare_compute(
    spec: specs.Sweep[Any, Any, Any, Any], skip_warmup: bool = False
) -> Generator[xr.Dataset | DelayedDataset | None]:
    """yield the results of the warmup sweep of `spec`.

    The cupy imports and configuration run before the first yield when
    ``spec.source.array_backend`` is ``'cupy'``. A `RuntimeWarning` matching
    ``Mean of empty slice`` is filtered process-wide.

    Args:
        skip_warmup: True selects no warmup sweep

    Yields:
        None once when `skip_warmup` is set or `warmup_sweep_for` returns None.
        Otherwise each yield of a `SweepRunner` over the warmup sweep with
        `always_yield` set, and nothing when the warmup sweep has no captures.
    """
    warnings.filterwarnings(
        'ignore',
        category=RuntimeWarning,
        message='Mean of empty slice.*',
    )

    from ..actions import sweep as sweep_action, warmup

    if skip_warmup:
        warm = None
    else:
        warm = warmup.warmup_sweep_for(spec)

    if warm is None:
        yield from (None,)
        return

    if len(warm.captures) == 0:
        return

    warm_runner = sweep_action.SweepRunner(warm)
    res = warmup.open_warmup_resources(warm_runner)

    with res['source']:
        yield from warm_runner.iterate(res, always_yield=True)
