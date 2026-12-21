"""strategies and factories for the sweep and capture spec tests."""

from __future__ import annotations

import dataclasses
import functools
from typing import Any, ClassVar, Optional

import numpy as np
import pydantic
import xarray as xr
from hypothesis import strategies as st
from soapy_factories import MCR, soapy_capture

import striqt.analysis as sa
import striqt.sensor as ss

SOURCE = ss.specs.FunctionSource(master_clock_rate=MCR, num_rx_ports=2)


class FunctionSourceRated(ss.specs.FunctionSource):
    tweaks = ss.specs.FunctionSource.tweaks.replace(
        dynamic_range=40, dynamic_range_bandwidth=15.36e6
    )


# `SOURCE` with a declared dynamic range of 40 dB in 15.36 MHz
SOURCE_RATED = FunctionSourceRated(master_clock_rate=MCR, num_rx_ports=2)


class RecordingSource(ss.specs.FunctionSource):
    calls: ClassVar[list] = []

    def check_sweep(self, sweep, info=None) -> None:
        type(self).calls.append((sweep, info))


RECORDING_SOURCE = RecordingSource(master_clock_rate=MCR, num_rx_ports=2)
CaptureCls = ss.bindings.single_tone.schema.capture
SweepCls = ss.bindings.single_tone.implementation.action_cls

LO_SHIFTS = ('left', 'right', 'none')
LIST_LOOP_FIELDS = ('frequency_offset', 'snr', 'lo_shift')
SAMPLE_RATES = (1e6, 2e6, 4e6)


def make_capture_kws(**kws) -> dict:
    return {'port': 0, 'sample_rate': 1e6, 'duration': 1e-3, **kws}


def make_capture(**kws):
    return CaptureCls(**make_capture_kws(**kws))


def make_sweep_kws(captures=(), loops=(), **kws) -> dict:
    return {'source': SOURCE, 'captures': tuple(captures), 'loops': tuple(loops), **kws}


def make_sweep(captures=(), loops=(), **kws):
    return SweepCls(**make_sweep_kws(captures, loops, **kws))


def site_entries(captures=None, ports=None) -> dict:
    """return a `by_source` mapping from the captures and the port descriptions by key."""
    captures, ports = captures or {}, ports or {}
    return {
        key: {
            **({'captures': captures[key]} if key in captures else {}),
            **({'ports': ports[key]} if key in ports else {}),
        }
        for key in dict.fromkeys([*captures, *ports])
    }


def make_deployed_sweep(by_source, loops=(), cls=SweepCls, **kws):
    """return a spec of the class ``ss.specs.deployed(cls)``, with `SOURCE` as the default `source`."""
    kws.setdefault('source', SOURCE)
    return ss.specs.deployed(cls)(by_source=by_source, loops=tuple(loops), **kws)


class QuickAnalyses(sa.specs.AnalysisGroup):
    """an analysis group over 2 of the built-in measurements"""

    spectrogram: Optional[sa.specs.Spectrogram] = None
    channel_power_time_series: Optional[sa.specs.ChannelPowerTimeSeries] = None


def rebound(
    origin: type[ss.lib.controller.Controller],
    name: str,
    *,
    register: bool = False,
    module: str = __name__,
    **schema_changes: Any,
) -> type[ss.lib.controller.Controller]:
    """return a `Controller` subclass bound from `origin.implementation` and
    `origin.schema`, with the `Schema` fields named in `schema_changes` replaced.

    Args:
        origin: the bound controller class from which `implementation` and `schema`
            are read
        name: the ``binding`` tag of the bound spec class
        register: if True, the binding is registered under `name`
        module: the `__module__` of the returned class
        **schema_changes: values of `Schema` fields, keyed by field name
    """
    schema = dataclasses.replace(origin.schema, **schema_changes)
    return ss.bindings.bind_action(
        name, origin.implementation, schema, register=register, module=module
    )


@functools.lru_cache
def quick_binding(action=ss.specs.Sweep) -> type[ss.lib.controller.Controller]:
    """return the `single_tone` sensor bound for `action` over `QuickAnalyses`,
    unregistered."""
    return rebound(
        ss.bindings.single_tone,
        f'quick_{action.__name__}',
        action=action,
        analysis=QuickAnalyses,
    )


class ActionCls(
    ss.specs.ActionSpec[
        ss.specs.FunctionSource, ss.specs.Peripherals, ss.specs.BuiltinAnalyses
    ]
):
    """an action spec over the type of `SOURCE` with no captures block"""


class PlanCls(
    ss.specs.CapturePlan[
        ss.specs.FunctionSource,
        ss.specs.Peripherals,
        CaptureCls,
        ss.specs.BuiltinAnalyses,
    ]
):
    """a capture plan over the single_tone capture class with no analysis or options"""


def make_plan(captures=(), loops=(), **kws):
    return PlanCls(**make_sweep_kws(captures, loops, **kws))


# 1e4 Hz divides the 1e6 sample_rate of make_capture into 100 bins; 3e4 does not
SPG = ss.specs.BundledAnalysis.from_dict({
    'spectrogram': {'window': 'hann', 'frequency_resolution': 1e4}
})


port_scalars = st.integers(min_value=0, max_value=3)
port_tuples = st.lists(port_scalars, min_size=1, max_size=3, unique=True).map(tuple)
port_values = st.one_of(port_scalars, port_tuples)
lo_frequencies = st.floats(min_value=1e6, max_value=1e10)


@st.composite
def ports_and_lo(draw):
    """draw a port tuple and an `external_lo_frequency` value: a tuple of the same
    length, a scalar, or None."""
    port = draw(port_tuples)
    per_port = st.tuples(*[lo_frequencies] * len(port))
    lo = draw(st.one_of(st.none(), lo_frequencies, per_port))
    return port, lo


@st.composite
def capture_kwargs(draw, ports=port_values):
    sample_rate = draw(st.sampled_from(SAMPLE_RATES))
    count = draw(st.integers(min_value=10, max_value=1000))
    return {
        'port': draw(ports),
        'sample_rate': sample_rate,
        # `Capture` rejects a duration that is not a whole number of samples
        'duration': count / sample_rate,
        # finite, since Sweep construction rejects an lo_shift loop over an infinite
        # bandwidth. 0.5 MHz clears the FIR transition band at every SAMPLE_RATES entry
        'analysis_bandwidth': 0.5e6,
        'frequency_offset': draw(st.floats(min_value=0, max_value=1e5)),
        'snr': draw(st.one_of(st.none(), st.floats(min_value=0, max_value=60))),
    }


def capture_tuples(min_size: int = 1, max_size: int = 3):
    return st.lists(capture_kwargs(), min_size=min_size, max_size=max_size).map(
        lambda kws: tuple(make_capture(**k) for k in kws)
    )


def _unique_floats(min_size: int = 0, max_size: int = 4):
    return st.lists(
        st.floats(min_value=0, max_value=1e5),
        min_size=min_size,
        max_size=max_size,
        unique=True,
    )


@st.composite
def list_loop(draw, field: str, min_size: int = 0):
    if field == 'lo_shift':
        lo_shifts = st.sampled_from(LO_SHIFTS)
        values = draw(st.lists(lo_shifts, min_size=min_size, max_size=3, unique=True))
    else:
        values = draw(_unique_floats(min_size))
    return ss.specs.List(field=field, values=tuple(values))


@st.composite
def range_loop(draw, field: str):
    start = draw(st.floats(min_value=0, max_value=1e4))
    step = draw(st.floats(min_value=1.0, max_value=1e3))
    count = draw(st.integers(min_value=1, max_value=4))
    stop = start + (count - 1) * step
    return ss.specs.Range(field=field, start=start, stop=stop, step=step)


@st.composite
def frequency_bin_range_loop(draw, field: str):
    step = draw(st.floats(min_value=1.0, max_value=1e3))
    half = draw(st.integers(min_value=0, max_value=2))
    return ss.specs.FrequencyBinRange(
        field=field, start=-half * step, stop=half * step, step=step
    )


@st.composite
def loop_sets(draw, allow_repeat: bool = True):
    fields = draw(st.lists(st.sampled_from(LIST_LOOP_FIELDS), max_size=3, unique=True))
    loops = []
    for field in fields:
        if field == 'frequency_offset':
            offset_loop = st.one_of(
                list_loop(field), range_loop(field), frequency_bin_range_loop(field)
            )
            loop = draw(offset_loop)
        else:
            loop = draw(list_loop(field))
        loops.append(loop)
    loops = draw(st.permutations(loops))
    if allow_repeat and draw(st.booleans()):
        # a Repeat is only valid as the outermost loop
        count = draw(st.integers(min_value=1, max_value=3))
        loops.insert(0, ss.specs.Repeat(count=count))
    return tuple(loops)


@st.composite
def sweeps(draw, min_captures: int = 1):
    captures = draw(capture_tuples(min_size=min_captures))
    loops = draw(loop_sets())

    if captures:
        first = ss.specs.captures.ensure_tuple(captures[0].port)
        if len(first) > 1:
            captures = tuple(c.replace(port=first) for c in captures)
        else:
            captures = tuple(
                c.replace(port=ss.specs.captures.ensure_tuple(c.port)[0])
                for c in captures
            )

    # a loop point overwrites its field in every capture, so Sweep rejects captures
    # that disagree on a looped field. capture_kwargs draws those fields freely
    looped = {l.field for l in loops if l.field is not None}
    shared = {f: getattr(captures[0], f) for f in looped} if captures else {}
    if shared:
        captures = tuple(c.replace(**shared) for c in captures)

    return make_sweep(captures=captures, loops=loops)


CAL = ss.bindings.air7101b_calibration
CalSweepCls = CAL.implementation.action_cls
CalCaptureCls = CAL.schema.capture
CalSourceCls = CAL.schema.source

PORT_LOOP = ss.specs.List(field='port', values=(0, 1))
GAIN_LOOP = ss.specs.List(field='gain', values=(0, -10))


def make_calibration_capture(**kws):
    kws = {
        'port': 0,
        'center_frequency': 1e9,
        'gain': 0,
        'duration': 1e-3,
        'sample_rate': 1e6,
        **kws,
    }
    return CalCaptureCls(**kws)


def noise_diode_ports(count=2, enr_dB=None, ambient=290.0) -> tuple:
    """return `count` equal `NoiseDiodeInfo` entries"""
    if enr_dB is None:
        enr_dB = YFACTOR_ENR_DB
    diode = ss.specs.NoiseDiodeInfo(enr=enr_dB, ambient_temperature=ambient)
    return count * (diode,)


def make_calibration_sweep_kws(
    captures=None, loops=(), source=None, calibration=None, ports=None, **kws
) -> dict:
    if captures is None:
        captures = (make_calibration_capture(),)
    if source is None:
        source = CalSourceCls()
    if calibration is None:
        calibration = ss.specs.ManualYFactorSpec()
    if ports is None:
        ports = noise_diode_ports()
    return {
        'source': source,
        'captures': captures,
        'loops': loops,
        'calibration': calibration,
        'ports': ports,
        **kws,
    }


def make_calibration_sweep(**kws):
    return CalSweepCls(**make_calibration_sweep_kws(**kws))


def as_sweep(spec):
    """return the `Sweep` that runs for `spec`: `spec` itself, or the sweep built by
    the runner of `spec`."""
    if isinstance(spec, ss.specs.Sweep):
        return spec
    return ss.lib.actions.registry.lookup(spec)(spec).sweep


def make_calibration_runner(**kws):
    """return the `ManualYFactorRunner` of ``make_calibration_sweep(**kws)``"""
    return ss.lib.actions.ManualYFactorRunner(make_calibration_sweep(**kws))


def loop_fields(sweep) -> list:
    return [loop.field for loop in sweep.loops]


# %% y-factor calibration model
#
# The modeled receiver has power gain G and effective input noise temperature Te. With
# a noise source at noise temperature Tsource, the rms output power in full-scale units
# is
#   P = G * k * (Tsource + Te) * B
# so the Y-factor method recovers noise_figure == nf_dB and power_correction == 1/G.
# With the diode off, Tsource is the physical temperature of the source. With the
# diode on, Tsource is T_REF * ENR above the physical temperature.

BOLTZMANN_MW = 1.380649e-23 * 1e3
T_REF = 290.0
YFACTOR_ENR_DB = 20.87
YFACTOR_NF_DB = {0: 5.0, 1: 8.0}
YFACTOR_GRID = {
    'port': (0, 1),
    'backend_sample_rate': (125e6,),
    'center_frequency': (1e9, 2e9),
    'gain': (0.0, -10.0),
    'analysis_bandwidth': (40e6,),
    'lo_shift': ('none',),
}


def receiver_gain(gain_dB, front_end_gain_dB=50.0, fs_mW=1.0):
    """return the power gain from the receiver input (mW) to full-scale units"""
    return 10 ** ((front_end_gain_dB + gain_dB) / 10) / fs_mW


def noise_figure_lookup(nf_dB, port, center_frequency) -> float:
    """return the noise figure (dB) of `port` at `center_frequency` from `nf_dB`, keyed
    ``{port: value}`` or ``{port: {center_frequency: value}}``."""
    value = nf_dB[port]
    if isinstance(value, dict):
        return value[center_frequency]
    return value


def yfactor_rms_power(
    gain_dB,
    nf_dB,
    bandwidth,
    *,
    diode_on,
    enr_dB=YFACTOR_ENR_DB,
    T0=T_REF,
    ambient=T_REF,
    **gain_kws,
):
    """return the rms output power (full-scale units) of the modeled receiver in
    `bandwidth` (Hz), for a noise source at the physical temperature `ambient` (K)."""
    Te = T0 * (10 ** (nf_dB / 10) - 1)
    Tsource = ambient + np.where(diode_on, T0 * 10 ** (enr_dB / 10), 0.0)
    return (
        receiver_gain(gain_dB, **gain_kws) * BOLTZMANN_MW * (Tsource + Te) * bandwidth
    )


def _noise_figure_grid(grid, nf_dB):
    dims = ('port', 'center_frequency')
    values = [
        [noise_figure_lookup(nf_dB, p, fc) for fc in grid['center_frequency']]
        for p in grid['port']
    ]
    return xr.DataArray(values, dims=dims, coords={d: list(grid[d]) for d in dims})


def make_yfactor_dataset(
    grid=YFACTOR_GRID,
    nf_dB=YFACTOR_NF_DB,
    *,
    enr_dB=YFACTOR_ENR_DB,
    ambient=T_REF,
    papr_dB=10.0,
    time_count=4,
    diode_ambient=None,
    **gain_kws,
):
    """return a calibration dataset indexed by the keys of `grid` and `noise_diode_enabled`.

    Args:
        enr_dB: the `noise_diode_enr` coordinate (dB), a number or a `DataArray`
            over dimensions of `grid`
        diode_ambient: the `noise_diode_ambient_temperature` coordinate (K); None
            selects `ambient`
        papr_dB: the ratio (dB) of the power from the ``peak`` detector to the
            power from the ``rms`` detector
        time_count: the number of `time_elapsed` values
    """
    coords = {'noise_diode_enabled': [False, True]}
    coords.update({k: list(v) for k, v in grid.items()})
    fields = xr.Dataset(coords=coords)
    template = xr.DataArray(
        np.zeros(tuple(fields.sizes.values())), coords=fields.coords
    )

    bw = fields.analysis_bandwidth
    bandwidth = bw.where(np.isfinite(bw), fields.backend_sample_rate)
    gain = fields.gain.broadcast_like(template)
    nf = _noise_figure_grid(grid, nf_dB).broadcast_like(template)
    bandwidth = bandwidth.broadcast_like(template)
    diode_on = fields.noise_diode_enabled.broadcast_like(template)
    model_enr_dB = enr_dB
    if isinstance(enr_dB, xr.DataArray):
        model_enr_dB = enr_dB.broadcast_like(template).transpose(*template.dims)
    rms_power = yfactor_rms_power(
        gain,
        nf,
        bandwidth,
        diode_on=diode_on,
        enr_dB=model_enr_dB,
        ambient=ambient,
        **gain_kws,
    )
    rms_dB = 10 * np.log10(rms_power)

    pvt = xr.concat([rms_dB, rms_dB + papr_dB], dim='power_detector')
    pvt = pvt.assign_coords(power_detector=['rms', 'peak'])
    pvt = pvt.expand_dims(time_elapsed=np.arange(time_count) * 1e-3)
    pvt = pvt.transpose(*fields.dims, 'power_detector', 'time_elapsed')
    pvt.attrs = {'units': 'dBFS'}
    capture_index = template.copy(data=np.arange(template.size).reshape(template.shape))

    if diode_ambient is None:
        diode_ambient = ambient
    ds = xr.Dataset({
        'channel_power_time_series': pvt.assign_coords(capture_index=capture_index),
    })
    return ds.assign_coords(
        noise_diode_enr=enr_dB, noise_diode_ambient_temperature=diode_ambient
    )


def expected_yfactor(grid=YFACTOR_GRID, nf_dB=YFACTOR_NF_DB, *, T0=T_REF, **gain_kws):
    """return the closed-form `noise_figure` (dB), `temperature` (K), and
    `power_correction` of the receiver model over `grid`."""
    nf = _noise_figure_grid(grid, nf_dB)
    gain = xr.DataArray(
        list(grid['gain']), dims='gain', coords={'gain': list(grid['gain'])}
    )
    return xr.Dataset({
        'noise_figure': nf,
        'temperature': T0 * (10 ** (nf / 10) - 1),
        'power_correction': 1 / receiver_gain(gain, **gain_kws),
    })


INF = float('inf')
CORRECTION_VARS = ('noise_figure', 'temperature', 'power_correction')
# float64 roundoff of the closed-form corrections, expressed in dB
EXACT_DB = 1e-8


def assert_corrections_match(actual, expected, tol_dB=EXACT_DB, names=CORRECTION_VARS):
    """assert that each `names` variable of `actual` matches `expected` within `tol_dB`.

    `expected` may span fewer dimensions than `actual`. `temperature` and
    `power_correction` are compared in dB.
    """
    for name in names:
        result = actual[name].reset_coords(drop=True)
        model = expected[name].reset_coords(drop=True).broadcast_like(result)
        if name != 'noise_figure':
            result, model = 10 * np.log10(result), 10 * np.log10(model)
        xr.testing.assert_allclose(result, model, rtol=0, atol=tol_dB)


def save_yfactor_calibration(
    path, grid=YFACTOR_GRID, nf_dB=YFACTOR_NF_DB, **kws
) -> str:
    """write the Y-factor corrections of ``make_yfactor_dataset(grid, nf_dB, **kws)`` to
    a netCDF file at `path`.

    Returns:
        `path` as a string
    """
    from striqt.sensor.lib import io
    from striqt.sensor.lib.actions import yfactor

    corrections = yfactor.compute_y_factor_corrections(
        make_yfactor_dataset(grid, nf_dB, **kws)
    )
    io.save_calibration(path, corrections)
    return str(path)


# %% cellular sweeps
#
# The 3750 MHz channel in sweeps/site/site-cellular.yaml has a 100 MHz bandwidth at
# 30 kHz subcarrier spacing, so the minimum sample rate from nr_sample_rate is
# 107.52 MS/s (4 x 896 x 30 kHz).

CELL_CHANNEL_FIELDS = {
    'ssb_frequency_offset': -40.08e6,
    'ssb_case': 'c',
    'guard_bandwidth_lower': 875e3,
    'guard_bandwidth_upper': 575e3,
    'frame_slots': 'dddsuudddddddsuudddd',
    'special_symbols': 'ddddddfffffffu',
}
CELL_FIELDS = {
    'center_frequency': 3750e6,
    'sample_rate': 107.52e6,
    'analysis_bandwidth': 100e6,
    **CELL_CHANNEL_FIELDS,
}


def cellular_sweep_cls():
    """return the bound `site_cellular` sweep spec class.

    The call imports `site_strategies`, which registers the site extension module.
    """
    from site_strategies import EXT

    return EXT.site_cellular.implementation.action_cls


def make_cellular_capture(capture_cls=None, **kws):
    """return a `capture_cls` capture with the `CELL_FIELDS` values.

    Args:
        capture_cls: a `CellCapture` subclass; None selects the capture class of
            `site_cellular`
    """
    kws = {'port': 0, 'gain': -10, 'duration': 1e-3, **CELL_FIELDS, **kws}
    if capture_cls is None:
        capture_cls = cellular_sweep_cls().schema.capture
        # the antenna_index coordinate is integer, so from_delayed rejects None
        kws.setdefault('antenna_index', 0)
    return capture_cls(**kws)


def make_cellular_sweep_kws(captures=None, loops=(), source=SOURCE, **kws) -> dict:
    if captures is None:
        captures = (make_cellular_capture(),)
    source = cellular_sweep_cls().schema.source.from_spec(source)
    return {
        'source': source,
        'captures': tuple(captures),
        'loops': tuple(loops),
        'sink': ss.specs.ZarrSink(path=None),
        **kws,
    }


def make_cellular_sweep(**kws):
    return cellular_sweep_cls()(**make_cellular_sweep_kws(**kws))


def make_cellular_runner(**kws):
    """return the `Cellular5GNRSweepRunner` of ``make_cellular_sweep(**kws)``"""
    return ss.lib.actions.Cellular5GNRSweepRunner(make_cellular_sweep(**kws))


# the built-in measurements that a Cellular5GNRSweep generates, and no others
CellularAnalyses = pydantic.create_model(
    'CellularAnalyses',
    __base__=sa.specs.AnalysisGroup,
    __module__=__name__,
    **{
        f.name: (f.type, None)
        for f in sa.specs.helpers.spec_fields(sa.specs.BuiltinAnalyses)
        if f.name in sa.specs.helpers.field_names(sa.specs.Cellular5GNRAnalysis)
    },
)


def restricted_cellular_binding() -> type[ss.lib.controller.Controller]:
    """return the `site_cellular` sensor bound over `CellularAnalyses`, unregistered"""
    from site_strategies import EXT

    return _restricted_cellular_binding(EXT.site_cellular)


@functools.lru_cache
def _restricted_cellular_binding(origin):
    return rebound(origin, 'cellular_restricted', analysis=CellularAnalyses)


# %% air7101b sweeps and delayed datasets

AIR = ss.bindings.air7101b


@ss.specs.tweak_soapy(shared_internal_rx_lo=False)
class AirSourceIndependentLO(AIR.schema.source):
    pass


def air_sweep(*captures, analysis=None, loops=(), **source_kws):
    """return an `air7101b` sweep of `captures`, or of one default `soapy_capture`."""
    if not captures:
        captures = (soapy_capture(),)
    kws = {} if analysis is None else {'analysis': analysis}
    return AIR.implementation.action_cls(
        source=AirSourceIndependentLO(**source_kws),
        captures=captures,
        loops=loops,
        **kws,
    )


def make_delayed(extra_data, *, sweep, capture, extra_coords=None):
    """return a `DelayedDataset` of `capture` in `sweep` with no measurements and
    `extra_data` (the acquisition-side variables such as ``adc_headroom``)."""
    config = ss.lib.compute.EvaluationOptions(
        sweep_spec=sweep,
        as_xarray='delayed',
        extra_attrs={},
    )
    if extra_coords is None:
        extra_coords = ss.specs.AcquisitionInfo()
    return ss.lib.compute.DelayedDataset(
        delayed={},
        capture=capture,
        extra_coords=extra_coords,
        extra_data=extra_data,
        config=config,
    )


def spectrogram_result(peak_dBm=-100.0, shape=(1, 4, 8), noise_bandwidth=1e4):
    """return a linear-power spectrogram of `shape` (port, time, frequency) with the
    center bin of every port at `peak_dBm` above a 1e-30 floor, and its attrs."""
    spg = np.full(shape, 1e-30, dtype='float32')
    spg[:, shape[1] // 2, shape[2] // 2] = 10 ** (peak_dBm / 10)
    return spg, {'noise_bandwidth': noise_bandwidth}


class RecordingPrompt:
    """a `prompt` hook that appends each text to `texts` and pops `answers`"""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.texts: list[str] = []

    def __call__(self, text: str) -> str:
        self.texts.append(text)
        return self.answers.pop(0)
