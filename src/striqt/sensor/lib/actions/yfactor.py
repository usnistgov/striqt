"""the manual Y-factor calibration action.

The operator switches the noise diode by hand. The runner acquires the capture grid
of each port once with the diode off and once with the diode on, and prompts the
operator between the passes. The diode state is not a capture field. The state is
written into the `extra_data` of each acquisition and is a dimension of the saved
corrections beside the capture fields.
"""

from __future__ import annotations as __

from collections.abc import Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic

import striqt.analysis as sa
from striqt.analysis.lib.util import np, pd, xr
from striqt.analysis.specs.helpers import error_at

from ... import specs
from .. import compute, io
from ..compute import cal_lookups
from ..resources import Resources, prompt_hook
from ..sinks import MemoryCacheSink, SinkBase
from ..typing import PC, PS, SA, SC, SP, SS
from . import core
from .registry import registry

if TYPE_CHECKING:
    from ..typing import PromptCallback

DIODE_FIELD = 'noise_diode_enabled'
# the capture coordinates set by a `NoiseDiodeInfo` entry of `ports`
ENR_FIELD = 'noise_diode_enr'
AMBIENT_FIELD = 'noise_diode_ambient_temperature'


def calibration_analysis(
    spec: specs.ManualYFactorCalibration[Any, Any, Any, Any],
) -> specs.AnalysisGroup:
    """return the analysis that a Y-factor calibration runs on each capture.

    The analysis is `channel_power_time_series` with the ``rms`` and ``peak``
    detectors, as an instance of the analysis group of the binding of `spec`. The
    detector period is `spec.calibration.detector_period`, or the one `duration` of
    the captures and loops when `detector_period` is None.

    Raises:
        SpecValidationError: if `detector_period` is None and the captures and loops
            have more than one `duration`
    """
    period = spec.calibration.detector_period

    if period is None:
        durations = set(specs.sequencing.field_values(spec, 'duration'))
        if len(durations) != 1:
            raise error_at(
                'Expected a `detector_period`, since the captures and loops do not '
                'share one `duration`',
                ('calibration', 'detector_period'),
            )
        (period,) = durations

    return specs.action.analysis_group_type(spec).from_dict({
        'channel_power_time_series': {
            'detector_period': period,
            'power_detectors': ('rms', 'peak'),
        }
    })


def _limit_nyquist_bandwidth(data: xr.DataArray) -> xr.DataArray:
    """return the `analysis_bandwidth` (Hz) of `data`, broadcast like `data`.

    The result is squeezed. An infinite entry is replaced by the `backend_sample_rate`
    at that point.
    """
    bw = data.analysis_bandwidth.broadcast_like(data).copy().squeeze()
    sample_rate = data.backend_sample_rate.broadcast_like(data).squeeze()
    where = ~np.isfinite(bw.values)
    bw.values[where] = sample_rate.values[where]
    return bw


def compute_y_factor_corrections(
    dataset: xr.Dataset, Tref: float = 290.0
) -> xr.Dataset:
    """return the noise figure (dB) and power correction (mW/FS) at each calibration grid point.

    The power from the ``rms`` detector is averaged in linear units over
    ``time_elapsed`` before the Y-factor is formed. An infinite `analysis_bandwidth`
    is replaced by `backend_sample_rate` as the noise bandwidth of `power_correction`.

    The noise temperature of the source with the diode off is the
    `noise_diode_ambient_temperature` coordinate. The noise temperature with the
    diode on exceeds that temperature by `Tref` times the linear `noise_diode_enr`
    coordinate (Agilent AN 57-2 eq. 4-15). The effective input noise temperature is
    computed from the 2 source temperatures and the Y-factor. The noise figure (dB)
    is computed from the ratio of that temperature to `Tref` (Arthur 1974 eqs. 74 to
    80).

    Args:
        dataset: the collected captures, with the calibration fields and
            ``noise_diode_enabled`` as dimensions, the variable
            `channel_power_time_series` (dB, ``rms`` and ``peak`` detectors over
            ``time_elapsed``), and the coordinates `analysis_bandwidth` (Hz),
            `backend_sample_rate` (S/s), `noise_diode_enr` (dB), and
            `noise_diode_ambient_temperature` (K)
        Tref: the reference temperature (K) of the ENR and the noise figure

    Returns:
        a dataset over the calibration fields with `noise_figure` (dB),
        `temperature` (K), `power_correction` (mW per full-scale power unit), `p_on`
        and `p_off` (power with the diode on and off, in full-scale units), and the
        diagnostics `papr_on` and `papr_off` (dB); the attr `reference_temperature`
        (K) is `Tref`, and the attr `ambient_temperature` (K) is set when
        `noise_diode_ambient_temperature` has one finite value

    Raises:
        KeyError: if `dataset` lacks the `noise_diode_enr` coordinate or the
            `noise_diode_ambient_temperature` coordinate

    References:
        Agilent Technologies, "Noise Figure Measurement Accuracy: The Y-Factor
        Method," Application Note 57-2, 5952-3706E, 2014.

        M. G. Arthur, "The Measurement of Noise Performance Factors: A Metrology
        Guide," NBS Monograph 142, National Bureau of Standards, 1974.
    """
    from scipy.constants import Boltzmann

    k = Boltzmann * 1000  # W/K -> mW/K
    diode_on = dataset.sel({DIODE_FIELD: True}, drop=True)
    enr = 10 ** (diode_on.coords[ENR_FIELD].reset_coords(drop=True) / 10.0)
    Tc = diode_on.coords[AMBIENT_FIELD].reset_coords(drop=True)
    Th = Tref * enr + Tc

    pvt = dataset.channel_power_time_series.drop_vars('capture_index')
    power = (
        pvt
        .sel(power_detector='rms', drop=True)
        .pipe(sa.dBtopow)
        .mean(dim='time_elapsed')
    )
    power.name = 'RMS power'

    peak = pvt.sel(power_detector='peak', drop=True).max('time_elapsed')
    avg = pvt.sel(power_detector='rms', drop=True).pipe(sa.dBlinmean, 'time_elapsed')
    papr = (peak - avg).assign_attrs(units='dB')

    Pon = power.sel(noise_diode_enabled=True, drop=True)
    Poff = power.sel(noise_diode_enabled=False, drop=True)
    Y = Pon / Poff

    Te = (Th - Y * Tc) / (Y - 1)
    Te.name = 'Effective noise temperature'
    Te.attrs = {'units': 'K'}

    noise_figure = 10 * np.log10(1 + Te / Tref)
    noise_figure.name = 'Noise figure'
    noise_figure.attrs = {'units': 'dB'}

    B = _limit_nyquist_bandwidth(Te)

    power_correction = (k * (Th - Tc) * B) / (Pon - Poff)
    power_correction.name = 'Power scaling correction'
    # FS: the full-scale power unit of the uncalibrated detector, 0 dBFS
    power_correction.attrs = {'units': 'mW/FS'}

    attrs = {'reference_temperature': float(Tref)}
    ambient = np.unique(Tc.values[np.isfinite(Tc.values)])
    if ambient.size == 1:
        attrs['ambient_temperature'] = float(ambient[0])

    return xr.Dataset(
        {
            'temperature': Te,
            'noise_figure': noise_figure,
            'power_correction': power_correction,
            'p_on': Pon,
            'p_off': Poff,
            'papr_on': papr.sel(noise_diode_enabled=True, drop=True),
            'papr_off': papr.sel(noise_diode_enabled=False, drop=True),
        },
        attrs=attrs,
    )


_DROP_FIELDS = (
    'sweep_start_time',
    'start_time',
    'delay',
    'host_resample',
    'duration',
    'sample_rate',
)


def save_yfactor_corrections(
    data: Sequence[xr.Dataset],
    calibration_fields: Sequence[str],
    path: Path,
) -> xr.Dataset:
    """write the Y-factor corrections computed from the collected captures to `path`.

    The corrections computed by `compute_y_factor_corrections` are written to `path`
    as netCDF with a ``calibration_fields`` attr. A summary for each `port` is
    printed to stdout.

    Args:
        data: one dataset per capture, with the `noise_diode_enr` (dB) and
            `noise_diode_ambient_temperature` (K) capture coordinates
        calibration_fields: the capture coordinates and data variables that index
            the corrections
        path: the netCDF output path; missing parent directories are created

    Returns:
        the dataset returned by `compute_y_factor_corrections`, with one dimension
        per calibration field other than ``noise_diode_enabled``, and with the
        ``calibration_fields`` attr

    Raises:
        KeyError: if a calibration field is neither a coordinate nor a data variable
            of the collected datasets, or is one of ``sweep_start_time``,
            ``start_time``, ``delay``, ``host_resample``, ``duration``, and
            ``sample_rate``, or if the datasets lack the `noise_diode_enr`
            coordinate or the `noise_diode_ambient_temperature` coordinate
    """
    fields = list(calibration_fields)

    # set_xindex accepts only coordinates, so a calibration field that is a data
    # variable (e.g., the diode state) is set as a coordinate
    capture_data = xr.concat(data, compute.CAPTURE_DIM).drop_vars(
        _DROP_FIELDS, errors='ignore'
    )
    missing = [f for f in fields if f not in capture_data.variables]
    if missing:
        raise KeyError(f'calibration fields {missing!r} are not in the captures')
    to_coords = [f for f in fields if f in capture_data.data_vars]
    capture_data = capture_data.set_coords(to_coords)

    # `unstack_dataset` skips a calibration field that is a dimension of `capture_data`
    by_field = compute.unstack_dataset(capture_data, fields)
    by_field[DIODE_FIELD] = by_field[DIODE_FIELD].astype('bool')

    corrections = compute_y_factor_corrections(by_field)
    corrections = corrections.assign_attrs(calibration_fields=fields)

    io.save_calibration(path, corrections)
    print(f'saved to {str(path)!r}')
    for port, _ in corrections.groupby('port', squeeze=False):
        print(f'{30 * "▀"} Port {port} at max gain {30 * "▀"}')
        summary = cal_lookups.summarize_calibration(corrections, port=port)
        with pd.option_context('display.max_rows', None, 'display.precision', 2):
            print(summary.sort_index(axis=1).sort_index(axis=0))

    return corrections


@sa.util.lru_cache()
def build_calibration_sweep(
    spec: specs.ManualYFactorCalibration[SS, SP, SC, SA],
) -> specs.Sweep[SS, SP, SC, SA]:
    """return the `Sweep` derived from a `ManualYFactorCalibration`.

    The `Sweep` is the return value of `derive_sweep` for `spec` with 2 fields
    replaced: the analysis and the options. The analysis is the return value of
    `calibration_analysis`. The options are `reuse_iq`, `loop_only_nyquist`, and
    `skip_warmup`, each set to True.

    Returns:
        a `Sweep` of the type ``type(spec).sweep_cls``, memoized by `spec`

    Raises:
        TypeError: if the class of `spec` is not bound by `bind_action`
        SpecValidationError: if `calibration_analysis` rejects `spec`, if
            `spec.ports` has no `NoiseDiodeInfo` entry for a port returned by
            `calibration_ports`, or if `derive_sweep` rejects `spec`
    """
    diode_enrs(spec)
    return core.derive_sweep(
        spec,
        analysis=calibration_analysis(spec),
        # reuse_iq shares one acquisition across the analysis_bandwidth points of a
        # radio setting. The diode state is not a capture field, so the runner calls
        # Controller.discard_iq at each diode switch
        options=specs.SweepOptions(
            reuse_iq=True, loop_only_nyquist=True, skip_warmup=True
        ),
    )


def calibration_ports(
    spec: specs.ManualYFactorCalibration[Any, Any, Any, Any],
) -> tuple[Any, ...]:
    """return the ports to calibrate in the order of the `port` loop or the captures."""
    return specs.sequencing.port_values(spec)


def diode_enrs(
    spec: specs.ManualYFactorCalibration[Any, Any, Any, Any],
) -> dict[int, float]:
    """return the ENR (dB) of the noise diode at each port index returned by `calibration_ports`.

    Raises:
        SpecValidationError: at ``$.ports``, if `spec.ports` has no
            `NoiseDiodeInfo` entry at the index of a port returned by
            `calibration_ports`
    """
    enrs: dict[int, float] = {}
    for ports in calibration_ports(spec):
        for port in specs.captures.ensure_tuple(ports):
            info = spec.ports[port] if port < len(spec.ports) else None
            if not isinstance(info, specs.NoiseDiodeInfo):
                raise error_at(
                    f'Expected a `noise_diode` entry at index {port}, since the '
                    f'calibration reads the excess noise ratio and the ambient '
                    f'temperature of port {port} from that entry',
                    ('ports', port) if info is not None else ('ports',),
                )
            enrs[port] = info.enr
    return enrs


def calibration_passes(
    spec: specs.ManualYFactorCalibration[Any, Any, Any, Any],
) -> list[tuple[Any, bool]]:
    """return the ``(port, diode_on)`` of each pass: port-major, diode off then on."""
    return [(port, on) for port in calibration_ports(spec) for on in (False, True)]


def pass_sweep(
    sweep: specs.Sweep[SS, SP, SC, SA], port: Any
) -> specs.Sweep[SS, SP, SC, SA]:
    """return `sweep` without a `port` loop and with the captures at `port` only.

    With a `port` loop, every capture is set to `port`. Without one, the captures at
    other ports are dropped.
    """
    loops = tuple(loop for loop in sweep.loops if loop.field != 'port')
    if len(loops) < len(sweep.loops):
        captures = tuple(c.replace(port=port) for c in sweep.captures)
    else:
        captures = tuple(c for c in sweep.captures if c.port == port)
    return sweep.replace(captures=captures, loops=loops)


def calibration_acquisition_count(
    spec: specs.ManualYFactorCalibration[Any, Any, Any, Any],
) -> int:
    """return the number of acquisitions in the passes of the calibration `spec`.

    Each capture at each `port` returned by `calibration_ports` is acquired once with
    the noise diode off and once with the noise diode on.
    """
    sweep = build_calibration_sweep(spec)
    per_state = sum(
        len(specs.sequencing.loop_captures(pass_sweep(sweep, port)))
        for port in calibration_ports(spec)
    )
    return 2 * per_state


def calibration_fields(
    spec: specs.ManualYFactorCalibration[Any, Any, Any, Any],
    sweep: specs.Sweep[Any, Any, Any, Any],
) -> list[str]:
    """return the capture fields that index the saved corrections.

    The implied loops of `spec.calibration` come first, then the loop fields of
    `sweep` in order. ``noise_diode_enabled`` follows `port`, or comes first when
    `port` is absent. `sample_rate` is replaced by `backend_sample_rate`.
    """
    fields = list(spec.calibration.implied_loops)
    fields += [loop.field for loop in sweep.loops if loop.field is not None]
    if 'sample_rate' in fields:
        fields[fields.index('sample_rate')] = 'backend_sample_rate'
    at = fields.index('port') + 1 if 'port' in fields else 0
    fields.insert(at, DIODE_FIELD)
    return fields


def corrections_path(
    sweep: specs.Sweep[Any, Any, Any, Any],
    format_path: specs.paths.PathFormatter | None,
) -> Path:
    """return `sweep.sink.path` with the ``{field}`` templates formatted.

    Raises:
        ValueError: if `sweep.sink.path` is None
    """
    path = sweep.sink.path
    if path is None:
        raise ValueError('sink.path is null, so the calibration has no output path')
    if format_path is not None:
        path = format_path(path)
    return Path(path)


def confirm_enr(
    enrs: Mapping[int, float], prompt: PromptCallback | None = None
) -> None:
    """block on a prompt until the operator confirms the ENR of each noise diode.

    The prompt repeats until the answer is ``y`` or ``n``.

    Args:
        enrs: the excess noise ratio (dB) named in the prompt text for each port
            index
        prompt: hook called with the prompt text, returning the operator's answer;
            None selects `blocking_input`, which reads one line from stdin

    Raises:
        RuntimeError: if the operator answers ``n``
    """
    if prompt is None:
        prompt = sa.util.blocking_input
    listed = ', '.join(f'{enr} dB at port {port}' for port, enr in enrs.items())
    text = f'Confirm that the noise diode ENR is {listed} (y/n): '
    while True:
        response = prompt(text)
        if response.lower() == 'y':
            return
        elif response.lower() == 'n':
            raise RuntimeError('Set the proper noise diode ENR and run again')


def switch_diode(
    port: Any, diode_on: bool, prompt: PromptCallback | None = None
) -> None:
    """block on a prompt to switch the noise diode at `port` to `diode_on`.

    Args:
        port: the port named in the prompt text
        diode_on: the diode state the prompt asks for
        prompt: hook called with the prompt text, returning when the operator has
            switched the diode; None reads one line from stdin through
            `blocking_input`
    """
    if prompt is None:
        prompt = sa.util.blocking_input
    what = f'noise diode at port {port}'
    if diode_on:
        prompt(f'enable {what} and press enter: ')
    else:
        prompt(f'disable {what} and press enter: ')


@registry.runner(spec_type=specs.ManualYFactorCalibration)
class ManualYFactorRunner(Generic[SS, SP, SC, SA, PS, PC]):
    """the runner of a `ManualYFactorCalibration`."""

    spec: specs.ManualYFactorCalibration[SS, SP, SC, SA]

    def __init__(self, spec: specs.ManualYFactorCalibration[SS, SP, SC, SA]) -> None:
        self.spec = spec

    @property
    def sweep(self) -> specs.Sweep[SS, SP, SC, SA]:
        """the `Sweep` built by `build_calibration_sweep` from `spec`.

        Raises:
            TypeError: if the class of `spec` is not bound by `bind_action`
            SpecValidationError: if `build_calibration_sweep` rejects `spec`
        """
        return build_calibration_sweep(self.spec)

    def open_sink(
        self, format_path: specs.paths.PathFormatter | None, *, force: bool = False
    ) -> SinkBase[SC]:
        """return a `MemoryCacheSink` that collects the captures of every pass.

        Args:
            format_path: unused; the corrections path is formatted at save time
            force: unused; the in-memory sink has no store to remove
        """
        return MemoryCacheSink(self.sweep)

    def acquisition_count(self) -> int:
        """return the number of acquisitions in the passes of the calibration `spec`."""
        return calibration_acquisition_count(self.spec)

    def capture_index_period(self) -> int:
        """return the number of acquisitions in the passes of the calibration `spec`."""
        # the indexer numbers the acquisitions of every pass in one sequence, so the
        # period is the acquisition count
        return self.acquisition_count()

    def iterate(
        self,
        resources: Resources[SS, SP, SC, SA, PS, PC],
        *,
        always_yield: bool = False,
        yield_values: bool = True,
        loop: bool = False,
        captures: Iterable[SC] | None = None,
    ) -> Generator[xr.Dataset | compute.DelayedDataset | None]:
        """run the calibration passes over `resources`.

        The operator confirms the ENR first. Before each pass, the operator is
        prompted to switch the diode, any reused acquisition is discarded, and
        `iterate_captures` runs over the captures at one port. The operator answers
        each prompt through ``resources['callbacks'].prompt``, or stdin when the
        hook is None or the key is missing. Within a pass, `reuse_iq` applies. After
        the last pass, the corrections are saved when the sink is a
        `MemoryCacheSink` and ``spec.sink.path`` is not None. A None path logs at
        INFO on the ``sink`` logger.

        Yields:
            the yields of `iterate_captures` for each pass in turn, as `always_yield`
            and `yield_values` select

        Raises:
            ValueError: if `loop` is True or `captures` is not None
            RuntimeError: if the operator rejects the ENR confirmation
            KeyError: if a calibration field is neither a coordinate nor a data
                variable of the collected captures
        """
        if loop:
            raise ValueError('a calibration does not loop')
        if captures is not None:
            raise ValueError('a calibration acquires its own capture passes')

        prompt = prompt_hook(resources)
        confirm_enr(diode_enrs(self.spec), prompt)

        sweeps = {
            port: pass_sweep(self.sweep, port) for port in calibration_ports(self.spec)
        }
        indexer = core.AcquisitionIndexer(self.capture_index_period())

        for port, diode_on in calibration_passes(self.spec):
            switch_diode(port, diode_on, prompt)
            # the diode state is not a capture field, so reuse_iq would otherwise keep
            # the acquisition from the previous diode state
            resources['source'].discard_iq()
            inner = Resources(resources, sweep_spec=sweeps[port])
            yield from core.iterate_captures(
                inner,
                extra_data={DIODE_FIELD: diode_on},
                indexer=indexer,
                always_yield=always_yield,
                yield_values=yield_values,
            )

        sink = resources['sink']
        if not isinstance(sink, MemoryCacheSink):
            return
        if self.spec.sink.path is None:
            sa.util.get_logger('sink').info(
                'sink.path is null: the corrections were not written'
            )
            return
        save_yfactor_corrections(
            sink.pop(),
            calibration_fields(self.spec, self.sweep),
            corrections_path(self.sweep, resources['format_path']),
        )
