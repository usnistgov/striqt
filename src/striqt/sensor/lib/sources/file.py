"""Fake radios for testing"""

from __future__ import annotations as __

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

import striqt.analysis as sa
import striqt.waveform as sw
from striqt.analysis.lib.util import np, xr

from ... import specs
from . import base

if TYPE_CHECKING:
    from types import ModuleType

    from striqt.waveform.lib.typing import DTypeLike

    from ..typing import Array, FileStream


def _split_preroll(start_index: int, count: int) -> tuple[int, int, int]:
    """split a read request into (zero-fill count, first file index, file sample count).

    File index 0 is corrected sample 0. The part of the request before index 0 is
    filled with zeros rather than read. All 3 values are in samples and never
    negative. The zero-fill and file sample counts sum to `count`. Reading starts
    at `start_index` when `start_index` is not negative, and at file sample 0
    otherwise.
    """
    fill = min(max(-start_index, 0), count)
    return fill, max(start_index, 0), count - fill


class _FileInfoMixin:
    """a mixin for a source with radio settings read from a file"""

    _file_info: specs.FileAcquisitionInfo

    def package_iq(
        self,
        iq: specs.AcquiredIQ,
        samples: Array,
        time_ns: int | None,
    ) -> specs.AcquiredIQ:
        """set `iq.info` in place to the radio settings read from the file.

        The `source_id`, `source_name`, and `burst_index` of `iq.info` are kept.

        Returns:
            `iq`
        """
        iq.info = self._file_info.replace(
            source_id=iq.info.source_id,
            source_name=iq.info.source_name,
            burst_index=iq.info.burst_index,
        )
        return iq


class TDMSSource(
    _FileInfoMixin, base.VirtualSource[specs.TDMSSource, specs.FileCapture]
):
    """a source of IQ waveforms from a TDMS file.

    Raises:
        ImportError: if `nptdms` is not installed
        ValueError: if `spec.center_frequency` is not None and differs from the
            `carrier_frequency` header of the file, or if `spec.master_clock_rate`
            differs from the `IQ_samples_per_second` header of the file
    """

    acquisition_info_cls: ClassVar[type[specs.AcquisitionInfo]] = (
        specs.FileAcquisitionInfo
    )

    def __init__(self, spec):
        super().__init__(spec)

        try:
            from nptdms import TdmsFile
        except ImportError:
            raise ImportError('install nptdms to open TDMS files')

        fd = TdmsFile.read(spec.path)
        header_fd, iq_fd = fd.groups()
        self._handle = {'header_fd': header_fd, 'iq_fd': iq_fd}

        stored = float(header_fd['carrier_frequency'][0])
        declared = spec.center_frequency
        if declared is not None and not np.isclose(stored, declared, rtol=1e-9, atol=0):
            raise ValueError(
                f'the center_frequency of the source ({declared!r} Hz) must equal '
                f'the carrier_frequency header of the file ({stored!r} Hz)'
            )

        stored_rate = float(header_fd['IQ_samples_per_second'][0])
        if not np.isclose(stored_rate, spec.master_clock_rate, rtol=1e-9, atol=0):
            raise ValueError(
                f'the master_clock_rate of the source ({spec.master_clock_rate!r} '
                'S/s) must equal the IQ_samples_per_second header of the file '
                f'({stored_rate!r} S/s)'
            )

        self._file_info = specs.FileAcquisitionInfo(
            backend_sample_rate=stored_rate,
            center_frequency=stored,
        )

    def get_id(self) -> str:
        return str(self.setup_spec.path)

    def get_info(self) -> specs.SourceInfo:
        return specs.structs.SourceInfo(num_rx_ports=1)

    def power_units(self) -> sw.units.PowerUnits:
        return self.setup_spec.power_units

    def get_waveform(
        self,
        count: int,
        start_index: int,
        *,
        port: int = 0,
        xp: ModuleType,
        dtype: DTypeLike = 'complex64',
    ) -> Array:
        size = int(self._handle['header_fd']['total_samples'][0])
        ref_level = self._handle['header_fd']['reference_level_dBm'][0]
        fill, file_start, file_count = _split_preroll(start_index, count)

        if size < file_start + file_count:
            raise ValueError(
                f'requested {count} samples but file capture length is {size} samples'
            )

        scale = 10 ** (float(ref_level) / 20.0) / np.iinfo(xp.int16).max
        i, q = self._handle['iq_fd'].channels()
        file_span = slice(file_start, file_start + file_count)
        iq = xp.zeros((2 * count,), dtype=xp.int16)
        iq[2 * fill :: 2] = xp.asarray(i[file_span])
        iq[2 * fill + 1 :: 2] = xp.asarray(q[file_span])

        float_dtype = np.finfo(np.dtype(dtype)).dtype

        return (iq * float_dtype.type(scale)).view(dtype)

    def close(self) -> None:
        pass


class MATSource(_FileInfoMixin, base.VirtualSource[specs.MATSource, specs.FileCapture]):
    """returns IQ waveforms from a .mat file"""

    acquisition_info_cls: ClassVar[type[specs.AcquisitionInfo]] = (
        specs.FileAcquisitionInfo
    )
    _file_stream: FileStream

    def __init__(self, spec):
        super().__init__(spec)

        meta = spec.file_metadata or {}

        if not Path(spec.path).exists():
            raise OSError(f'file {str(spec.path)!r} does not exist')

        self._file_stream = sa.io.open_bare_iq(
            spec.path,
            format=spec.file_format,
            dtype='complex64',
            # the file is read into host memory under either `array_backend`, because
            # `cast_iq` copies the acquisition to cupy when `array_backend` is 'cupy'
            xp=np,
            loop=spec.loop,
            backend_sample_rate=spec.master_clock_rate,
            **({} if spec.key is None else {'key': spec.key}),
            **meta,
        )

        fields = self._file_stream.get_capture_fields()
        self._file_info = specs.FileAcquisitionInfo.from_dict(fields)
        self._file_stream.seek(0)

    def get_info(self):
        return specs.structs.SourceInfo(num_rx_ports=None)

    def get_id(self):
        return str(self.setup_spec.path)

    def power_units(self) -> sw.units.PowerUnits:
        return self.setup_spec.power_units

    def arm(self, capture):
        super().arm(capture)
        if self.setup_spec.loop:
            self._file_stream.seek(0)

    def close(self):
        self._file_stream.close()

    def get_waveform(
        self,
        count: int,
        start_index: int,
        *,
        port: int = 0,
        xp: ModuleType,
        dtype: DTypeLike = 'complex64',
    ) -> Array:
        fill, file_start, file_count = _split_preroll(start_index, count)

        # at least one sample, because the stream only reveals its port count by
        # returning data
        self._file_stream.seek(file_start)
        ret = self._file_stream.read(max(file_count, 1))

        if port >= ret.shape[0]:
            raise ValueError(
                f'requested channel exceeds data channel count of {ret.shape[0]}'
            )

        ret = ret[port : port + 1, :file_count]

        if fill == 0:
            return ret.copy()

        iq = sw.array_namespace(ret).zeros((1, count), dtype=ret.dtype)
        iq[:, fill:] = ret
        return iq


class ZarrIQSource(
    _FileInfoMixin, base.VirtualSource[specs.ZarrIQSource, specs.FileCapture]
):
    """a source of IQ samples from the `iq_waveform` variable of a zarr store.

    Raises:
        ValueError: if the selection of `spec` has a number of dimensions other
            than 2 after a ``capture`` dimension with 1 entry is dropped, if the
            `center_frequency` coordinate of the selection differs from
            `spec.center_frequency`, or if the `sample_rate` coordinate of the
            selection differs from `spec.master_clock_rate`
    """

    acquisition_info_cls: ClassVar[type[specs.AcquisitionInfo]] = (
        specs.FileAcquisitionInfo
    )
    _waveform: xr.DataArray

    def __init__(self, spec):
        """store `spec`, and load the `iq_waveform` variable from `spec.path`."""
        super().__init__(spec)

        waveform = sa.io.load(spec.path).iq_waveform

        if len(spec.select) > 0:
            waveform = waveform.set_xindex(list(spec.select.keys()))
            waveform = waveform.sel(**spec.select)

        if waveform.ndim == 3 and waveform.sizes.get('capture', 0) == 1:
            # the `capture` dimension is dropped so that the first dimension is `port`
            waveform = waveform.isel(capture=0)

        if waveform.ndim != 2:
            raise ValueError(
                f'expected 2 dimensions (ports, IQ samples), got {waveform.dims!r}'
            )

        stored = np.atleast_1d(waveform['center_frequency'])
        if not np.allclose(stored, spec.center_frequency, rtol=1e-9, atol=0):
            raise ValueError(
                f'the center_frequency of the source ({spec.center_frequency!r} Hz) '
                'must equal the center_frequency coordinate of the selected '
                f'capture ({stored.tolist()!r} Hz)'
            )

        stored_rate = np.atleast_1d(waveform['sample_rate'])
        if not np.allclose(stored_rate, spec.master_clock_rate, rtol=1e-9, atol=0):
            raise ValueError(
                f'the master_clock_rate of the source ({spec.master_clock_rate!r} '
                'S/s) must equal the sample_rate coordinate of the selected '
                f'capture ({stored_rate.tolist()!r} S/s)'
            )

        self._waveform = waveform

    def get_id(self):
        return str(self.setup_spec.path)

    def get_info(self):
        return specs.structs.SourceInfo(num_rx_ports=self._waveform.shape[0])

    def power_units(self) -> sw.units.PowerUnits:
        """return the power family of the `units` attr of the stored `iq_waveform`.

        The result is ``'a.u.'`` for a store without a `units` attr, or with units
        outside the power families.
        """
        units = str(self._waveform.attrs.get('units', ''))
        return sw.units.power_family(units) or 'a.u.'

    def close(self) -> None:
        pass

    def arm(self, capture):
        super().arm(capture)

        try:
            port = self._read_coord('port', single=False)
        except KeyError:
            # stores that name the port coordinate `channel`
            port = self._read_coord('channel', single=False)

        self._file_info = specs.FileAcquisitionInfo(
            center_frequency=self._read_coord('center_frequency'),
            gain=self._read_coord('gain', single=False),
            port=port,
            backend_sample_rate=self._read_coord('sample_rate'),
        )

    def read(
        self,
        buffers,
        offset,
        count,
        timeout_sec=None,
        *,
        on_overflow: specs.types.OnOverflow = 'except',
    ) -> tuple[int, int]:
        assert self._waveform is not None
        start_index = self._samples_elapsed - self._overlaps[0]
        iq, _ = super().read(
            buffers, offset, count, timeout_sec=timeout_sec, on_overflow=on_overflow
        )

        if offset == 0:
            # `start_time` of the store is the time of file index 0
            start_time = np.atleast_1d(self._waveform.start_time.data)[0]
            start_time_ns = int(start_time.astype('datetime64[ns]').astype('int64'))
            time_ns = start_time_ns + self._sample_time_ns(start_index)
        else:
            time_ns = 0

        return iq, time_ns

    def get_waveform(
        self,
        count: int,
        start_index: int,
        *,
        port: int = 0,
        xp: ModuleType,
        dtype: DTypeLike = 'complex64',
    ) -> Array:
        assert self._waveform is not None
        iq_size = self._waveform.shape[1]
        fill, file_start, file_count = _split_preroll(start_index, count)

        if iq_size < file_start + file_count:
            raise ValueError(
                f'requested {file_start + file_count} samples but file capture length is {iq_size} samples'
            )

        if port >= self._waveform.shape[0]:
            raise ValueError(
                f'requested channel exceeds data channel count of {self._waveform.shape[0]}'
            )

        out_dtype = self._waveform.dtype if dtype is None else dtype
        iq = xp.zeros((1, count), dtype=out_dtype)
        iq[:, fill:] = xp.asarray(
            self._waveform.data[[port], file_start : file_start + file_count]
        )
        return iq

    @overload
    def _read_coord(self, name: str, single: Literal[True] = True) -> Any:
        pass

    @overload
    def _read_coord(self, name: str, single: Literal[False] = False) -> tuple[Any, ...]:
        pass

    def _read_coord(self, name: str, single: bool = True):
        assert self._waveform is not None
        coord = self._waveform[name]
        result = np.atleast_1d(coord)
        if single:
            return result[0]
        if coord.ndim == 0:
            # a scalar coordinate has the same value at every receiver port
            result = np.repeat(result, self._waveform.shape[0])
        return tuple(result.tolist())
