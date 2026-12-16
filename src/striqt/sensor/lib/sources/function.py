"""Function generator virtual IQ sources for testing"""

from __future__ import annotations as __

from typing import TYPE_CHECKING, Any

from striqt.analysis import testing

from ... import specs
from .. import util
from ..typing import TypeVar
from . import base

if TYPE_CHECKING:
    from types import ModuleType

    import striqt.waveform as sw
    from striqt.waveform.lib.typing import DTypeLike

    from ..typing import Array


SS = TypeVar('SS', bound=specs.FunctionSource)
SC = TypeVar('SC', bound=specs.SensorCapture)


class TestSourceBase(base.VirtualSource[SS, SC]):
    def close(self):
        pass

    def get_id(self):
        return ''

    @classmethod
    def identify(cls, spec: specs.Source) -> tuple[str, None]:
        """return an empty id, and None as the name."""
        return '', None

    def get_info(self):
        return specs.SourceInfo(num_rx_ports=self.setup_spec.num_rx_ports)

    def power_units(self) -> sw.units.PowerUnits:
        """return ``'mW'``.

        A squared magnitude of 1 in the generated IQ is 1 mW.
        """
        return 'mW'

    def _generator_kws(
        self, count: int, start_index: int, xp: ModuleType
    ) -> dict[str, Any]:
        """return the `striqt.analysis.testing` generator keywords for one read.

        Returns:
            a dict with keys ``duration`` (None), ``sample_rate`` (in S/s, the source
            rate from the resampler design of the armed capture), ``start_index``,
            ``count``, ``xp``, and ``dtype`` (the `transport_dtype` of the source)
        """
        return {
            'duration': None,
            'sample_rate': self.get_resampler(self._capture)['fs_sdr'],
            'start_index': start_index,
            'count': count,
            'xp': xp,
            'dtype': self.setup_spec.transport_dtype,
        }

    def _port_position(self, port: int) -> tuple[int, int]:
        """return the row index of `port` in the armed capture and the port count.

        Rows follow the order of the `port` field of the capture. The row index
        differs from the port number when the field is not sorted (``port: [1, 0]``).
        A scalar `port` field is row 0 of 1.
        """
        ports = self._capture.port

        if not isinstance(ports, tuple):
            return 0, 1
        else:
            return ports.index(port), len(ports)

    @util.cached_property
    def id(self):
        return '00'

    @util.cached_property
    def about(self) -> specs.SourceInfo:
        return specs.SourceInfo(num_rx_ports=self.setup_spec.num_rx_ports)


class SingleToneSource(TestSourceBase[specs.FunctionSource, specs.SingleToneCapture]):
    def get_waveform(
        self,
        count: int,
        start_index: int,
        *,
        port: int = 0,
        xp: ModuleType,
        dtype: DTypeLike = 'complex64',
    ) -> Array:
        capture = self._capture
        index, ports = self._port_position(port)

        x = testing.single_tone(
            frequency_offset=capture.frequency_offset,
            snr=capture.snr,
            lo_offset=self.get_resampler(capture)['lo_offset'],
            ports=ports,
            **self._generator_kws(count, start_index, xp),
        )

        # all ports are generated and one row kept, as in `NoiseSource.get_waveform`
        return x[index : index + 1]


class DiracDeltaSource(TestSourceBase[specs.FunctionSource, specs.DiracDeltaCapture]):
    def get_waveform(
        self,
        count: int,
        start_index: int,
        *,
        port: int = 0,
        xp: ModuleType,
        dtype: DTypeLike = 'complex64',
    ) -> Array:
        capture = self._capture

        return testing.dirac_delta(
            time=capture.time,
            power=capture.power,
            **self._generator_kws(count, start_index, xp),
        )


class SawtoothSource(TestSourceBase[specs.FunctionSource, specs.SawtoothCapture]):
    def get_waveform(
        self,
        count: int,
        start_index: int,
        *,
        port: int = 0,
        xp: ModuleType,
        dtype: DTypeLike = 'complex64',
    ) -> Array:
        capture = self._capture

        return testing.sawtooth(
            period=capture.period,
            power=capture.power,
            **self._generator_kws(count, start_index, xp),
        )


class NoiseSource(TestSourceBase[specs.FunctionSource, specs.NoiseCapture]):
    def get_waveform(
        self,
        count: int,
        start_index: int,
        *,
        port: int = 0,
        xp: ModuleType,
        dtype: DTypeLike = 'complex64',
    ) -> Array:
        capture = self._capture
        index, ports = self._port_position(port)

        kws = self._generator_kws(count, start_index, xp)
        x = testing.circular_awgn(
            power=capture.noise_psd * kws['sample_rate'], ports=ports, **kws
        )

        # all ports are generated and one row kept because the noise draws interleave
        # by port within each sample. One row of an N-port call matches no smaller
        # call, so an acquisition read port by port reproduces one N-port call
        return x[index : index + 1]
