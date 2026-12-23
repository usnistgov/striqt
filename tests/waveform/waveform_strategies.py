"""shared builders and strategies for the waveform tests.

The comms builders default to the 30 kHz subcarrier spacing and to `FS`, the sample
rate of the analysis synchronization block.
"""

from __future__ import annotations

import numpy as np
from conftest import iq_waveforms
from hypothesis import strategies as st
from numeric_checks import assert_close, cross_backend

from striqt.analysis import testing
from striqt.waveform.lib.arrays import accum_rtol
from striqt.waveform.lib.comms import phy_3gpp, sync_5gnr
from striqt.waveform.lib.fourier.fft import fft_tolerance_rms
from striqt.waveform.lib.fourier.windows import get_window

# the analysis default synchronization block sample rate (15.36e6 / 2)
FS = 7.68e6
SCS_5G = (15e3, 30e3, 60e3)


def khz_id(scs):
    return f'{scs / 1e3:g}kHz'


def msps_id(fs):
    return f'{fs / 1e6:g}MSps'


def phy_5g(scs, fs=FS, xp=None):
    return phy_3gpp.get_3gpp_phy(
        1, subcarrier_spacing=scs, sample_rate=fs, generation='5G', xp=xp
    )


def sync_params(scs=30e3, fs=FS, **kws):
    """return `pss_params` at `scs` and `fs`, with `shared_spectrum` defaulting to
    True at 30 kHz."""
    kws.setdefault('shared_spectrum', round(scs) == 30_000)
    return sync_5gnr.pss_params(sample_rate=fs, subcarrier_spacing=scs, **kws)


def standard_cp_sizes(scs, fs):
    """return the normal cyclic-prefix size (in samples) of each OFDM symbol of one
    1 ms subframe at the subcarrier spacing `scs` (Hz) and the sample rate `fs` (S/s).

    The size is ``144 * kappa * 2**-mu`` periods of ``T_c``, plus ``16 * kappa`` at
    OFDM symbols 0 and ``7 * 2**mu`` (3GPP TS 38.211 §5.3.1). ``kappa * T_c`` is
    1/30.72e6 s (§4.1)."""
    ratio = round(scs / 15e3)
    normal = 144 * fs / 30.72e6 / ratio
    extra = 16 * fs / 30.72e6
    assert normal == round(normal) and extra == round(extra)
    sizes = np.full(14 * ratio, round(normal))
    sizes[[0, 7 * ratio]] += round(extra)
    return sizes


def standard_symbol_starts(scs, fs, count):
    """return the cyclic-prefix start indexes and the cyclic-prefix sizes (in
    samples) for the first `count` OFDM symbols in a radio frame laid out by
    `standard_cp_sizes`."""
    sizes = standard_cp_sizes(scs, fs)
    sizes = np.tile(sizes, -(-count // sizes.size))[:count]
    starts = np.cumsum(sizes + round(fs / scs)) - sizes - round(fs / scs)
    return starts, sizes


def embed_symbol(iq, phy, body, symbol_index, delay, port=0, scale=1.0):
    """write `body` and its cyclic prefix into `iq` and return the index of the first
    sample written.

    Args:
        symbol_index: the index of the OFDM symbol from the start of the radio frame
        delay: the time offset (in samples) from the nominal start of the OFDM symbol
    """
    subframe, symbol = divmod(symbol_index, len(phy.cp_sizes))
    start = subframe * phy.contiguous_size + phy.cp_start_idx[symbol] + delay
    ncp = int(phy.cp_sizes[symbol])
    wave = scale * np.concatenate([body[-ncp:], body])
    iq[port, start : start + wave.size] = wave
    return start


def pss_setup(fs=FS):
    """return (params, phy, pss, bodies) for 30 kHz PSS detection at `fs`. `bodies` is
    `pss` without the cyclic prefix."""
    params = sync_params(fs=fs)
    phy = phy_5g(30e3, fs)
    pss = sync_5gnr.pss_5g_nr(fs, 30e3)
    return params, phy, pss, pss[:, int(phy.cp_sizes.min()) :]


def silent_block(params, n_blocks=1, ports=1):
    size = params.frame_size * params.frames_per_sync * n_blocks
    return np.zeros((ports, size), dtype=np.complex64)


def embed_pss_ports(embeds, scales=None):
    """return (params, pss, iq) for a silent synchronization block with one PSS symbol
    per port. Each entry of `embeds` is an (n_id2, beam, delay) triple."""
    params, phy, pss, bodies = pss_setup()
    scales = scales or [1.0] * len(embeds)

    iq = silent_block(params, ports=len(embeds))
    for port, ((n_id2, beam, delay), scale) in enumerate(zip(embeds, scales)):
        symbol = params.symbol_indexes[beam]
        embed_symbol(iq, phy, bodies[n_id2], symbol, delay, port=port, scale=scale)
    return params, pss, iq


# %% fourier strategies
def cola_sum(window, nfft, hop):
    """return the overlap-add sum of the periodic `window` of `nfft` samples at `hop`
    over one hop period, which is constant when the window satisfies COLA at `hop`.
    `None` and ``'rect'`` select the rectangular window."""
    if window in (None, 'rect'):
        w = np.ones(nfft)
    else:
        w = get_window(window, nfft, norm=False, dtype=np.float64)
    return w.reshape(nfft // hop, hop).sum(axis=0)


def cola_ripple_rtol(nfft, hop):
    """return the rtol on the ripple of `cola_sum` for a float64 window: each of the
    ``nfft // hop`` samples in a sum rounds once in the cosine series of the design,
    and the sum rounds once per term."""
    return accum_rtol(np.float64, 2 * (nfft // hop))


def assert_cola_at_hop(window, nfft, overlap_scale):
    """assert that `window` of `nfft` samples satisfies COLA at the hop
    ``nfft - round(nfft * overlap_scale)``, and return the hop."""
    hop = nfft - round(nfft * overlap_scale)
    assert nfft % hop == 0
    total = cola_sum(window, nfft, hop)
    assert_close(total, total.mean(), rtol=cola_ripple_rtol(nfft, hop))
    return hop


def cross_backend_sigma(dtype, nffts, n_elementwise=0):
    """return the rms tolerance on the difference between the numpy and cupy results,
    each within the FFT roundoff budget of the backend."""
    return cross_backend(
        fft_tolerance_rms(dtype, nffts, n_elementwise),
        fft_tolerance_rms(dtype, nffts, n_elementwise, array_backend='cupy'),
    )


def sample_rates(min_rate: float = 1e3, max_rate: float = 100e6):
    return st.floats(
        min_value=min_rate, max_value=max_rate, allow_nan=False, allow_infinity=False
    )


def noise_waveforms(min_size=64, max_size=2048, dtype=None):
    """draw even-length complex noise over 16 decades of power, the range of the
    sensor inputs."""
    return iq_waveforms(
        min_size, max_size, multiple_of=2, dtype=dtype, log_power=(-13, 3)
    )


def tiled_tone(fs, f0, count, channels=None):
    """return a unit-amplitude complex64 tone at `f0` (in Hz) sampled at `fs` (in Hz)
    over `count` samples, tiled to shape ``(channels, count)``. ``channels=None``
    returns the 1-D tone."""
    x = testing.tone(None, fs, frequency=f0, count=count)[0]
    return x if channels is None else np.tile(x, (channels, 1))
