from __future__ import annotations as __

from typing import Annotated, Any, Literal, Optional, Union

import striqt.waveform as sw
from striqt.analysis.lib.util import np
from striqt.analysis.specs.helpers import frozendict
from striqt.analysis.specs.types import *

AmbientTemperature = Annotated[
    float,
    Meta(
        standard_name='Ambient temperature',
        units='K',
        description='Physical temperature of the noise source during the calibration',
        gt=0,
    ),
]
ArrayBackend = Annotated[
    Literal['numpy', 'cupy'],
    Meta('array module to use to set compute device: numpy = cpu, cupy = gpu'),
]
BackendSampleRate = Annotated[float, Meta('Source sample rate', 'S/s', gt=0)]
MasterClockRate = Annotated[
    float, Meta('Base sample rate used inside the source', 'Hz', gt=0)
]
ClockSource = Annotated[
    Literal['internal', 'external', 'gps'],
    Meta('Hardware source for the frequency reference'),
]
ENR = Annotated[
    float,
    Meta(
        'Excess noise ratio',
        'dB',
        description=(
            'Excess noise ratio: the diode-on minus the diode-off noise temperature '
            'of the noise source, over 290 K'
        ),
    ),
]
ImpliedLoops = Annotated[
    tuple[str, ...],
    Meta(
        'Capture fields varied by hand between captures; the saved corrections are '
        'indexed by these fields ahead of the loop fields'
    ),
]
ExtensionPath = Annotated[
    str,
    Meta('path to append to sys.path before extension imports'),
]
FileMetadata = Annotated[
    frozendict[str, Any], Meta('any capture fields not included in the file')
]
FileLoop = Annotated[
    bool, Meta('whether to loop the file to create longer IQ waveforms')
]
Format = Annotated[
    Literal['auto', 'mat', 'tdms'],
    Meta('data format or auto to guess by extension'),
]
FrequencyOffset = Annotated[float, Meta('Baseband frequency offset', 'Hz')]
GainScalar = Annotated[float, Meta('Gain setting', 'dB')]
Gain = Annotated[PerPort[GainScalar], Meta('Gain setting for each channel', 'dB')]

LOFrequencyScalar = Annotated[
    Union[float, None],
    Meta('LO frequency of external frequency converter'),
]
LOFrequency = Annotated[
    PerPort[LOFrequencyScalar], Meta('LO frequency of external frequency converter')
]
LOShift = Annotated[Literal['left', 'right', 'none'], Meta('LO shift direction')]
ModuleName = Annotated[
    Union[str, None],
    Meta('name of the extension module that calls bind_action'),
]
OnOverflow = Literal['ignore', 'except', 'log']
PortScalar = Annotated[int, Meta('Input port index', ge=0)]
Port = Annotated[PerPort[PortScalar], Meta('Input port indices')]
PSD = Annotated[float, Meta('noise total channel power', 'mW/Hz', ge=0)]
Power = Annotated[float, Meta('peak power level', 'dBm')]
PowerUnits = Annotated[
    sw.units.PowerUnits,
    Meta(
        'unit of the squared magnitude of the stored IQ: calibrated milliwatts, full '
        'scale, or arbitrary units'
    ),
]
Period = Annotated[float, Meta('waveform period', 's', ge=0)]
ReceiveRetries = Annotated[
    int, Meta('number of acquisition retry attempts on stream error', ge=0)
]
SNR = Annotated[
    float,
    Meta(
        'ratio of the tone power to the power of the added circular white Gaussian '
        'noise; None adds no noise',
        'dB',
    ),
]
SourceID = Annotated[str, Meta('Source UUID string')]
SourceName = Annotated[str, Meta('Source name')]
StartTime = Annotated[np.datetime64, Meta('Capture acquisition start time')]
StoreFormat = Annotated[
    Literal['zip', 'directory'], Meta('serialization output format of the sink')
]
CompressionThreads = Annotated[
    Optional[int],
    Meta('Blosc compression thread count, or null for the numcodecs default'),
]
ChunkBytes = Annotated[
    int,
    Meta(
        'Upper bound on the uncompressed size of one chunk of each variable', 'B', gt=0
    ),
]
BurstCount = Annotated[
    int,
    Meta(
        'number of back-to-back acquisitions of the capture with the stream left '
        'enabled',
        ge=1,
    ),
]
BurstBuffers = Annotated[
    int, Meta('maximum number of acquisitions queued ahead of analysis', ge=1)
]
OnGap = Annotated[
    Literal['skip', 'except'],
    Meta(
        "the response to a timing gap in a burst: 'skip' drops a segment when the "
        "queue is full and resumes after a stream overflow; 'except' raises on a "
        'full queue and restarts the burst after a stream overflow; with a function '
        'or file source, the acquisition thread waits for a free queue slot under '
        'either value'
    ),
]
TriggerOn = Annotated[
    Literal['first', 'all'],
    Meta(
        "'first' runs the signal trigger on the first delivered segment of a burst "
        "and applies that lag to the rest; 'all' runs the trigger on every segment"
    ),
]
SweepStartTime = Annotated[
    np.datetime64, Meta('Acquisition start time of the first capture')
]
TimeOffset = Annotated[float, Meta('start time offset', 's')]
TimeSource = Annotated[
    Literal['internal', 'external', 'gps'],
    Meta('Hardware source for the pulse per second (PPS) that starts each second'),
]
TimeEpoch = Annotated[
    Literal['host', 'elapsed'],
    Meta(
        'Value set on the device clock at each sync: the time of the host clock '
        '(host), or 0 (elapsed)'
    ),
]
TimeSourceNames = Annotated[
    frozendict[str, str],
    Meta('the device name of each `time_source` value that differs from the value'),
]
ClockSourceNames = Annotated[
    frozendict[str, str],
    Meta('the device name of each `clock_source` value that differs from the value'),
]
TimeSources = Annotated[
    Optional[tuple[str, ...]],
    Meta('the `time_source` values that the device supports; None for every value'),
]
ClockSources = Annotated[
    Optional[tuple[str, ...]],
    Meta('the `clock_source` values that the device supports; None for every value'),
]
PPSTimeKey = Annotated[
    str,
    Meta('the device name of the hardware time that is set on the next PPS edge'),
]
TimeSyncOn = Annotated[
    Literal['open', 'acquire'],
    Meta('when to set the device clock: on connection, or before each capture'),
]
TransportDType = Annotated[
    Literal['int16', 'float32', 'complex64'],
    Meta('data transfer type to use inside the source'),
]
SoapyTransportDType = Annotated[
    Literal['int16', 'float32'],
    Meta('sample format requested from the device: CS16 or CF32'),
]
TransientHoldoffTime = Annotated[
    float,
    Meta('time discarded at the start of a stream while the receiver settles', 's'),
]
DynamicRange = Annotated[
    Optional[float],
    Meta(
        'ratio of full-scale power to noise power in `dynamic_range_bandwidth`; '
        'None when not known',
        'dB',
    ),
]
DynamicRangeBandwidth = Annotated[
    Optional[float],
    Meta('bandwidth of the noise power in `dynamic_range`; None when not known', 'Hz'),
]
RxEnableDelay = Annotated[
    Optional[float],
    Meta(
        'delay from the stream activation request to the first sample; None '
        'activates the stream without a start time',
        's',
    ),
]
ShareStreamAcrossPorts = Annotated[
    bool,
    Meta(
        'True opens one stream on every receiver port used by the captures of a '
        'sweep; False opens the stream on the receiver ports of each capture'
    ),
]
SharedRxLO = Annotated[
    bool,
    Meta(
        'True when one internal local oscillator tunes every receiver port of the '
        'device'
    ),
]
ADCOverloadLimit = Optional[
    Annotated[
        float,
        Meta(
            'dataset adc_overload=True when the peak ADC level exceeds this threshold',
            'dBFS',
            le=0,
        ),
    ]
]
IFOverloadLimit = Optional[
    Annotated[
        float,
        Meta(
            'the maximum level at maximum gain before IF/baseband overload',
            'dBFS',
        ),
    ]
]
ReuseIQ = Annotated[
    bool,
    Meta(
        'if True, a capture with the radio settings of the previous acquisition '
        'is analyzed from the IQ of that acquisition'
    ),
]
LoopOnlyNyquist = Annotated[
    bool,
    Meta(
        'if True, the loop expansion drops each capture with a finite analysis '
        'bandwidth above the sample rate of the capture'
    ),
]
SkipWarmup = Annotated[
    bool,
    Meta('if True, skip the warmup run on empty buffers before a sweep on a GPU'),
]
WaveformInputPath = Annotated[str, Meta('path to the waveform data file')]
ZarrSelect = Annotated[
    frozendict[str, Any], Meta('dictionary to select in the data as .sel(**select)')
]
