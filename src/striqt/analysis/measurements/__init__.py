from .. import specs
from ..lib.register import (
    check_group_fields as _check_group_fields,
    check_group_registered as _check_group_registered,
    registry as _registry,
)
from .cellular import (
    cellular_5g_pss_correlation,
    cellular_5g_pss_sync,
    cellular_5g_ssb_spectrogram,
    cellular_cyclic_autocorrelation,
    cellular_resource_power_histogram,
)
from .power import (
    channel_power_histogram,
    channel_power_time_series,
    cyclic_channel_power,
)
from .spectrum import (
    power_spectral_density,
    spectrogram,
    spectrogram_histogram,
    spectrogram_ratio_histogram,
)
from .waveforms import iq_waveform

_check_group_fields(
    specs.BuiltinAnalyses,
    {
        info.name: spec_type
        for spec_type, info in _registry.measurements.items()
        if info.base is None
    },
)
_check_group_registered(specs.Cellular5GNRAnalysis)
_check_group_fields(
    specs.BuiltinTriggers,
    {
        info.name: info.meas_spec_type
        for key, info in _registry.signal_trigger.items()
        if isinstance(key, str)
    },
)
