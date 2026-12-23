# Architecture

## Package layout

Four packages under `src/striqt/` are stacked bottom-up:

1. `striqt.waveform`: array numerics on numpy and cupy
2. `striqt.analysis`: measurement specs and the measurement registry
3. `striqt.sensor`: acquisition, action bindings, and sweep execution
4. `striqt.figures`: plotting

Each package depends only on the packages below that package. The command-line entry points in
`striqt.cli` sit over all four.

The public API of each package is the top-level namespace (`striqt.analysis`,
`striqt.sensor`, and so on). Everything under a `.lib` subpackage is internal and
changes without warning.

### Shims over `striqt.waveform.lib`

The top-level modules of `striqt.waveform` re-export names from `striqt.waveform.lib`:

- `striqt.waveform.arrays` re-exports `waveform/lib/arrays.py`.
- `striqt.waveform.units` re-exports `waveform/lib/units.py`.
- `striqt.waveform.fourier` and `striqt.waveform.power_analysis` re-export the
  packages `waveform/lib/fourier` and `waveform/lib/power`.
- `striqt.waveform.comms_5gnr`, `striqt.waveform.comms_lte`, and
  `striqt.waveform.comms_802_16` re-export per standard from `waveform/lib/comms`. A
  name shared by two standards, such as `Phy3GPP`, is exported by both of the shims.

A private helper (`_truncated_buffer`, `_get_3gpp_index_cyclic_prefix`, and so on)
is imported from the `striqt.waveform.lib` module that defines the helper
(`striqt.waveform.lib.fourier.stft`, `striqt.waveform.lib.comms.phy_3gpp`).
`waveform/lib/fourier/__init__.py` imports only the submodules of the package, so
inside `lib` a name is reached as `fourier.stft.stft` or
`fourier.windows.get_window`.

A shim is a plain `from .lib.<module> import (...)` block with no `__all__`. The
import list is the export list. Ruff's F401 is switched off for these files through
`[tool.ruff.lint.extend-per-file-ignores]` in `pyproject.toml`, so a new shim
(`sensor/io.py`, `analysis/testing.py`, and so on) also gets a path added there.

`__all__` is written only where the list does a second job:

- `waveform/arrays.py` curates what `from .arrays import *` in
  `waveform/__init__.py` pulls into the root namespace. The roundoff models stay
  reachable as `sw.arrays.accum_rms` but out of `sw`.
- `analysis/measurements/__init__.py` curates `from .measurements import *` in
  `analysis/__init__.py`, so that the measurement submodules (`cellular`, `power`,
  `spectrum`, and so on) do not leak into `striqt.analysis`.

## Specs are the schema

Every configurable thing is a frozen `pydantic.BaseModel` that subclasses
`specs.SpecBase` (`analysis/specs/structs.py`, `sensor/specs/structs.py`). These
classes are at once the YAML schema, the JSON schema, the function keyword arguments,
and the names of the variables, coordinates, and attrs in saved zarr files. Renaming
a spec field renames the YAML key and the on-disk metadata field.

Field types are semantic aliases in `specs/types.py`, built as
`Annotated[float, Meta('Standard name', 'Hz')]`. The `Meta` helper
(`analysis/specs/helpers.py`) feeds `standard_name` and `units` into the xarray
attrs and into the generated JSON schema. A new field is annotated with `Meta`
rather than with a bare `float`.

A field with one value per port is `Annotated[PerPort[Scalar], Meta(...)]`
(`CenterFrequency`, `Gain`, `LOFrequency`, `Port`). `PerPort[T]`
(`analysis/specs/types.py`) is `Union[T, tuple[T, ...]]` with the `PER_PORT` marker in
its `Annotated` metadata: a scalar applies to every port, and a tuple has one entry per
entry of `port`. `is_per_port(hint)` reads the marker through `Annotated` and
`Optional` wrappers; `parse_type_and_meta` ignores it, so the field attrs are those of
the union, and the JSON schema of the field has a `per_port` key. `sensor/specs/captures.py:split_capture_ports`
distributes every tuple-valued field whose length equals the port count, marker or
not, so a downstream capture type with `Union[str, tuple[str, ...], None]` fields splits
as before.

### Validation

`SpecBase` validates the field values on direct construction, in `from_dict`, and
in `replace`. A value that does not validate raises `pydantic.ValidationError`,
and `specs.ValidationError` and `specs.SpecValidationError` are aliases of that
class. `ex.errors()` lists every failure of the validation as a line error with a
`type`, a message, and a `loc`: the field names, mapping keys, and sequence indexes
from the validated object to the failure, e.g., `('captures', 0, 'gain')`. For a
failure in a union, pydantic writes the name of the union member or the tag in the
`loc`, e.g., `('loops', 2, 'range', 'step')`.

A rule across 2 or more fields is a method decorated with
`pydantic.model_validator(mode='after')` that returns `self`. A validator reports a
failure in one of 2 ways:

- `raise ValueError(message)` reports the object under validation.
- `raise helpers.error_at(message, *locs)` reports each `loc` in `locs`, relative to
  the object under validation, so one failure at 2 places has 2 line errors.
  pydantic merges the error into the error of the outer validation and writes the
  location of the validator before each `loc`.

A `TypeError` raised in a validator is not converted. `helpers.error_prefix(*loc)`
is a context manager for a check that runs in a plain function: a `ValidationError`
raised in the block gets `loc` before the `loc` of each line error, and a
`ValueError` or a `TypeError` becomes one line error at `loc`.
`helpers.relocated(error, move)` copies an error with each `loc` replaced.

The command line prints `str(ex)`, the report of pydantic, with
`PYDANTIC_ERRORS_INCLUDE_URL=0` set by `cli/_spec.py`. striqt-studio sends one entry
per line error with the JSON pointer returned by `session.error_pointer(loc, tree)`,
which drops the parts of the `loc` that are not a key or an index in the spec tree.

The validators of a class run after the validators of its bases, and run only when
every field of the instance validates. A validator has a name that no base class
uses, because a validator with the name of a base class validator replaces it.

A mapping field is annotated `frozendict[K, V]` (`analysis/specs/helpers.py`), and
a sequence field `tuple[T, ...]`. A dict input validates against `K` and `V` and is
stored as a `frozendict`, and a list input is stored as a tuple, so an instance is
hashable. A container in a value annotated `Any` is frozen at every depth.

`to_dict` returns builtin values without calling the pydantic serializer, because
`helpers.to_builtins` walks the spec. `to_dict` has 2 forms:

- `to_dict()` returns a hashable `frozendict` with nested `frozendict` and tuple
  values. The instance builds the mapping at the first call and returns the same
  object at each later call, so a call in the capture loop costs a dict lookup.
- `to_dict(frozen=False)` returns a new dict with nested dicts and lists, for a
  JSON or YAML encoder and for the attrs written to a store.

Both forms have the tag field as the first key. A caller that needs a mutable
copy of the default form writes `dict(spec.to_dict())`.

### Measurement specs with 2 parts

The STFT family in `analysis/specs/structs.py` is the only family built from 2 parts:

- a base part (`STFTBase`, `FrequencyAnalysisSpecBase`), which subclasses `Analysis`;
- a settings part (`STFTSettings`, `SpectrogramSettings`,
  `PowerSpectralDensitySettings`), which subclasses `SpecBase` and has the remaining
  fields.

A measurement spec lists both parts as bases, the settings part first, so the fields
of the base part come first in `to_dict` and in the schema:

```python
class Spectrogram(SpectrogramSettings, FrequencyAnalysisSpecBase):
    """the keyword block of `spectrogram`."""
```

A spec is an instance of both parts. Each field is declared in one part.

Every other measurement spec with a settings class subclasses that class, which
subclasses `Analysis`, and declares the remaining fields in the class body:
`CyclicChannelPower(CyclicChannelPowerSettings)` declares `detector_period` and
`cyclic_period`. The remaining fields include every field that a cellular sweep
computes from the subcarrier spacing.

### Measurements at the subcarrier spacing of a capture

`Cellular5GNRAnalysis` is an `AnalysisGroup` with one optional field per measurement
of a cellular sweep. No spec in the group has a subcarrier spacing field, because
`subcarrier_spacing` is a field of the `CellularContext` of each capture. The group
has 2 kinds of spec:

- The cellular measurements (`cellular_5g_pss_correlation`, `cellular_5g_pss_sync`,
  `cellular_5g_ssb_spectrogram`, `cellular_resource_power_histogram`,
  `cellular_cyclic_autocorrelation`) read `radio.subcarrier_spacing`. A
  `subcarrier_spacings` of None on the autocorrelation selects that spacing, and a
  tuple selects the candidates along the `candidate_subcarrier_spacing` dimension.
- 5 specs subclass the settings class of a general measurement
  (`CellularSpectrogram`, `CellularPowerSpectralDensity`,
  `CellularCyclicChannelPower`, `CellularChannelPowerTimeSeries`,
  `CellularChannelPowerHistogram`). The decorator `@register.remap(spec_type,
  base=..., radio_context=...)` on a `convert(spec, radio)` function registers
  each one as another parameterization of the general measurement: a spec of
  `spec_type` is evaluated as `base` with the spec returned by
  `convert(spec, radio)`, and the output has the name, dimensions, coordinates,
  and attrs of `base`. The 5 convert functions are `cellular_spectrogram`,
  `cellular_power_spectral_density`, `cellular_cyclic_channel_power`,
  `cellular_channel_power_time_series`, and `cellular_channel_power_histogram` in
  `analysis/measurements/cellular.py`, beside `symbol_period` and
  `symbol_stft_fields`. `symbol_stft_fields` returns the STFT fields with one hop
  per OFDM symbol for the spectrogram and PSD specs, and for the spectrogram specs
  of the SSB and resource grid measurements. `striqt.analysis` does not export the 5
  convert functions.

A registration made by `remap` shares the name of the base measurement, so
`registry.names` and `measurements_by_name` list the base registration only.
`register.resolve(info, spec, radio)` returns the base registration and the converted
spec. The registry calls `resolve` for the tolerance of a group, and
`measurement_grids` in the sensor calls `resolve` for the coordinates of each capture.

`remap` registers each convert function under an `lru_cache` of 1024 entries keyed
by the spec and the radio context, so a convert function returns the same spec for
equal arguments. A capture that repeats in a sweep is evaluated with the same
converted spec instance, and that instance keeps its hash and its `to_dict` mapping.
The controller reads the radio context of a repeated capture from a cache for the
same reason. `sw.util.clear_caches` empties both caches.

## The measurement registry

`analysis/lib/register.py` defines the state of the registry and the functions that
read and write that state. `Registry` is a dataclass with 5 containers, and `registry`
is the only instance. Each container is a named `sw.util.Registry`. `measurements` is
keyed by spec type, `coordinates` by coordinate factory, and `signal_trigger` by both
the measurement wrapper and the measurement name. `names` is a property computed from
`measurements`. The functions modify the containers of `registry` in place, do not
take a registry argument, and do not rebind `registry`. A test that registers a
measurement requests the `isolated_analysis_registry` fixture, so the contents of
every named `sw.util.Registry` are restored at teardown.

The decorators are `measurement`, `remap`, `coordinates`, `dimension`,
`signal_trigger`, and `hint_keywords`.
`cache_context`, `validate_group`, `group_tolerances`, and `check_group_registered`
read the registrations to evaluate a capture or to check an analysis group.

Code reaches the registry through 2 modules. The public module
`striqt.analysis.register` re-exports the 6 decorators and `KwArgCache`, and every
measurement module and extension decorates through that module. Code that reads
`registry` or calls one of the other 4 functions (`striqt.sensor`, `striqt.figures`,
the tests, the docs generator) imports `striqt.analysis.lib.register`, which is not
public API.

A measurement is declared by decorating a function with
`@register.measurement(spec_type=..., dtype=..., coord_factories=[...])`. A
coordinate factory is declared with `@register.coordinates(...)`, and a dimension
without a coordinate with `@register.dimension`. The `measurement` decorator
wraps the function so that the wrapper accepts the fields of the spec as keyword
arguments, validates the fields, and returns a `DelayedDataArray`
(`analysis/lib/dataarrays.py`). The `@register.hint_keywords(spec_type)` stacked above the
registration is an identity at runtime that gives the type checker the fields of the
spec as keyword parameters. The docstring of the measurement carries 5
placeholders that the decorator fills at registration: `{args}` with the `Meta`
field metadata of the spec, `{dtype}` with the registered dtype, `{dims}` with the dimension names of the returned
`DataArray` (`port` first), `{coords}` with one bullet per coordinate factory
built from the registered dtype and units and the first paragraph of the docstring
of the factory, and `{attrs}` with the registered attrs other than `standard_name` and
`long_name`.
Attrs returned by the measurement body are hand-written bullets after `{attrs}`. The
template and the rules are under **Measurement docstrings** and **Coordinate factory
docstrings** in `AGENTS.md`.

The dimensions of an output after `port` are the dimensions declared by the entries
of `coord_factories`, in list order (`dataarrays.measurement_dims`). An entry is a
function registered with `register.coordinates` or with `register.dimension`, and
the registration raises `TypeError` for any other entry. A function decorated with
`@register.dimension` declares a dimension with the name of the function and without
a coordinate. The function is called as `func(capture, spec)` and returns the length
of the dimension. The registration raises `ValueError` when the dimension of a
`register.dimension` entry is declared by another entry, and `register.dimension` and
`register.coordinates` raise `KeyError` for a name that is already registered with
either decorator. `dataarrays.measurement_dim_sizes` returns the lengths of the
dimensions without a coordinate, and `dataarrays.measurement_shape` takes the
remaining lengths from the coordinate values. `build_dataarray` raises `ValueError`
when the measurement body returns another length along a `register.dimension`
dimension. The zarr sink (`sensor/lib/compute/datasets.py` `measurement_grids`)
allocates a dimension without a coordinate at the longest length over the sweep, and
writes each capture from position 0.

A registration names its output with the `standard_name=` keyword (the axis label), its
title with `long_name=` (the plot or menu title, written in sentence case with acronyms
such as `IQ` and `5G` upper-cased), and its unit with `units=`; those three are the registered
attrs, and every other attr is returned by the measurement body. `figures.labels.label_axis`
and the plotly axis titles label by `standard_name`; `quantity_label(short=False)` gives
the `long_name` form. A power output or power-bin coordinate declares the *form* of its unit
with one of `striqt.waveform.units.DB_POWER` (`'{dB}'`), `POWER` (`'{P}'`), or
`AMPLITUDE` (`'√{P}'`), with an optional denominator. `dataarrays.measurement_attrs` and
`dataarrays.measurement_coords` compose the attrs of an output and resolve the form into
the family of `AcquiredIQ.power_units` (`'mW'`, `'FS'`, or `'a.u.'`; a bare array is
`'a.u.'`). `build_dataarray` and the sensor's zarr template (`sensor/lib/compute/datasets.py:
measurement_grids`) both call those two functions, so the registered attrs, the cached
coordinate-factory results, and `DelayedDataArray.attrs` keep the form fields and are
never mutated. A literal unit such as the ratio `'dB'` is left as written.

Materialization to xarray is deferred so that the GPU can queue several measurements
before anything is pulled back to the CPU. `evaluate_by_spec` runs every measurement
in the `analysis:` block under a `stage` named for the measurement. The cupy memory pool is not freed
between captures. The pool reaches its high-water mark on the first capture and
reuses the blocks after that.

### Analysis groups

`specs.BuiltinAnalyses` (`analysis/specs/structs.py`) is the hand-written struct with
one `Optional` field per registered measurement, named for the measurement.
`specs.BuiltinTriggers` is the same struct for the two triggers.
`striqt.sensor.specs.BundledAnalysis` and `BundledTriggers` are aliases of the two.
`AnalysisGroup` sets `__omit_none__`, so `to_dict` drops each field with the value
None, and the saved attrs name only the enabled measurements.

The `analysis:` block of a sweep YAML validates against the analysis group of the
binding, `Schema.analysis`, which defaults to `BuiltinAnalyses`. A binding can
restrict the block to a subset of the registered measurements, or name a measurement
that an extension registers with `sa.register.measurement`. `bind_action` runs
`check_group_registered` (`analysis/lib/register.py`) on the group. The check requires:

- every field is an `Optional` registered spec type with default `None`;
- every field is named by the registered measurement name.

Adding a built-in measurement means registering the measurement in a module that
`analysis/measurements/__init__.py` imports, and adding a field for the measurement
to `BuiltinAnalyses`. `check_group_fields` (`analysis/lib/register.py`) runs at the end of that
`__init__` and fails the import when the registry and the struct disagree.

`Source.signal_trigger` is a trigger name or a `BuiltinTriggers` with exactly one
field set. The spec in that field then wins over the sweep analysis.

### Registry features in a measurement module

5 registry features matter when reading a measurement module.

- **`caches=`.** `KwArgCache` is a memo of up to `maxsize` (4) results of one
  function per capture, keyed on the capture plus the listed kwargs, the oldest
  evicted first. A cache lets several measurements share one expensive intermediate,
  and measurements with different specs through the same cache (the SSB spectrogram
  beside the spectrogram family) keep one entry per spec in the same cache, so the
  field order of the analysis group does not decide whether a shared intermediate
  survives.
  Every spectrogram-derived measurement reuses `spectrogram_cache` and
  `_cached_spectrogram` in `measurements/spectrum.py`. The PSS measurements
  (`measurements/cellular.py`) share 3 caches, each keyed on the spec and the radio
  context: `ssb_iq_cache` on `get_5g_ssb_spans`, `_ssb_correlator_cache` on
  `correlate_5g_sync`, and `_ssb_sync_cache` on `choose_sync_offsets`. The PSS
  correlation registers the first 2 caches and the PSS sync registers all 3. Caches are scoped by
  `cache_context(capture)` (`analysis/lib/register.py`). The sensor enters the
  context around each capture, and `evaluate_by_spec` enters the context around the
  measurements of one call. The context nests: the caches are cleared at the exit
  of the outermost context, and a nested context with no callback keeps the callback
  of the enclosing context.
- **`AnalysisInfo.evaluate`.** Each registration has an entry point called as
  `evaluate(iq, capture, spec, as_xarray, radio)` with a validated spec.
  `evaluate_by_spec` and `Trigger` call the entry point, so the keywords of the
  spec are validated only in a call of the measurement wrapper. The measurement
  function receives `**spec.to_dict()` from both.
- **`hooks=` (`MeasurementHooks`).** `register.measurement` records one
  `MeasurementHooks` object on `AnalysisInfo.hooks`. The object holds the 3 steps of a
  measurement outside the measurement function:
  - `input(iq)` selects the function input `x`. An array passes through. An
    `AcquiredIQ` answers through `AcquiredIQ.preprocess`, called with the
    `prefer_filtered` and `prefer_aligned` fields of the hooks. That cached property
    returns a `Preprocessor`. The `striqt.analysis` base returns `x` for every
    preference; the sensor subclass conditions the raw waveform on the first call that
    needs each stage. The 2 fields are preferences: an infinite `analysis_bandwidth`
    yields the unfiltered waveform, and a source without `signal_trigger` yields the
    unaligned one.
  - `output(iq, spec, data, attrs)` returns the array and the attrs of the measurement
    from the return values of the function, for all 3 `as_xarray` modes. The base
    implementation returns both unchanged.
  - The `compressible` field and `rounds_output(spec)` select the codec of the stored
    variable (see "Sweep execution" in `sensor.md`).

  The 4 public instances are named for the input:
  - `DEFAULT_HOOKS`: the filtered and aligned waveform, for the power measurements.
  - `UNFILTERED_HOOKS`: for the spectrogram family, the SSB spectrogram, and the
    resource-grid histogram, which truncate in the frequency domain instead.
  - `UNALIGNED_HOOKS`: for the cyclic autocorrelation.
  - `MINIMUM_HOOKS`: the waveform before both stages. The PSS sync and the PSS
    correlation register `_SSB_SYNC_HOOKS` (`measurements/cellular.py`), which is
    `MINIMUM_HOOKS` with `compressible=False`.

  A `signal_trigger` measurement must register hooks with `prefer_aligned=False`;
  `register.signal_trigger` rejects other hooks at import.
  `KwArgCache` keys each entry on the identity of the selected array as well as the
  capture and kwargs. Measurements that share an intermediate through a cache must
  register the same preferences.
- **Mantissa rounding (`IQWaveformHooks`).** `iq_waveform` registers an instance of
  `measurements/waveforms.py:IQWaveformHooks` with `compressible=False`, and is the
  only builtin measurement with a rounded output. `IQWaveformHooks.output` rounds the
  IQ samples when `iq` is an `AcquiredIQ` with an `AcquiredIQ.dynamic_range_dB` that
  is not None. `dynamic_range_dB` is the ratio (in dB) of the largest sample power to
  the noise power in the capture bandwidth.
  `measurements/waveforms.py:iq_waveform_mantissa_bits` returns
  `ceil((dynamic_range_dB + resolution_margin - 10.79) / 6.02)`, at least 1, because
  the rounding SNR with `count` kept bits is at least `6.02 * count + 10.79` dB. The
  function returns None for a `resolution_margin` of None and for a count of 23 or
  more. For a returned count, `sw.round_mantissa` rounds the array to that count of
  float32 mantissa bits, and the returned attrs have the `mantissa_bits` key set to
  the count. A bare array, or an `AcquiredIQ` with a `dynamic_range_dB` of None, is
  not rounded. `IQWaveformHooks.rounds_output(spec)` returns whether
  `resolution_margin` is not None, which the sink reads to select the encoding of the
  variable before the first capture.
- **`register.signal_trigger`.** The decorator registers
  a measurement as a start-of-waveform detector, with the coordinate factory of the
  lags as `lag_coord_func`. `Trigger` runs the measurement
  with `as_xarray=False`. The sensor uses the returned lags to align captures when a
  source spec sets `signal_trigger:` (`cellular_5g_pss_sync`).
- **Radio context (`specs.RadioContext`, `radio_context=`).** `RadioContext` is a
  struct with 3 optional fields, `center_frequency`, `trigger_strobe`, and
  `timebase` (the reference of the sample timestamps, a `types.Timebase`), where
  None states that the setting is not known. `specs.CellularContext` subclasses
  `RadioContext` and adds the 7 parameters of a 5G NR channel, which are not fields
  of the measurement specs: `subcarrier_spacing`, `ssb_frequency_offset`, `ssb_case` (a
  `Literal['auto', 'a', 'b', 'c']`), `guard_bandwidth_lower`,
  `guard_bandwidth_upper`, `frame_slots`, and `special_symbols`. The `radio_context`
  argument of a registration is a `RadioContext` subclass or None, and a registered
  function takes the context only when the argument is a type:
  - `register.coordinates(..., radio_context=<type>)`: the factory is called as
    `func(capture, spec, radio)`.
  - `register.measurement(..., radio_context=<type>)`: the function is called as
    `func(x, capture, radio, **kwargs)`, `validate` as
    `validate(capture, spec, radio)`, and `tolerance` as
    `tolerance(capture, spec, radio, *, array_backend, input_error)`.

  `register.measurement` raises `TypeError` at registration
  (`_check_factory_contexts`) unless its `radio_context` is a subclass of the type
  declared by each entry of `coord_factories` that declares one.

  `register.as_radio_context(radio, context_type)` returns the context that a
  function receives, by 3 rules:
  - None: an instance of `context_type` with every field at the default;
  - an instance of `context_type`: `radio`, unchanged;
  - any other context: `TypeError`.

  The conversion runs in 4 places: the measurement wrapper (with `RadioContext` for
  a registration without a type), `_validate_analysis_group`, `call_coord_factory`,
  and `dataarrays.measurement_coords`. `_call_with_context` and `_call_validator`
  pass the converted context as the last positional argument of a function
  registered with a type, and omit the context otherwise. `validate_group` reports
  the `TypeError` as a `ValidationError` at `('analysis', name)`.

  Every measurement wrapper takes `radio=`. `EvaluationOptions.radio` defaults to
  None and is the context that `analyze_by_spec` passes to each wrapper, and
  `DelayedDataArray.radio` keeps the converted context for the coordinate factories
  that run in the sink thread. `dataarrays.measurement_shape`,
  `register.validate_group`, and the 2 methods of `Trigger` (`__call__` and
  `max_lag`) take the context as an argument. The sensor builds the context from the
  source spec and the capture (see "Sweep execution" in `sensor.md`).

  5 measurements and 8 coordinate factories in `measurements/cellular.py` register
  with `radio_context=specs.CellularContext`:
  - the measurements `cellular_5g_pss_sync`, `cellular_5g_pss_correlation`,
    `cellular_5g_ssb_spectrogram`, `cellular_cyclic_autocorrelation`, and
    `cellular_resource_power_histogram`;
  - the coordinate factories `cellular_ssb_beam_index`, `cellular_ssb_start_time`,
    `cellular_ssb_lag`, `cellular_ssb_symbol_index`,
    `cellular_ssb_baseband_frequency`, `cyclic_sample_lag`,
    `candidate_subcarrier_spacing`, and `cellular_resource_power_bin`.

  A function cached with `lru_cache_on_converted` takes the context as a positional
  argument, which the cache hashes, and receives the `specs.Capture` projection of
  the capture, which has the fields `duration`, `sample_rate`, and
  `analysis_bandwidth`. A coordinate factory is cached only when the body takes
  longer than a cached call (about 0.8 µs), and a factory with a result that
  depends on a few values is cached on those values
  (`cellular_ssb_baseband_frequency`), so captures that differ in another field
  share an entry.
