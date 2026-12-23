# Sensor architecture

`striqt.sensor` binds a source backend, peripherals, spec types, and an action into a
named *sensor*, and runs actions against that binding through a threaded acquire,
analyze, and write pipeline. This page describes the binding mechanism, the action
runners, the per-capture signal path, and the process-global logging and concurrency
state that the pipeline relies on. Paths are relative to `src/striqt/`.

## Action bindings

A binding pairs a source backend and a peripherals class with the spec types of one action.
`sensor/lib/bindings.py:bind_action` pairs an `Implementation` (implementation classes) with a
`Schema` (spec types) and registers a `Controller` subclass under a string key.

Each binding gets one tagged subclass of the action spec type. The type is
`Schema.action` when `Schema.action` is not None. `bind_action` binds `specs.Sweep`
when `Schema.action` is None and `Implementation.action_cls` is `specs.ActionSpec`. None and `specs.ActionSpec` are the
defaults of those 2 fields.
One `pydantic.create_model` call builds that subclass and re-annotates
`source`, `peripherals`, `captures` (when the action declares that field), and
`analysis` (when the action is a `Sweep`) with the types of the schema. For an
action that declares `captures`, the call also annotates `sensor` with `Schema.sensor`.
The bound class has no `by_source` field. `specs.deployed(cls)` returns the class with
that field for a bound `CapturePlan` class (see "Source entries" below). `bind_action` raises `TypeError` for a
`Schema.sensor` with a field that `specs.captures.sensor_info_coords` rejects (see "Sensor
description" below). The tagged
classes of registered bindings are unioned into the type returned by
`get_tagged_sweep_type()`.

The tag is the `binding:` key at the top of every sweep YAML. The tag selects
the capture, source, peripheral, and analysis spec types that the rest of the file is
validated against. Each binding key maps to one action: `air7101b_calibration` is a
separate key from `air7101b`.

The bound class has 4 class attributes:

- `implementation`: the `BoundImplementation`.
- `schema`: the `Schema`.
- `controller`: the registered `Controller` subclass.
- `sweep_cls`: the bound `Sweep` class with the same spec types. When the action is a
  `Sweep`, `sweep_cls` is the class itself. Otherwise `sweep_cls` is an untagged
  companion named `<key>.sweep`.

### Action specs

Action specs are data-only classes in `specs/structs.py`. `ActionBase` has 2
subclasses, `ActionSpec` and `DeployedCapturePlan`, and the other classes subclass
`ActionSpec`:

- `ActionBase`: `description`, `source`, `extensions`, and `sink`. The
  `sink` is a `Sink` with `path`, `log_path`, and `log_level`.
- `ActionSpec` subclasses `ActionBase` and adds `peripherals`. An action runner takes
  an `ActionSpec`.
- `DeployedCapturePlan` subclasses `ActionBase` and adds the required `by_source`
  (see "Source entries" below). A `DeployedCapturePlan` has no `captures`, `ports`,
  `peripherals`, or `sensor` field.
- `CapturePlan` subclasses `ActionSpec` and adds `captures`, `loops`, `ports` (see
  "Port descriptions" below), and `sensor` (see "Sensor description" below).
  Construction
  rejects a `Repeat` loop that is not the outermost loop, 2 loops over the same
  field, and a loop over a field that the `captures` entries set to different
  values. A `CapturePlan` has no `by_source` field.
- `Sweep`, a subclass of `CapturePlan`: adds `plot_hint`, `analysis`, and `options`,
  and narrows `sink` to `ZarrSink`, which adds the zarr store fields. `validate_sweep`
  checks a `Sweep`.
- `ManualYFactorCalibration`, a subclass of `CapturePlan`: adds `calibration`, and
  requires a `NoiseDiodeInfo` entry in `ports` for each calibrated port.

`specs/sequencing.py` expands the `loops` of a `CapturePlan` over its `captures`
through 3 public functions and the private `_expand_plan`:

- `loop_captures(sweep)` returns the expanded captures.
- `loop_capture_origins(sweep)` maps each distinct expanded capture to its
  `CaptureOrigin`, which has one field, `spec_index`: the index of the `captures`
  entry, or None for a plan without captures.
- `located_captures(plan)` yields each expanded capture with its
  `CaptureLocation` (`locate_capture`): the `spec_index` and the loop point of the
  capture. A per-capture check raises `capture_error(message, where, field)`, which
  reports `('captures', spec_index, field)`, or `('loops',)` for a plan without
  captures, and writes the loop point in the message.

`_expand_plan` resolves the capture type with `captures.get_capture_type(plan)` (the
class of `captures[0]`, otherwise `schema.capture` of the binding) and applies
`options.loop_only_nyquist` only to a plan with an `options` field. `plan_choices` and
`select_plan` read the value of a loop from the looped field of each expanded
capture. `specs/paths.py:PathFormatter` reads the action spec. The `{binding}` field
is the class name of the action spec, or the name of `plan_cls` for a
`DeployedCapturePlan`.

`SensorCapture.burst` is the number of back-to-back acquisitions that one capture
produces with the stream left enabled, 1 by default. `Source.bursts` is a `BurstOptions`
block on the base source spec, so every backend reads one policy: `on_gap` (`'skip'` or
`'except'`) says whether a burst may contain a timing gap, `buffers` is the number of
acquisitions queued ahead of analysis, and `trigger_on` (`'first'` or `'all'`) says how
often the signal trigger runs within a burst. `validate_sweep` rejects `options.reuse_iq`
with a `burst` above 1, and a `burst` above 1 with a `duration` that is not a whole number
of `trigger_strobe` periods, `ManualYFactorCalibration` rejects a `burst` above 1, and the
warmup sweep limits `burst` to 2. `specs.sequencing.count_acquisitions` is the number of
acquisitions of one run, the sum of `burst` over the captures of `repeat_captures`.

The properties of a radio that are fixed for a source class are in `Source.tweaks`, a
class-level `specs.SourceTweaks` struct: `transient_holdoff_time`, `dynamic_range`,
and `dynamic_range_bandwidth`.
`SoapySource.tweaks` is a `specs.SoapyTweaks`, which adds `rx_enable_delay`,
`shared_internal_rx_lo`, `share_stream_across_ports`, and the 5 timing tweaks
(`time_sources`, `clock_sources`, `time_source_names`, `clock_source_names`, and
`pps_time_key`). The tweaks are not spec fields, so a sweep file does not set
them, and the source code reads `source_spec.tweaks.<name>`. `transport_dtype` is not a
tweak: it is a field of `SoapySource` that a sweep file may set to `'int16'` or
`'float32'`, and a class value on the other source specs. A
`SoapySource` subclass sets its tweaks with the class decorator
`@specs.tweak_soapy(...)`, which takes the `SoapyTweaks` fields as keywords, replaces
the named fields of the parent class's tweaks, and raises `TypeError` for an unknown
name. A source subclass that defines a tweaks field name as a class attribute raises
`TypeError` at class creation.

`specs.action.validate_sweep` runs 8 checks in order: the loops, loop and capture
collisions, measurement names, bursts, the port sequence, the analysis, the
conditioning signal path, and last the rules of the source type through the hook
`sweep.source.check_sweep(sweep, info)`. The port sequence rule applies to
every source: each expanded capture has one port (the port may differ between
captures), or every capture has the same tuple of several ports. `Source.check_sweep`
does nothing, and `SoapySource.check_sweep` calls `specs.action.check_soapy_sweep`.
With the `shared_internal_rx_lo` tweak, which the AIR-T specs set, that function
rejects a capture where `compute.radio_frequencies` differ between ports. The
frequency requested from the radio for a port is the magnitude of
`external_lo_frequency` (0 without an external LO) minus `center_frequency` less the
`lo_offset` of the resampler design, and `SoapySource.arm` and `package_iq` take the
frequency and the conjugate flag from the same functions.

`validate_sweep` runs once for each spec, at `Sweep` construction, with `info=None`.
A `DeployedCapturePlan` is not a `Sweep`, so `validate_sweep` runs at the construction
of the `Sweep` for each `by_source` key, and again when `resolve_source_entry`
constructs the `Sweep` for the open source.
`lib/resources.py` does not call `validate_sweep` at open.

The `share_stream_across_ports` tweak selects how the Soapy stream follows the ports
of the captures. `Controller.from_sweep_spec` passes the sorted union of the ports of
the expanded captures to the backend setup in both cases.

- False (the default): `RxStream.setup` opens the stream on the ports of the armed
  capture and reopens it when the set of ports changes, so the transport moves only
  the ports of the capture. The stream is opened at the first `arm`.
- True (the AIR-T specs, where `setupStream` takes about 6.5 s on an AIR7101B): the
  stream is opened at setup on every port that the sweep uses and is not reopened.
  For a controller without a sweep, the stream is reopened on the sorted union of
  its ports and the ports of the capture when the capture has a port outside the
  stream. `RxStream.read` passes `readStream` the capture buffer for each port of
  the capture and a scratch buffer for any other port of the stream.

The receive buffer has one row per capture port, in the order of `capture.port`.

## Actions and runners

An *action* is an action spec type paired with a runner. `sensor/lib/actions/registry.py`
maps action spec types to runner classes through `@registry.runner(spec_type=...)`. The
lookup walks the MRO of the bound class.

`actions/core.py:ActionRunner` is the `Protocol` that every runner satisfies. A runner
is constructed from the action spec, decoded from a file or built from the API, and
exposes:

- `spec`: the action spec. Construction stores the spec and does nothing else.
- `sweep`, a read-only property: the `Sweep` that `open_resources` opens the hardware
  for. Reading the property runs the derivation (`build_calibration_sweep`,
  `build_cellular_sweep`, both `lru_cache`d on the spec) and raises when the spec
  cannot be converted. A validator of a bound spec reads `sweep` through
  `specs.action.validate_action`, so a bound spec that constructs is one that
  the runner can run. `SweepRunner.sweep` is the spec itself.
- `open_sink(format_path)`: returns the sink that `open_resources` enters. A
  `sink.path` of None writes nothing.
- `acquisition_count()` and `capture_index_period()`: the number of acquisitions in
  one run, and the number of acquisitions after which `capture_index` restarts from 0.
  The 2 values are equal for a calibration, because `capture_index` runs across the
  passes.
- `iterate(resources)`: runs the action and invokes the `on_analyzed` and `on_sink_cached`
  callbacks of `resources['callbacks']`.

A runner of an action that runs the derived `Sweep` unchanged subclasses `SweepRunner`
and overrides only `sweep` (`Cellular5GNRSweepRunner`). Any other runner inherits
nothing and calls `iterate_captures`, the pipeline described under Sweep execution
below, with the per-capture `extra_data=` hook and a shared `indexer=`.

A function that derives a `Sweep` calls `core.derive_sweep(spec, **overrides)`
(`build_calibration_sweep`, `build_cellular_sweep`). `derive_sweep` converts the spec
with `sa.specs.helpers.convert_spec`, which copies each field of the `sweep_cls` from
the attribute with the same name on the spec, other than the fields named in
`overrides`.

`ActionSpec.check_schema(schema)` is a classmethod hook that `bind_action` calls, so an
action can reject spec types at bind time. The calibration requires
`channel_power_time_series` in `schema.analysis`. The cellular sweep requires a
`schema.analysis` that is `Cellular5GNRAnalysis` or a subclass. The runners build a
generated analysis as the group of the binding through
`specs.action.analysis_group_type(spec)`, which is `BuiltinAnalyses` for an unbound
spec.

### The sweep runner

`SweepRunner` (`actions/sweep.py`) runs the spec itself. The runner opens a
`ZarrCaptureSink`, or a `NoSink` when `sink.path` is None.

### The Y-factor calibration runner

`ManualYFactorRunner` (`actions/yfactor.py`) builds a sweep with the `lru_cache`d
`build_calibration_sweep`. The built sweep has a generated `channel_power_time_series`
analysis, `reuse_iq=True`, `loop_only_nyquist=True`, `skip_warmup=True`, and the `Sink`
of the spec widened to a `ZarrSink`. `iterate` then runs the passes:

1. Confirm the ENR with the operator.
2. For each port and diode state, prompt the operator, call `Controller.discard_iq`,
   and run the captures of that port through `iterate_captures` with
   `{'noise_diode_enabled': state}` as the `extra_data` mapping of the pipeline. The
   diode state is invisible to `buffers.is_reusable`, so the cached acquisition must not
   cross a switch.
3. Collect the captures of every pass in the `MemoryCacheSink` (`lib/sinks.py`) that
   `open_sink` returns.
4. After the last pass, `yfactor.save_yfactor_corrections` indexes the captures by the
   fields that `yfactor.calibration_fields(spec, sweep)` returns, computes the
   corrections with `compute_y_factor_corrections`, and writes the netCDF.

The Y-factor math is in `actions/yfactor.py`: the diode-off source temperature is
the `noise_diode_ambient_temperature` coordinate of the port, the diode-on temperature exceeds that temperature by
290 K times the linear ENR, and the noise figure is referred to 290 K. The lookups that measurement sweeps use
are in `lib/compute/cal_lookups.py`. Each lookup is cached on the port, gain, LO shift,
center frequency, analysis bandwidth, and backend sample rate of each receiver port, so
captures that differ in another field share an entry, and a numpy return value is
read-only. `io.save_calibration` clears the lookup caches and the `read_calibration`
cache. There is no calibration peripheral, derived capture class, or toggle loop.

`bind_action(name, ctrl_cls.implementation, dataclasses.replace(ctrl_cls.schema, action=ManualYFactorCalibration))`
binds the sensor of `ctrl_cls` for a Y-factor calibration. In
`sensor/bindings.py`, the schema of the binding under each built-in `*_calibration` key
has `action` set to `ManualYFactorCalibration`.

### Source entries

A deployed spec is an instance of a `DeployedCapturePlan` subclass. The `by_source`
field maps a source id or a source name to a `SourceEntry`, so that the
same spec file runs on each sensor of a deployment with the settings of that sensor.
A `SourceEntry` has 4 fields: `captures`, `ports`, `peripherals`, and `sensor`.
Each field has the default of the `CapturePlan` field with the same name, and does not
accept None, so an entry without `ports` gives a plan without port descriptions.

`specs.deployed(plan_cls)` (`specs/action.py`) returns the deployed class of a
`CapturePlan` subclass, and returns the same class at each call. The deployed class is
named `<plan_cls name>.deployed`. The class has 3 parts:

- each field of `plan_cls` other than the 4 entry fields, with the same type and
  default;
- the required `by_source`, with values of an entry class named
  `<plan_cls name>.SourceEntry`. The entry class is a `SourceEntry` subclass with the
  capture, `peripherals`, and `sensor` types of `plan_cls`, so an entry accepts the
  fields of `Schema.peripherals` and `Schema.sensor`. An instance of the unbound
  `SourceEntry` is accepted, and is validated as the entry class from the field
  values of the instance;
- the class attributes `plan_cls`, `schema`, `implementation`, `controller`, and
  `sweep_cls`, with the last 4 copied from `plan_cls`.

The class is selected by the shape of the file. `lib/io.py:_class_for_shape` returns
`specs.deployed(cls)` for a tree with a `by_source` key and `cls` otherwise, where
`cls` is the class of the `binding` tag, of the mock binding, or of the `type`
argument. Thus, `read_yaml_spec`, `read_json_spec`, and `read_spec` return a
`DeployedCapturePlan` for a file with `by_source`. The plain class rejects a
`by_source` key, and the deployed class rejects a top-level `captures`, `ports`,
`peripherals`, or `sensor` key, as unknown fields.

Construction of a deployed spec rejects an empty `by_source`, then constructs the
`plan_cls` instance for each key, so the validators of `Sweep`,
`ManualYFactorCalibration`, and `Cellular5GNRSweep` run once for each key. A failure
in one of the 4 entry fields is located under
`.by_source['key']` (`.by_source['key'].captures[0].gain`, `.by_source['key'].ports`).
`loop_captures`, `plan_choices`, and `count_acquisitions` take a `CapturePlan`, and
`actions/core.py:derive_sweep` raises `TypeError` for a `DeployedCapturePlan`.

`specs.action.resolve_source_entry(spec, source_id, source_name)` returns the plan for
one source: an instance of `plan_cls` with the `captures`, `ports`, `peripherals`, and
`sensor` of one entry and every other field of `spec`. The function returns a `spec`
that is not a `DeployedCapturePlan` unchanged. The entry is selected by 2 rules, in order:

1. the entry with the key `source_id`;
2. the entry with the key `source_name`, when `source_name` is not None.

The id is tried first because Jetsons cloned from the same image share a hostname.
The function raises `ValidationError` at `('by_source',)` when neither key is
present. A failure in the `captures`, `ports`, `peripherals`, or `sensor` of an
entry is reported under `('by_source', key)`. An entry sets no field of another entry. The layout of the stored dataset
follows the plan for the open source, so 2 entries with different port patterns give one dataset
with a `port` dimension and one without (see "The `port` dimension" under "Sweep
execution").

`lib/resources.py:_open` calls `resolve_source_entry` once, with `lookup.id` and `lookup.name`
for `spec.source`. Both calls block until `Controller._setup` has constructed the
backend and stored the id and the name. The runner, the sink, and the
peripherals are built from the returned plan, so
`resources['action_spec']`, `resources['sweep_spec']`, and the attrs of the stored
dataset have the `captures`, `ports`, `peripherals`, and `sensor` of the selected
entry, and the stored spec has no `by_source` key. For a deployed spec, `_open_devices` constructs the peripherals from
the sweep of the runner for that plan, after the id of the source is stored. For any
other spec, `_open_devices` constructs the peripherals concurrently with
the source. 3 steps of `_open` start before the id
is stored, and use every source key or the first source key:

- The stream opens on the receiver ports of the sweep for every source key
  (`more_rx_ports` of `Controller.from_sweep_spec`).
- The controller is constructed for the sweep of the first source key. After
  `resolve_source_entry` returns, `Controller.set_sweep` replaces the analysis, the
  signal trigger, and `reuse_iq` of the controller with those of the sweep for the
  open source.
- The compute warmup runs the captures of the first source key, so the warmup
  overlaps the open of the device as for a spec without `by_source`.

`get_id` and `get_name` return the id and the name, by source class:

- `Airstack1Source`: the MAC address of `eth0` and the hostname of the Jetson.
- `SoapySource`: the hardware key of the device, and None for the name.
- `TDMSSource`, `MATSource`, and `ZarrIQSource`: the `path` of the source spec, and
  None for the name.
- `TestSourceBase` (the function sources): an empty id, and None for the name.
- `NoSource`: `'null'`, and None for the name.

`Controller.source_name` is the return value of `get_name` on the open backend.
`{source_id}` and `{source_name}` are the per-source path fields that
`specs.paths.get_path_fields` returns. The `{source_name}` path field is that name,
or an empty string for None. The controller sets the same string on the
`source_name` field of each `AcquisitionInfo`, so the name is stored as the
`source_name` capture coordinate beside `source_id`. The `{start_time}` path field is the time at which the
`PathFormatter` was constructed, so every path formatted for one run has the same
start time.

A front end reads one of 2 specs: the plan for the open source, or the deployed spec
decoded from the files. `check-sweep`, `sensor-sweep`, and the preview and
run of `striqt-studio` read the plan from the open resources, and `check-sweep`
prints the `sensor` and `peripherals` blocks of that plan. `convert-spec`
and the spec editor of `striqt-studio` read the deployed spec, so both
keep every entry. `cli/_spec.py:binding_name` returns the name of `plan_cls` for a
deployed spec. `check-sweep` prints that name, and the `state` message of the studio
has the name as `action_class`.

The editor has no `by_source` section. `specs/frontend.py:spec_schema` of a deployed
class returns the sections of `plan_cls`, with `per_source` True on `captures`,
`ports`, `peripherals`, and `sensor`. The page draws a source selector at the top of
each of those 4 sections and edits the content at the pointer
`/by_source/<key>/<section>`. `session.py:changed_sections` and `revert_edits`
follow 3 rules for a tree with `by_source`:

- One of the 4 section names is in `changed_sections` when the values at
  `/by_source/<key>/<section>` differ from the applied tree for a key with an entry
  in both trees.
- A `revert` message with one of those names restores `/by_source/<key>/<section>`
  for each such key, and the top-level key with that name.
- `by_source` is in `changed_sections` when the trees differ elsewhere under
  `/by_source`, e.g., at a key with an entry in only one tree, and a `revert` of
  `by_source` restores the whole mapping.

In the `plot_hint` section, the editor
shows `data` as a read-only field (`_READ_ONLY_FIELDS`) and edits the fields of
`plotter`.
`tests/sensor/sweeps/site/site-captures.yaml` includes one file per key from
`tests/sensor/sweeps/site_entries/`.

### Port descriptions

`CapturePlan.ports` is a tuple with one entry per receiver port, indexed by the
port index, which is the value of `capture.port` and not the position in a `port`
tuple. An entry is None or a member of the `PortInfo` union, which is tagged by
`kind` as `LoopSpec` is:

- `AntennaInfo` (`antenna`): `name`, `model`, `polarization`, and `height` (m, above
  ground level). A `height` of None is stored as `nan` in the `antenna_height`
  coordinate.
- `MeasurementInfo` (`measurement`), for a port cabled to a device under test or a
  test instrument: `name` and `model`.
- `NoiseDiodeInfo` (`noise_diode`): `enr` (dB), `ambient_temperature` (K), `name`,
  and `model`.

An empty `ports` sets no coordinate. Otherwise `validate_sweep` requires an
entry (or `null`) at each port index of the expanded captures. The port count of the
hardware is not checked, because the device information is not read before the
source opens.

`specs/captures.py:port_info_coords(port_info)` returns the coordinates of a
`ports` tuple: `port_kind`, and one coordinate named `<kind>_<field>` for each field
of each entry class in the tuple (`antenna_name`, `antenna_height`,
`noise_diode_enr`). The value at a
port is read from the entry at the index of the port. The value is the fill value
(an empty string or `nan`) when the entry is None, has another `kind`,
or has None in the field. `validate_sweep` rejects a `ports` tuple with a coordinate
named like a field of the capture type, so a capture type with an `antenna_name`
field does not take an `AntennaInfo`. `compute/datasets.py` adds the coordinates in
`build_capture_coords` and `capture_coords_template`, so `from_delayed` and the zarr
sink store the same set. The coordinates span `port` in the dataset of a multi-port
sweep, and span `capture` otherwise (see "The `port` dimension" under "Sweep
execution").

A `by_source` entry of a deployed spec sets the `ports` of one source (see "Source entries" above). The
editor shows `ports` as a tagged list.

The Y-factor action reads the ENR and the ambient temperature from the
`noise_diode_enr` and `noise_diode_ambient_temperature` coordinates of the collected
captures, so each port may have a different noise diode. The `calibration` block has
only `implied_loops` and `detector_period`.

### Sensor description

`CapturePlan.sensor` is a `SensorInfo` with 3 fields: `latitude` and `longitude`
(deg), and `altitude` (m, above mean sea level). Each field defaults to None.

`Schema.sensor` names the `SensorInfo` subclass of a binding, so a subclass adds the
sensor fields of a binding. A field of the subclass is a float, a str, an int, or a
bool. Only a float or a str field may be optional. `bind_action` raises `TypeError` for a
field of another type, and for an optional int or bool field.

`specs/captures.py` has 2 functions for the coordinates of a `SensorInfo`:

- `sensor_info_coords(sensor_cls)` returns one `SensorInfoCoord` for each field of
  `sensor_cls`, in field order. A `SensorInfoCoord` has the coordinate name
  `sensor_<field>`, the `standard_name` and `units` attrs from the `Meta` of the
  field, and the fill value for None (`nan` for a float field, an empty string for
  a str field).
- `sensor_info_values(sensor)` returns the value of each coordinate by coordinate name,
  with the fill value for a None field. The return value is an empty dict for a
  `SensorInfo` with every field at the default, so that block sets no coordinate.

`validate_sweep` raises `ValidationError` at `('sensor',)` for a `sensor` block with a
coordinate named like a field of the capture type or like a coordinate returned by
`port_info_coords`. `compute/datasets.py:from_delayed` and `sweep_template` store
each `sensor_<field>` coordinate without a dimension, so the zarr sink writes each
value once to the store.

A `by_source` entry of a deployed spec sets the `sensor` of one source (see "Source entries" above).

## The cellular sweep

`Cellular5GNRSweep` (`specs/structs.py`) and `Cellular5GNRSweepRunner`
(`actions/cellular.py`) are the third action.

The `captures` of a `Cellular5GNRSweep` have the 7 channel fields of
`CellChannelFields` (`striqt/analysis/specs/structs.py`): `subcarrier_spacing`,
`ssb_frequency_offset`, `ssb_case`,
`guard_bandwidth_lower`, `guard_bandwidth_upper`, `frame_slots`, and
`special_symbols`. 2 capture types subclass `CellChannelFields`: `CellCapture`, a
`SoapyCapture`, and `CellFileCapture`, a `FileCapture` with no `center_frequency` or
`gain`. `check_schema` requires a subclass of `CellChannelFields`. The channel bandwidth is the
`analysis_bandwidth` of the capture, and `sample_rate` is written in the spec. Each
channel field is stored as a capture coordinate.
`subcarrier_spacing` is a field of `CellChannelFields` with a default of 30 kHz, and
each capture may set a different value. The cellular sweep is verified on hardware
only at 30 kHz. The validator of
`CellChannelFields` (`analysis/specs/structs.py:check_cell_channel`) rejects a
`subcarrier_spacing` other than 15 kHz times a power of 2, a `frame_slots` with a
length other than 1 or the slot count of the 10 ms radio frame at
`subcarrier_spacing`, and an `s` slot in `frame_slots` without `special_symbols`.
The `analysis` is a
`Cellular5GNRAnalysis` (`analysis/specs/structs.py`), the analysis group of the
binding, with one optional field per measurement. No measurement spec in the group has
a subcarrier spacing field: each measurement reads `subcarrier_spacing` from the
`CellularContext` of the capture (see "Measurements at the subcarrier spacing of a
capture" in `architecture.md`).

The action does 2 things:

1. **Derived sweep.** `build_cellular_sweep` (`actions/cellular.py`) returns
   `core.derive_sweep(spec)`, so the `analysis` of the derived `Sweep` is
   `spec.analysis`, and is the analysis of every capture. The output of a
   measurement for one capture has the time and frequency resolution of the
   `subcarrier_spacing` of that capture: SCS/2 resolution with the 13/28 and 15/28
   OFDM grid, 1 resource block and 1 subcarrier integration bandwidths, a 10 ms
   cyclic period, and a 1 symbol detector period. `measurement_grids` stores the
   outputs of captures with different spacings on the union of each coordinate
   (see "Sweep execution"), and the coordinates at 15, 30, and 60 kHz nest, so the
   union is the coordinate at the largest spacing in time and at the smallest
   spacing in frequency. An attr that differs between the captures
   (`frequency_resolution`, `noise_bandwidth`, `detector_period`) is not stored.
2. **Checks.** `build_cellular_sweep` runs 3 checks in order, and each error of a
   capture is located at the capture field:
   - `check_signal_trigger` requires the analysis to enable the measurement of a
     string `signal_trigger`.
   - `check_sample_rates` requires the `sample_rate` of each expanded capture to be
     at least `striqt.waveform.comms_5gnr.nr_sample_rate` for the
     `analysis_bandwidth` and the `subcarrier_spacing` of that capture, and the error
     names that rate.
   - `check_ssb_cases` passes the `ssb_case` of each expanded capture and the
     `center_frequency` of the radio context of that capture to
     `striqt.waveform.comms_5gnr.select_ssb_case`, with the `subcarrier_spacing` of
     the capture and the `shared_spectrum` of each PSS correlation measurement or
     PSS sync measurement that the analysis or a struct `source.signal_trigger`
     enables (`ssb_case_specs(spec)`). The measurements call the same function, so a capture
     that passes the check has candidate SSBs. A case letter is rejected at a
     spacing other than its own (`b` or `c` at 30 kHz). `'auto'` at 30 kHz selects
     case C at a `center_frequency` inside a band of `SSB_CASE_C_BANDS` (3GPP TS
     38.101-1 Table 5.4.3.3-1) or with `shared_spectrum`, and case B otherwise.

`build_cellular_sweep` is cached and runs when the runner's `sweep` is read at spec
construction. The channel fields reach the measurements, and the signal trigger,
through the `sa.specs.CellularContext` of each capture (see "Sweep execution" for the
source side, and "Registry features in a measurement module" in `architecture.md` for
the measurements that take the context). Under `options.reuse_iq`,
`sources/buffers.py:is_reusable` ignores the channel fields when both captures
are a `CellChannelFields`, so captures that differ only in channel fields
share one acquisition when `get_correction_overlaps` returns the same overlaps for
both. The overlap of the signal trigger follows from `subcarrier_spacing`, so the
controller reads a capture at another spacing again when a trigger is set.

Bind the action with `bind_action`, `action=Cellular5GNRSweep`, and a `CellCapture`
or a `CellFileCapture` as `capture` and `arm_like`. `sensor/bindings.py` has 4
built-in keys: `air7101b_cellular`, `air7201b_cellular`, and `air8201b_cellular` with
a `CellCapture`, and `zarr_iq_cellular` with a `CellFileCapture`. The `air7101b`,
`air7201b`, and `air8201b` bindings and the `*_calibration` binding of each have a
`SoapyCapture`. `bind_action` raises `TypeError` for a `FileSource` spec with a
capture type that is not a `FileCapture` subclass.

A `FileSource` spec gives the sample rate of the IQ samples in the file as
`master_clock_rate`. `design_resampler` sets `fs_sdr` to `master_clock_rate` for a
`FileCapture`, so a capture with another `sample_rate` is resampled on the host from
the file rate. `TDMSSource` and `ZarrIQSource` raise `ValueError` at construction when
`master_clock_rate` differs from the sample rate stored in the file.

## Extensions and the downstream project

Built-in bindings are in `sensor/bindings.py`. Out-of-tree bindings are loaded through
the `extensions:` block of a sweep spec, which inserts a path and imports a module
before the rest of the spec is decoded (`sensor/lib/extensions.py:load_extension`).

`load_extension` records each import as a `LoadedExtension`: the resolved directory,
a hash of the source files, and the keys that the import added to each named
`sw.util.Registry` (action bindings, mock bindings, measurements, measurement
caches, coordinates, dimensions, signal triggers, action runners, plot functions).
The keys are the difference between 2 calls of `sw.util.snapshot_registries`, so a
registry created as a named `sw.util.Registry` is unloaded without a change to the
loader.
The record is selected by 3 cases:

- the module is loaded from the same directory: nothing is imported;
- the module is loaded from another directory: `unload_extension` removes the
  recorded registrations, the mock bindings derived from the removed bindings, the
  module, and the `sys.path` entry, and the module in the other directory is
  imported;
- the import raises: the registrations made before the exception are removed, and a
  failed reload imports the previous directory again.

`get_tagged_sweep_type` builds the tagged union of sweep classes from the binding
registry at each call, so the union has one class for each registry key.
`mock_binding` keeps one mock for each origin controller and target controller, and
`bindings.unregister` removes the mocks of a removed origin or target. A `mock_source`
that names a key bound again after an unload therefore opens the source of the
second binding. A spec decoded before an unload keeps its class
and its controller, and is not an instance of the class bound by the next import.
The readers take `extensions='keep'` to leave a loaded module in place.
`reload_extension` imports an edited module again, and `pending_change` reports a
spec that names another directory or a module with an edited source file. The
classes of an unloaded module are not garbage collected.

Four other mechanisms were measured for these registries and are not used:

- entry points: a site `extensions.py` is not an installed distribution, and several
  by_source bind the same `site_sensor` key;
- `functools.singledispatch`: a second registration replaces the first without an
  error, and the public API has no removal;
- registries in a `contextvars.ContextVar`: a value set in the main thread is not
  visible in a `ThreadPoolExecutor` worker or a new `Thread`;
- the union from `__subclasses__()`: an unregistered binding and the class of an
  unloaded module are subclasses too.

`bind_action` records the module of the caller on the controller class (`module=`
overrides that), so that the API docs group derived bindings with the extension that
defines the derived bindings.

A derived binding changes the action or the analysis group with
`dataclasses.replace(ctrl_cls.schema, action=..., analysis=...)`.
`tests/sensor/sweeps/src/extensions.py` binds `site_quick` that way over
`SiteQuickAnalyses`.

The principal downstream user is the aggregate-directivity-acquisition project, which
binds site-style sensors through `extensions:` and runs on a Jetson with cupy. The
environment of that project does not install on a laptop, so the patterns of that
project are reproduced in-tree: `tests/sensor/sweeps/src/extensions.py` and the `site*`
sweep directories under `tests/sensor/sweeps/`. The GPU path is the production path but
cannot be executed on a laptop. A cupy-only change is unverified until someone runs
`pixi run -e cupy pytest` on the Jetson. Cupy tests skip locally through the
`_cupy is None` check in `tests/conftest.py`.

## Sweep execution

`open_resources(spec, spec_path, test_only=...)` returns a `ConnectionManager`; on
entry the manager builds the runner registered for the type of the spec and opens the
source, peripherals, and sink for `runner.sweep`. The yielded `Resources` dict has the
keys `action_spec` (the spec passed in, or the plan that `resolve_source_entry`
returns for the open source when the spec is a `DeployedCapturePlan`), `sweep_spec`
(the built sweep), `runner`, and `callbacks`.

The analysis of a sweep is `sweep.analysis` for every capture, and every loop sets a
capture field. The radio context of one capture is `source.radio_context(capture)`,
where the capture is an expanded capture. The context is selected by 2 rules:

- `Source.radio_context`, for every source class: the `sa.specs.CellularContext`
  that `specs.structs.cellular_context` builds from the channel fields of a capture
  that is a `CellChannelFields`, and otherwise a `sa.specs.RadioContext`. The
  `center_frequency` is the field of a `SoapyCapture`, and None for another capture
  type. Both contexts have the `trigger_strobe` of the source and the `timebase`
  returned by `specs.structs.source_timebase(source)` (see "The timebase of a
  source").
- `FileSource.radio_context`, for `MATSource`, `TDMSSource`, and `ZarrIQSource`: the
  base context with the `center_frequency` field of the source. The field is
  required on `ZarrIQSource` and defaults to None on the other 2 specs. The zarr
  source raises `ValueError` at open when the field differs from the
  `center_frequency` coordinate of the selected capture, and the TDMS source raises
  when a field that is not None differs from the `carrier_frequency` header.

A source spec for another capture type overrides the method. The context is a
function of the 2 specs, because sweep validation and the sink allocation run before
the source is open. A measurement registered with `CellularContext` rejects the
`RadioContext` of a capture that is not a `CellChannelFields`, so the
construction of a `Sweep` that enables such a measurement on another capture type
raises `ValidationError` at `('analysis', name)`.

The context is carried on the acquisition and computed from the specs elsewhere:

- `Controller.acquire` sets `AcquiredIQ.radio` from the armed capture, including on
  the `reuse_iq` copy of an earlier acquisition.
- `compute.analyze` passes `iq.radio` as `EvaluationOptions.radio`, and the trigger
  call and its largest lag in `compute/corrections.py` read `iq.radio`.
- `get_correction_overlaps`, sweep validation (`_validate_sweep_analysis`), and
  `compute/datasets.py:measurement_grids` call `source.radio_context(capture)`.

A front end registers hooks for one run through `ConnectionManager.set_callbacks`
before entry, as a `SweepCallbacks` bundle or as keywords (`**SweepCallbacksKws`), each
one callable or None: `on_source_opened(sweep, source_id)` runs from a worker thread after
the source opens; `on_analyzed(dd)` receives the `DelayedDataset` of each acquisition in
the analysis thread, after `compute.analyze` and before the dataset is submitted to
`sink.append`; `on_sink_cached(resources, cache, capture, result, **kwargs)` runs in the
analysis thread each time a measurement fills a `KwArgCache` (the pipeline forwards the
cache's own callback arguments and prepends `resources`, since the SNR line needs the
calibration, `format_path`, and `source_id`); `select_analysis(capture, analysis)` runs
in the analysis thread before each analysis with `sweep.analysis`, and returns the
group to evaluate; `prompt(text)` returns
the operator's answer to an operator prompt of the Y-factor runner, in place of a stdin
read through `sa.util.blocking_input`. `compute.analyze` takes
the signal trigger from `iq.signal_trigger`, or from `sweep.analysis` when that field
is None, before the hook runs, so a measurement that
prefers aligned input aligns whether or not the trigger measurement survives the
selection.
`sa.specs.helpers.narrow_analysis_group(group, names)` builds the narrowed group.
`ZarrCaptureSink` allocates one array per measurement of the full group at open and
raises `ValueError` on a dataset that lacks one, so the hook pairs with a `NoSink` or a
`MemoryCacheSink`. A front end that wants two behaviors on one event writes one
function. A callback exception ends the run like an analysis error. No hooks are
registered by default. `set_callbacks` keeps the five in the internal dataclass
`lib/resources.py:SweepCallbacks` under `resources['callbacks']`, which
`iterate_captures` reads; `iterate_sweep(res, callbacks=...)` replaces that bundle for
one run.

`lib/compute/summary.py` returns structured data and never logs: `overloads(dd)` gives
one `PortOverload` per port (`adc`, `im3_victims`) and `spectrogram_snr(sweep, capture,
result)` one `SpectrogramSNR` per port with a finite SNR, None without a calibration;
the `describe_*` functions render each as one line. The logging callbacks are CLI code:
`cli/sensor_sweep.py:log_overloads` (`on_analyzed`) and `log_spectrogram_snr`
(`on_sink_cached`, gated on `'spectrogram' in cache.name`), which `sensor-sweep`
registers; `striqt-studio` registers `log_overloads` from its own
`on_analyzed`. `from_delayed` emits none of these messages.

`cli/studio/` is the browser page of `striqt-studio`. `session.py:worker` holds one open
`Resources` in a thread named `striqt-studio` and executes the commands queued by the
websocket handlers in order, so a preview, a run, and a reopen never overlap. The facts
derived from the open resources (the sweep, the `action_spec` of the resources with the sink of
the applied spec, plan choices, varying fields, output path,
plot variables, and plotter) live in one `OpenSpec` on the session, None while closed. A preview runs
`actions/preview.py:iterate_preview(res, captures, callbacks=...)` over the captures
selected in the page, with `select_analysis` narrowed to the displayed variable. A
preview is not an action: it has no spec type, no runner, and no sink. Like the warmup,
it is a sweep derived from the open sweep (`derive_preview_sweep`) and run by
`iterate_captures` over the open resources with `sweep_spec` replaced. The derived
sweep has `bursts.on_gap='skip'` and `bursts.buffers=1`, so a slow consumer drops
segments of a source with a live stream and a source with `on_gap='except'` does not
end the session, a None sink
path, and `skip_warmup` True. `iterate_captures` passes the `bursts` of the sweep
under iteration and the stop event of the run to `Controller.acquire_burst`, so the
queue size, the response to a full queue, and `trigger_on` come from the same sweep,
and closing a run ends a burst within one segment. A run builds the runner of
`OpenSpec.action_spec`, opens `runner.open_sink(format_path, force=overwrite)`, and runs
`iterate_sweep(res, sink=..., runner=..., action_spec=..., sweep_spec=...,
callbacks=cli/sensor_sweep.py:logging_callbacks(...))`, the same overload and spectrogram
SNR hooks as `sensor-sweep` plus a `prompt` hook answered from the page; `logs.py`
forwards the ``striqt`` log records over the websocket for the duration of the run. An
apply exits the `open_resources` context and reopens the resources for the spec decoded
from the edited files; an applied spec that fails to open is kept as `apply_error` and
the previous spec is reopened.

A failed open does not stop the server. `StudioSession.mode` is `'opening'` while
`open_resources` runs. A failed first open, a failed reopen of the previous spec, and
an exception raised by a preview set the mode to `'error'`, set `radio_error` to the
text of the exception, and set `open` to None. The worker then waits for an `apply`
or a `reopen` message, and a `reopen` retries the spec of the failed open.
`SessionEvents.closed` stops the server only for a `Close` command or a shutdown.
The `state` message has a `radio` block from `server.py:radio_message`: `status`
(`opening`, `open`, `error`, or `closed`), `source_id` and `source_name` of the open
controller, and `error`. The page shows the block in the radio indicator of the
header, beside the `server` indicator of the websocket, and shows the error in a banner
with a Retry button.

The resources open with `sink.path` None
(`specs/action.py:null_sink`), so a store is written only by a run, at the path
`actions/core.py:output_path` names. `specs.sequencing.plan_choices(sweep)`
lists the selector choices and `select_plan` filters the expanded plan by them;
`compute/summary.py:varying_fields` over the entries without loops names the capture
fields the sidebar table keeps; `specs/frontend.py:spec_schema` describes the spec class for
the grid editor. `session.py:revalidate` reads the files through
`analysis/lib/yaml.py:load_yaml_provenance` and `read_spec` after each edit, and the page
writes each edit into the owning YAML file through `analysis/lib/yaml.py:apply_yaml_edits`;
a `revert` restores one section through `session.py:revert_edits` and `tree_edits` against the tree kept at the last
apply. `revalidate` runs while the preview holds the hardware open, so it reads with
`extensions='keep'` and never reloads an extension. A spec that names another
extension directory, or an extension with an edited source file, fails to validate at
`/extensions`, and the page offers no Apply until `striqt-studio` is restarted.

A plot of the same variable, capture, and selection reuses the dataset of the earlier
plot. `compute/datasets.py:refillable` applies `server.py:_plot_selection` (the index on
`port`, the `plot_opts.data.select` window, and the one capture) to the dataset of an
acquisition and to a second dataset that holds the flat position of each value, and
keeps the positions of the variables that change with the acquisition: the measurement
results, the fields of the `AcquisitionInfo`, and the extra data. `refill` gathers the
values of a later acquisition through those positions and assigns each variable a new
array, because the figures of the earlier plot hold the earlier arrays without a copy.
`refill` returns None for an acquisition with another capture, sweep spec, measurement
spec, attrs, extra data keys, or result shape, and `refillable` returns None for a
selection that the positions do not reproduce (a computed value, or a selection by a
field of the `AcquisitionInfo`); the server then prepares the dataset through
`from_delayed`. The `RefillableDataset` objects are in `OpenSpec.prepared`, at most 8,
so an apply drops the objects with the `OpenSpec`. `from_delayed` returns a dataset that
its other callers keep, so `from_delayed` does not reuse a dataset.

The server sends 2 kinds of websocket message. The state, schema, spec, error, and log
messages are JSON text frames. A plot is one binary frame, built by
`server.py:_serialize_plot_message`: the byte length of the header as a little-endian
uint32, the header as UTF-8 JSON, zero bytes up to a multiple of 8 bytes, and the bytes
of the arrays, each at a multiple of 8 bytes. The header is the `plot_data` message with
the figures in the form of `Figure.to_json`. The header also has `flags` from
`server.py:flags_message`: `overload` has one entry per plotted port with the booleans
`adc` and `if` from `compute/summary.py:overloads`, and `dropped_segments` is the
number of burst segments dropped since the previous frame, counted by
`session.py:DroppedSegmentCounter` from the records on the `source` logger.
`static/plot.js:renderFlags` draws one chip per flag above the plot of the Preview and
Run tabs. The colors of the page are the tokens in `static/theme.css` for a light and a
dark scheme, selected by `data-theme` on the root element; the page follows
`prefers-color-scheme` until the header toggle stores a choice. Each array stays a plotly typed array spec
(`dtype`, `shape`, `bdata`), with an index into the `buffers` list of the header as
`bdata`, and `static/frames.js` replaces each index with an `ArrayBuffer` before plotly.js
reads the figure. `_typed_array` applies the rule of plotly for the arrays that become a
spec, other than float16: plotly writes a float16 array as a list, while the header has
a spec with the dtype `f2` and the frame has 2 bytes for each value, because
`spectrogram` returns float16. plotly.js has no 16-bit float array, so `frames.js` widens
an `f2` array to float32 through a table of the 65536 values and changes the dtype to
`f4`. Any other dtype that plotly writes as a list is a list in the header too. The
encoder
reads the arrays from the private `_data` and `_layout` dicts of the figure without a
copy, because each numpy copy releases the GIL and the encoder thread then waits up to
the 5 ms switch interval beside a busy analysis thread; a figure without those dicts is
read through `to_plotly_json`. `_server_config` turns permessage-deflate off: the deflate
of one 20 MB message takes 470 to 620 ms on the event loop thread. The static files are
served with `Cache-Control: no-cache`, so a page loaded from another striqt version
fetches the modules that match the server.

`iterate_sweep(resources)` calls `resources['runner'].iterate`. Every runner ends in
`actions/core.py:iterate_captures`. A dedicated acquisition thread (`striqt-acquire`)
arms the source once per capture, acquires the `burst` segments of the capture with the
stream left enabled, and puts each `AcquiredIQ` on a bounded `AcquisitionQueue` of
`source.bursts.buffers` acquisitions. The captures are `repeat_captures` of the sweep,
or the `captures=` iterable of `iterate_sweep`/`iterate_captures` when given (finite or
endless; rejected together with `loop=True` and by the Y-factor runner). The acquisition
thread advances that iterable between captures, and `iterate_captures` joins the thread
at exit, so an iterable that waits must return when the run ends. The caller's thread dequeues one acquisition per
step, runs `compute.analyze` on the acquisition dequeued at the previous step in the
foreground (GPU work stays on this thread), and submits the `sink.append` of the
acquisition before that to the thread pool. N delivered acquisitions take N + 2 steps.
The peripheral read of a capture starts with segment 0 and may run until the end of the
burst; the acquisition thread awaits it before arming the next capture, so a peripheral
exception surfaces there. Each segment refers to the read through
`AcquiredIQ.pending_extra_data` (a `PendingExtraData`: the future and the runner
`extra_data` as `override`), and `compute.analyze` copies the reference onto the
`DelayedDataset`. `compute/datasets.py:resolve_extra_data` joins the dict as
source < peripheral < runner. `ZarrCaptureSink.append` queues rows whose read is still
running and writes queued rows from the head as they become ready, so the store keeps the
acquisition order and the pipeline never waits on a peripheral inside a burst;
`SinkBase.append` blocks instead. The `extra_data` of the dataset given to `on_analyzed`
has the source and runner entries only. The fields of the action spec are the dataset
attrs.
`lib/resources.py:resident_bytes_bound` is the worst case of raw IQ resident at once,
`(buffers + 2)` times the largest read of the sweep; `open_resources` logs it at INFO on
the `sweep` logger and `check-sweep` prints it.

`source.bursts.on_gap` decides what happens when a burst cannot stay contiguous. A capture
with `burst` 1 is not a burst: the acquisition thread waits for a free queue slot, so a
sweep without bursts keeps the one-ahead pacing of acquisition and analysis. The
acquisition thread also waits for a free queue slot when the backend has no live stream,
because the samples of a read then do not depend on the time of the read.
`sources/base.py:has_live_stream(backend)` returns the `live_stream` class attribute of
the backend class, True when the class has no such attribute; `NoSource` and
`VirtualSource` (every function source and file source) set `live_stream` to False. The
rules for a full queue in the rest of this paragraph apply to a backend with a live
stream, such as a SoapySDR source. Under
`'skip'`, a segment that finds the queue full is dropped: the time grid of the burst is
kept, `burst_index` skips that segment, and the burst logs one WARNING record on the
`source` logger with the number of dropped segments in the `dropped_segments` field. A
stream overflow with `receive_retries` left re-triggers and resumes at the failed segment.
The earlier segments stand and `start_time` has one gap before that segment. Under `'except'`, a full queue
raises `AcquisitionOverrunError` and ends the run, and a stream overflow re-triggers and
restarts the burst from segment 0 after purging the segments of that burst still in the
queue. Segments already consumed by analysis stay in the output: `(capture_index,
burst_index)` can repeat with a later `start_time`. With `receive_retries` exhausted,
either mode raises. Every re-trigger, by `acquire_burst` or by the `read_retries`
wrapper around a first segment, runs `backend.prepare_retrigger` (the Soapy backend
deactivates the stream, so the next read activates it again) and advances
`Controller._retry_count`, which `_arm_spec` resets. The count is a field of the record
start log (below) and not of `AcquisitionInfo`: a coordinate of the dataset is an
independent variable of the measurement, and an event during the acquisition is a log
record. `source.bursts.trigger_on` governs the signal trigger only: `'first'`
computes the lag on the first delivered segment of a burst and applies it to the rest;
`'all'` runs the trigger on every segment. The hardware clock syncs once per burst, on
segment 0.

`specs.sequencing.loop_captures` expands `captures:` over the `Range`, `List`, and
`FrequencyBinRange` entries of `loops:`, and `repeat_captures` repeats the expanded
captures under a leading `Repeat`.

Output is written by `ZarrCaptureSink` (`lib/sinks.py`) into a zarr store that the sink
allocates at `open` from the sweep spec: one entry along `capture` per port per burst
segment of every expanded capture, or one entry per burst segment in a store with a
`port` dimension (see "The `port` dimension" below), every data variable and coordinate
at full length, and no data. The row count is `compute/datasets.py:sweep_row_count`; `burst` and
`burst_index` are `capture`-dim coordinates, and `get_looped_coords` appends
`burst_index` to the index fields of a dataset with a `burst` above 1.
`compute/datasets.py:sweep_template` builds that zero-row dataset without IQ: the axis
lengths and fixed coordinates come from the coordinate factories of the registry
(`measurement_grids` validates the spec of each measurement once, and calls the
factories once per distinct capture with the radio context of that capture), the
per-capture coordinates from the capture type and the `acquisition_info_cls` of the
source backend (`sources/base.py`), and captures with different grids are unioned per
dimension as `xr.concat(join='outer')` would. A dimension registered with
`sa.register.dimension` has no coordinate, so the store axis has the longest length over
the captures, and each capture is written from position 0 with fill (NaN for a float or
complex dtype) in the tail. `sweep_template` raises `ValueError` when 2 measurements
share such a dimension at different lengths. `analysis/lib/io.py:allocate_store` writes
the metadata and resizes the arrays. A variable is stored without compression unless the
hooks registered with the measurement are `compressible`. `compute/datasets.py:rounded_output_encoding`
replaces that rule for a measurement with a rounded output (a measurement for which
`hooks.rounds_output(spec)` returns True, which is `iq_waveform` with a
`resolution_margin` that is not None, from a source for which
`specs.structs.has_dynamic_range` is True): `sweep_template` returns the Blosc zstd
bit-shuffle encoding of `io.bitshuffle_encoding` for the variable, so the cleared
mantissa bits are not stored. The encoding is selected from `sweep.analysis` and
`sweep.source`, so the encoding is the same for every capture of the sweep.
`sa.dump` writes a dataset after the acquisition, so the encoding builders in
`analysis/lib/io.py` select the same bit-shuffle encoding for a variable with a
`mantissa_bits` attr.

The number of mantissa bits kept in a rounded output follows the dynamic range (dB) of
each acquisition, which is the ratio of the largest sample power to the noise power in
the capture bandwidth (`analysis_bandwidth` when finite, otherwise `sample_rate`).
`measurements/waveforms.py:iq_waveform_mantissa_bits`, called by
`IQWaveformHooks.output`, returns the smallest bit count with a rounding SNR (at
least `6.02 * count + 10.79` dB) that exceeds the dynamic range by `resolution_margin`.
`specs.structs.capture_dynamic_range` returns the dynamic range by the first of 4 rules
that applies:

- a calibrated Soapy acquisition: the largest value over the receiver ports of the
  calibrated power at full scale on both the real and the imaginary part (2 times the
  `power_correction`, in mW), over the noise power computed from the calibrated noise
  figure in the capture bandwidth
- a source class with `dynamic_range` (dB) and `dynamic_range_bandwidth` (Hz) in its
  `tweaks`, as the AIR-T specs in `sources/deepwave.py` have: `dynamic_range`, scaled by the ratio of
  `dynamic_range_bandwidth` to the capture bandwidth
- a source with an `int16` `transport_dtype`: 98.08 dB, the quantization SNR
  `6.02 * 16 + 1.76` dB of an ideal 16-bit converter
- otherwise: None, and the output is not rounded

The controller sets `AcquiredIQ.dynamic_range_dB` from the last 3 rules when the
acquisition is built, and `sources/soapy.py:_assign_iq_calibration` replaces the value by
the first rule when the source has a calibration file.

Each `append` writes the arrays of the
`DelayedDataset` into the chunks it completes (`ZarrSink.max_chunk_bytes` bounds a
chunk), and queues the rest. An `extra_data` variable is allocated at the first
acquisition that has the key, and `_push_extra_data` queues the fill value (NaN, NaT,
an empty string, or 0) at each acquisition without the key, e.g., after a failed
peripheral read, so the values of the variable stay at the rows of their acquisitions. `ZarrCaptureSink._update_attrs` merges only the attrs
that the measurement body returns (`_body_attrs`, with a power-form `units`
resolved) into the attrs written at open, and removes a key with a value that differs
between 2 captures or from the value written at open. Store metadata is staged in memory by
`analysis/lib/stores.py` and flushed after every acquisition for a directory store and once
at `close` for a `.zarr.zip`, which is written in place, so no store key is written
twice. `close` writes the partial chunks, trims the arrays to the rows written, and
consolidates the metadata. A row group written for a re-acquired burst segment stays in
the store (see `on_gap` above).
`Zipper` remains for the `zip-zarr` CLI.

### The `port` dimension

`compute/datasets.py:port_layout(sweep)` selects one of 2 layouts for the dataset of a
sweep, from the port patterns that `validate_sweep` accepts:

- Every capture has the same `port` tuple of 2 or more ports: the dataset has a `port`
  dimension. One acquisition is one entry along `capture`, and a data variable has the
  dims `(capture, port, ...)`.
- Every capture has one port, which may differ between captures: the dataset has no
  `port` dimension. One acquisition is one entry along `capture`, and `port` is a
  `capture` coordinate.

`from_delayed` and `ZarrCaptureSink` apply the same layout, so the stored dataset equals
the per-acquisition datasets concatenated along `capture`. A burst segment is one
acquisition in both layouts, so `burst_index` and `start_time` are `capture` coordinates.

With a `port` dimension, each coordinate has one of 3 sets of dims:

- `(port,)`: the `port` index, with the port indexes in the order of the `port` field,
  and the port descriptions returned by `port_info_coords`.
- `(capture, port)`: a capture field that an expanded capture of the sweep sets to a
  tuple (`PortLayout.per_port_fields`), and an acquisition info field with a `PerPort`
  type. A capture with one value for such a field stores the value at each port.
- `(capture,)`: every other capture field and acquisition info field.

An `extra_data` value with one entry per port (`system_noise`, `adc_headroom`,
`if_headroom`) has the dims `(capture, port)`, and a scalar has the dim `capture`. The
layout is selected from the spec and not from the `PerPort` marker of a capture field,
because `split_capture_ports` distributes every tuple-valued field. `build_capture_coords`
raises `ValueError` for a capture passed through `captures=` with another `port` tuple,
or with a tuple in a field outside `per_port_fields`.

A reader tests `'port' in ds.dims`, because a store of a multi-port sweep with one
`capture` entry per port has the layout of the dataset of a single-port sweep.
4 readers accept both layouts:

- `index_dataset` and `unstack_dataset` skip an index name that is a dimension of the
  dataset, so the default names `('start_time', 'port')` give the same unstacked
  dimensions for both layouts. A `capture` coordinate does not span `port` after the
  unstack of a dataset with a `port` dimension.
- `ZarrIQSource` takes the ports of the selection from `port` when the selection leaves
  one `capture` entry, and from `capture` otherwise. A scalar coordinate of the selected
  acquisition (`gain`) is repeated for each port in the acquisition info.
- `save_yfactor_corrections` unstacks the collected captures with `unstack_dataset`, so
  a calibration with a `port` loop over one tuple acquires the ports of the tuple in
  each pass.
- `plot-capture` and the preview of `striqt-studio` index the capture coordinates
  other than a faceted dimension. `label_by_coord` reads the label fields of one
  selected capture from the coordinates along `port` and the scalar coordinates.

`figures/util.py:query_captures` runs the `data.query` plot option of `plot-capture`
along `port` when every variable named in the query has only the `port` dimension, and
along `capture` when no named variable has the `port` dimension. The function raises
`ValueError` for a query that names variables along both dimensions
(`snr == 60 and port == 1`), or a variable with the dims `(capture, port)`.

### Timestamps and the trigger strobe

`SourceBackend.read` returns the time (ns) of the sample at ``buffers[i][offset]``. The
first read of a capture begins one lead overlap before the record, so the stamp precedes
corrected sample 0 by `lead / fs_sdr`. `read_iq` takes the stamp of the stream from the
first read that returns samples: an overflow tolerated on the first read of a first
segment (`on_overflow='ignore'`) returns no samples and no stamp. `RxStream.read`
(`sources/soapy.py`) requires ``SOAPY_SDR_HAS_TIME`` on those first samples when an
overflow preceded them, and raises `ReceiveStreamError` otherwise, because AirStack 1.0
stamps the first read after an activation alone. Each `readStream` return is a DEBUG
record on the `source` logger with the fields `stream_ret`, `stream_has_time`,
`stream_time_ns`, `stream_request`, and `stream_elapsed`; each record start is a DEBUG
record with `burst_index`, `resumed`, `retry_count`, `stream_time_ns`,
`holdoff_samples`, `start_time_ns`, and `strobe_residual_ns`, promoted to WARNING when the start is more
than one source sample from a strobe edge (`Controller._log_record_start`).
`lib/util.py:log_record` writes these records with the adapter's capture fields kept.

`Controller.read_iq` passes that stamp and `overlaps[0]` to
`sources/buffers.py:find_trigger_holdoff`, which returns the number of source samples
dropped before the record: at least the lead, plus `tweaks.transient_holdoff_time` after a
re-arm (no carryover), extended to the sample nearest the next `trigger_strobe` edge
when a strobe is set. The record start time is the stamp plus the holdoff. `sources/buffers.py:cast_iq`
copies the record and overlaps out of the host buffer from the end of the holdoff. The
`x` of the acquisition is C-contiguous and contains no holdoff sample.

Within a burst, `ReceiveBuffers.stash_carryover` keeps the trailing lead and tail of the
record of segment k and stamps the first carried sample one lead before the record of
segment k + 1. `apply` returns that stamp for segment k + 1 in place of a source read, so
segment k + 1 starts exactly one record after segment k. The carryover applies within a
burst only: `Controller._arm_spec` clears the stash at arm, and `read_iq` clears it
after the last segment. Equal consecutive captures do not carry over; only a capture with
`burst` above 1 is sample-contiguous. Under a `trigger_strobe`, every segment starts on the
strobe grid; the `duration` of a burst capture is a whole number of strobe periods, so the
next edge falls at the end of the previous record and the segments stay contiguous.

`sources/base.py:VirtualSource` keeps a synthetic clock. The clock is 0 at the first
`arm`, so corrected sample 0 of the first capture is on every strobe grid. A re-arm
continues the stream: the first read after `arm` is stamped where the previous samples
ended, and the origin of the new capture is one new-rate lead overlap later. The segments
of a burst continue the clock without a re-arm, so segment k reads the generator k
records after segment 0. `ZarrIQSource.read` stamps segment k with the store's
`start_time` less the lead, advanced by k records, so `start_time` of segment 0 stays the
time of file index 0.

### The timebase of a source

The timebase of a source states the reference of the sample timestamps. The value is
a `sa.specs.types.Timebase`, computed from the source spec with no device open by
`specs.structs.source_timebase(source)`, and has 4 values:

| Timebase | Second boundary | Label |
|---|---|---|
| `elapsed` | not aligned to a reference | time from a clock reset to 0 |
| `pps_elapsed` | PPS edge | time from a clock reset to 0 on a PPS edge |
| `host_utc` | host clock, within 0.2 s | UTC from the host clock |
| `pps_utc` | PPS edge | UTC, with the second from the host clock |

Three `SoapySource` fields set the device clock:

- `time_source` (`internal`, `external`, `gps`) selects the hardware PPS source. The
  device name of a value is `tweaks.time_source_names[value]`, or the value when the
  mapping has no entry, and likewise for `clock_source` and
  `tweaks.clock_source_names`.
- `time_epoch` (`host`, `elapsed`) selects the value set on the device clock: the
  time of the host clock, or 0.
- `time_sync_at` (`open`, `acquire`) selects when the clock is set: once in `setup`,
  or before each stream activation, which also restarts the stream.

`soapy_timebase(source)` returns `elapsed` or `pps_elapsed` for a `time_epoch` of
`elapsed`, and `host_utc` or `pps_utc` for `host`, where the `pps_` value is returned
for a `time_source` of `external` or `gps`. `sources/soapy.py:HardwareTimeSync`
dispatches on the same 2 fields:

- `host` with `internal`: `to_host_os` sets the device clock from the host clock when
  the 2 clocks differ by 0.2 s or more.
- `host` with a PPS source: `to_external_pps` waits for a PPS edge, then sets the next
  whole second of the host clock on the following edge.
- `elapsed` with `internal`: `to_zero` sets the device clock to 0.
- `elapsed` with a PPS source: `to_zero_on_pps` waits for a PPS edge, then sets 0 on
  the following edge.

Every UTC timebase takes the label of the second from the host clock, and no GNSS
lock state is read. After a reset to 0, `validate_stream_read` cannot reject a stamp
from before the reset, because that stamp is later than a valid stamp.

The other source classes declare the timebase as `default_timebase`: `elapsed` on
`FunctionSource`, and None (not known) on `MATSource` and `TDMSSource`. For a
`ZarrIQSource`, `source_timebase` returns `stored_timebase(source.path)`, the
`timebase` attr of the `start_time` coordinate of the store, so a replay has the
timebase of the recording. `stored_timebase` resolves a relative path from the
working directory and returns None for a path that does not exist.
`open_resources` changes to the directory of the spec file before a runner derives
the sweep, so a store at a path relative to the spec file is read from the open
onward, and the timebase is None when the spec is constructed from another
directory. `NoSource` has a
`timebase` field, `host_utc` by default, and the warmup sweep sets the field to the
timebase of the source of the sweep that follows.

Validation uses the timebase in 3 places:

- Spec construction rejects a `time_source` or a `clock_source` outside
  `tweaks.time_sources` or `tweaks.clock_sources`, when the tweak is not None.
  The AIR-T source specs in `lib/sources/deepwave.py` set both tweaks to `internal`
  and `external` for the AIR7101 and the AIR7201, and add `gps` for the AIR8201,
  from the device argument tables of the Deepwave product guides. Those classes
  set no device name, so the driver receives each value as written.
- Spec construction rejects a `trigger_strobe` with a `time_epoch` of `elapsed` and a
  `time_sync_at` of `acquire`, because a clock reset before each capture restarts
  the strobe grid.
- `SoapySource.setup` rejects a device name that a non-empty `listTimeSources()` or
  `listClockSources()` does not include, at `.source.time_source` or
  `.source.clock_source`, and `check-sweep` reports the error.

The `start_time` and `sweep_start_time` coordinates of a dataset have a `timebase`
attr when the timebase is known. `compute/datasets.py:_info_values` reads the 2
timestamps as `numpy.datetime64` values, because `to_dict` returns a timestamp as a
float with a spacing of 256 ns.

### The per-capture signal path

The conditioning runs in `sensor/lib/compute/corrections.py:Preprocessor`, reached
through `AcquiredIQ.preprocess` on the sensor `AcquiredIQ`
(`sensor/specs/dataclasses.py`). Each stage runs on the first call that needs the
stage and is memoized on the `Preprocessor`, one per acquisition. The preprocessor
holds the acquisition through a weak reference. A `dataclasses.replace` copy,
including the controller's `reuse_iq` copy, starts with a fresh preprocessor. The
stages, in order:

1. Resample to `sample_rate`: `_scale_only` when no resampling is needed, otherwise
   `_oaresample`, or `_resample` when `STRIQT_USE_OARESAMPLE=0`. This is the only
   stage that reads `x`, and the one that may consume `x` in place under
   `overwrite_x`. `_oaresample` writes the output into the buffer of `x` when
   `overwrite_x` is set, the design downsamples, and `x` is C-contiguous. When the
   stage output is an array other than `x`, the stage replaces `x` of the
   acquisition with a `ConsumedBuffer` (`compute/corrections.py`), so a later read
   of `x` raises.
2. Conjugate for a high-side LO. `STRIQT_IGNORE_HIGHSIDE_LO` disables the conjugation.
3. Low-pass to `analysis_bandwidth`: the response on the STFT bins inside
   `_oaresample`, or the 4001-tap FIR when `STRIQT_USE_OARESAMPLE=0` or the capture
   is not resampled, with the same band edges (`FIR_TRANSITION_BW` centered on half
   the bandwidth). The FIR runs only for a measurement registered with
   hooks that have `prefer_filtered=True`, on a finite bandwidth; `_oaresample` filters the resampled
   waveform for every measurement.
4. Trim to `duration`.
5. Run the `signal_trigger` and shift. This stage runs for a measurement registered with
   hooks that have `prefer_aligned=True`, when a trigger is set. The trigger
   measurement receives the `AcquiredIQ`, and the registry selects the input of the
   trigger with the hooks registered on the trigger. A trigger registered with hooks
   that have `prefer_aligned=True` is rejected at import.

The signal trigger is resolved once per controller. `Controller.from_sweep_spec` and
`from_source_spec(..., analysis=...)` set `ControllerConfig.signal_trigger` to the
return value of `_resolve_trigger` (`lib/controller.py`), which is
`compute.get_trigger_from_spec(source, analysis)`, or None without an analysis.
`Controller.acquire` copies that trigger to `AcquiredIQ.signal_trigger`, the only
field with the trigger: `AcquisitionInfo` has no trigger field. The acquisition
overlaps of `get_correction_overlaps` are computed at the first `acquire` of an armed
capture and kept until `_arm_spec` arms another capture.

`compute/analyze.py:analyze` takes `iq.signal_trigger`, or
`get_trigger_from_spec(iq.source_spec, options.sweep_spec.analysis)` when that field
is None, before `select_analysis` runs. `analyze` installs the trigger and
`overwrite_x` with `attach_corrections`, evaluates the measurements, and packs a
`DelayedDataset`.

`voltage_scale` puts the squared magnitude of the corrected IQ in mW when
`source.calibration` is set and in full scale (|x| = 1 at 0 dBFS) otherwise.
`AcquiredIQ.power_units` records the family (`'mW'`, `'FS'`, or `'a.u.'`) from
`SourceBackend.power_units`: `'mW'` for `SoapySource` with a calibration file and
`'FS'` without one, `'mW'` for the synthetic sources, the `power_units` spec field for
`MATSource` and `TDMSSource`, the power family of the `units` attr of the stored
`iq_waveform` for `ZarrIQSource`, and `'a.u.'` for `NoSource`. `build_dataarray`
rewrites every power `units` attr of a result and its coordinates into that family.
`ZarrCaptureSink` allocates the zarr template through
`sweep_template(..., power_units=Controller.power_units)`, and the allocated `units`
attrs equal the attrs of the appended rows.

### The host copy of the `iq_waveform` result

`DelayedDataArray.compute` copies each result from the device to the host on the thread
that runs the analysis, inside the `stage` of the measurement. `_results_as_arrays` calls
`get()` on a cupy array, which allocates a pageable numpy array for the result. A rounded
`iq_waveform` result is C-contiguous on the device, so the copy is one transfer.

The copy of a result of 100 MB or more has 2 costs on a Jetson TX2 (glibc 2.27, kernel
4.9 without transparent huge pages): the transfer, and a page fault at the first write to
each page of the host array. glibc allocates an array of that size with `mmap` and returns
the pages to the kernel when the array is freed, so the copy of each capture writes to
unmapped pages. With cupy 12.3.0, the copy of a 172 MB result takes 169 ms into an array
from `mmap` and 79 ms into an array with mapped pages.

The page faults are removed by 3 glibc allocator settings. The environment variables
for the settings are read before the interpreter starts, so they are set where the sweep
process is started:

```sh
MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=8000000000 MALLOC_TOP_PAD_=268435456
```

`MALLOC_MMAP_MAX_=0` disables allocation with `mmap`, and the other 2 variables keep
freed heap memory in the process, so a host array reuses the pages of an array that was
freed after an earlier capture. The reuse starts at the first capture after the sink has
written and released an earlier result. In a sweep of 6 identical captures (0.14 s, 2
ports, 107.52 MS/s, a 241 MB result), the `iq_waveform` stage takes about 270 ms for
captures 1 to 3 with or without the variables. For captures 4 to 6 the stage takes 130 ms
to 143 ms with the variables, compared to 266 ms to 282 ms without.

The sensor applies the settings without the variables. `Controller` calls
`waveform/lib/tuning.py:tune_compute` when it opens a source, inside the `tune compute`
stage.
`tune_compute` calls `configure_cupy` for the cupy backend, and calls
`retain_freed_heap` when `has_transparent_huge_pages` returns False, for any source.
`retain_freed_heap` sets the same 3 parameters with `mallopt` (`M_MMAP_MAX` of 0,
`M_TRIM_THRESHOLD` of -1, which disables trimming, and `M_TOP_PAD` of 268435456).
`retain_freed_heap` sets nothing in 3 cases:

- the environment has one of the 3 variables or `GLIBC_TUNABLES`, so the variables
  select other values, and `MALLOC_MMAP_MAX_=65536` restores the glibc default;
- the platform is not Linux, or the C library is not glibc;
- the kernel offers transparent huge pages
  (`/sys/kernel/mm/transparent_hugepage/enabled` selects `always` or `madvise`).

The huge-page condition limits the settings to the measured case. numpy calls
`madvise` with `MADV_HUGEPAGE` for an allocation of 4 MiB or more on Linux, which the
TX2 kernel does not support. The time of the copy on a kernel with huge pages has not
been measured. The effect of the `mallopt` calls has not been measured on a device
either; the measurements in this section were made with the variables. The test
session sets an empty `GLIBC_TUNABLES` in the root conftest, so a controller opened by
a test leaves the allocator of the session unchanged; a `--benchmark-only` run does not.

The settings apply to the whole process, to glibc only, and are not restored when the
source closes. The heap does not shrink, so the resident set is larger: 709 MB compared to
197 MB in a test that allocates only 172 MB arrays. The resident set over a long sweep has
not been measured, and neither has the reuse in a sweep with captures of several
durations.

The result is not copied into a pinned host array, because a Tegra X2 does not cache
pinned host memory on the CPU. The transfer of 172 MB into a pinned array takes 9 ms, but
a sum over the pinned array takes 398 ms, compared to 42 ms over a pageable array.

### Warmup

`prepare_compute(sweep)` runs `actions/warmup.py:warmup_sweep_for`. The result is `None`
under `options.skip_warmup` (False by default) or when
`compute/gpu.py:sweep_touches_gpu` is false. Otherwise the result is a `NoSource`
`Sweep` derived by `actions/warmup.py:derive_warmup_sweep`, and a `SweepRunner` runs
the warmup sweep before the first acquisition from the device.

cupy loads each kernel into the process at the first call that uses the kernel, from
the kernel cache on disk or from the compiler. On a Tegra X2 with cupy 12.3.0, the
first `cast_iq` and overload check in a process take 995 ms with every kernel on disk,
and 6 ms after that. A load in the acquisition thread during a burst stalls the reads
of the enabled stream, and the driver reports an overflow. The loaded kernels are
shared by every thread of the process, so the warmup serves the acquisition thread of
the sweep. The warmup therefore runs the code of an acquisition from the device with
the same dtypes and array sizes:

- **Source fields.** The warmup `NoSource` has each field of `specs.Source` and the
  `transport_dtype` of the source of the sweep, copied by field name, so a field added
  to `specs.Source` is copied. 1 field differs: `trigger_strobe` is None. `bursts` is
  copied, because `Controller.acquire_burst` waits for a free queue slot for a
  `NoSource`. `test_warmup_source_copies_the_fields_of_the_source`
  fails for a field that is neither copied nor listed as an override.
- **Capture shapes.** The warmup keeps the first expanded capture of each shape, up
  to 4. 2 captures have the same shape when they differ only in `center_frequency`,
  `gain`, `external_lo_frequency`, `burst`, or the port numbers. Any other field is
  part of the shape.
- **Burst segments.** Each warmup capture has the largest `burst` over the captures
  of its shape, limited to 2. Segment 0 runs
  the signal trigger, and segment 1 runs the carryover, the second receive buffer,
  and the reuse of the trigger shifts under `trigger_on='first'`.
- **Post-acquire step.** A source class declares the class attribute `post_acquire`,
  a function of ``(spec, iq, samples)`` for the values that the class computes from
  the samples without the device. `sources/soapy.py:post_acquire` is the overload
  check, the calibration scale, and the conjugate flags, and `SoapySource.package_iq`
  calls it. `open_warmup_resources` binds the function to the source spec of the
  sweep and sets it as `NoSource.post_acquire_hook`. A GPU step of the acquisition
  thread belongs in `post_acquire` or in `Controller.read_iq`, which the warmup also
  runs; a step in `package_iq` of a source class is not run by the warmup. A
  `calibration` path with a `{field}` template is not read in the warmup.

The binding of the warmup sweep is `warmup_binding(type(sweep_spec).controller)`,
resolved from the type of the sweep, so a `Sweep` derived from a `Cellular5GNRSweep`
has a warmup sweep. The binding has the capture, peripherals, and analysis types of
that controller. `open_warmup_resources` opens the `NoSource` controller with the
analysis of the sweep, `NoPeripherals`, and a `NoSink`.

The warmup does not cover 3 things. cuFFT plans are not cached
(`waveform/lib/tuning.py` sets the plan cache size to 0). The receive buffers of the
warmup are allocated without the transient holdoff and the strobe, and are freed
before the sweep. A fresh device allocation takes about 1 ms for 37 MB on the Tegra
X2, so the memory pool is not primed.

`tests/profiling/warmup_coverage.py SWEEP.yaml` runs a sweep and lists the kernels
loaded after the warmup, with the thread of each. A count above 0 in the
`striqt-acquire` thread names a step that the warmup does not run.

Measured on an AIR8201 on 2026-12-18, for a cellular sweep of 4 channels with `burst`
5 on 2 receiver ports: the warmup takes about 2 s and loads 157 kernels, and 7
kernels load after the warmup, each in the main thread within 5 ms. With the warmup,
0 of 20 sweeps had a stream overflow. Without the warmup, 10 of 10 sweeps had a
stream overflow in the first burst.

The warmup runs for a sweep with `burst` 1 as well. No case was found where a sweep
with `burst` 1 needs the warmup for correctness, because the kernel loads fall after
the last read of a capture. The warmup runs in the calling thread while the device
opens in the thread pool, so it shortens the sweep: for 20 captures with `burst` 1,
the median time of `sensor-sweep` was 23.5 s with the warmup and 25.4 s without (5
sweeps each, 2026-12-18).

A warmup that the process has already run is not skipped. In a process that opens the
same spec again (an Apply in `striqt-studio`), the open took 6.68 s with the warmup
and 6.67 s without, because the warmup ends before the device open does. Without the
warmup, the first preview burst after the first open took 6.1 s with one stream
overflow, compared to 2.3 s with the warmup.

A preview has no continuous mode. Each cycle acquires `capture.burst` segments, then
arms and triggers again, which restarts the stream under `time_sync_at: acquire`:
a preview of a 5-segment burst of 20 ms analyzed 20 segments in 20 s on the AIR8201.
A continuous preview is not implemented. The design that needs the fewest changes
is a bounded burst: the selected capture with `burst` raised to cover about 2 s, for a
capture with a `duration` of a whole number of `trigger_strobe` periods and
`reuse_iq` off. Each burst then ends with a clock sync and a trigger, so the drift of
the shifts under `trigger_on='first'` is bounded by the burst. An unbounded burst
(e.g., `burst: 0` in a capture of the derived preview sweep) needs a rule for 0 in
each place that reads the count (`BurstCount` has `ge=1`, the carryover stash,
`AcquisitionIndexer`, `count_acquisitions`, the warmup limit), a rejection of 0 in
`validate_sweep` for every other sweep, and a periodic trigger.

## Logging and concurrency

Loggers are `logging.LoggerAdapter`s (`analysis/lib/util.py:StriqtLogger`) registered by
bare suffix in `_logger_adapters` and fetched with `get_logger(name)`. The `'analysis'`
logger is created when `striqt.analysis` imports. The `'sweep'`, `'source'`, `'sink'`,
and `'periph'` loggers are created when `striqt.sensor.lib.util` imports. That import
also calls `show_messages(logging.INFO)` and so installs stderr handlers as an import
side effect.

The underlying loggers are named `striqt.<suffix>`, so a handler on
`logging.getLogger('striqt')` sees every one of those loggers. `log_to_file` collects the sweep log
through such a handler.

The adapter `extra` dict has the keys `capture_index`, `capture_count`, and
`capture_progress`, which the screen format prints. `sensor.lib.util.log_capture_context`
swaps the `extra` dict per capture.

`analysis.util.stage` times a block or a function and appends a `StageRecord` to
`analysis.util.collector` while the collector is enabled; the hot-path stages log nothing.
A stage constructed with `log_level` (the one-time open and setup stages) also logs one
record at that level with the elapsed time in its `stage_time` field. `iterate_captures`
drains the collector after the sink step of each capture and logs one `PERFORMANCE_INFO`
record on the `sweep` logger with the stage totals in its `stage_s` field. The custom levels
`PERFORMANCE_INFO` (15) and `PERFORMANCE_DETAIL` (12) carry timing; `log_verbosity(-1..3)`
maps the CLI `-v` count to those levels.

`log_to_file` is wired from `Sink.log_path` and `Sink.log_level` by `open_resources`.
The records are written as a JSON array, which is also valid YAML.

All of this is process-global state. Tests that touch the logging state must snapshot
and restore levels, handlers, and `extra`. The autouse `restore_logging_state` fixture
in `tests/conftest.py` does this for every test.

### Concurrency

`sensor/lib/util.py` provides the cooperative cancellation that the pipeline uses:

- `cancel_threads()` sets a global event.
- `propagate_thread_interrupts()` raises `ThreadInterruptRequest` in worker threads
  only, never in the main thread.
- `share_thread_interrupts()` clears the event on exit.

`ExceptionStack.defer()` collects exceptions from several threads. `handle()` re-raises
one exception or an `ExceptionGroup`, and interrupts yield to real errors.
`await_and_ignore` applies an `ExceptionStack` to a list of futures.

`threadpool` is a lazily created module attribute of `sensor/lib/util.py`, created on
first access through the module `__getattr__`.

`DebugOnException` prints IPython-style tracebacks (`sensor/lib/tracebacks.py`) and is
the top-level handler of the CLI.
