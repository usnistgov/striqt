"""striqt.cli.sensor_sweep: the logging callbacks of the sweep CLI

The tests assert record counts and levels, not message text.
"""

from __future__ import annotations

import logging
import types

import click
import pytest
from soapy_factories import soapy_capture
from sweep_strategies import (
    RecordingPrompt,
    air_sweep,
    make_delayed,
    spectrogram_result,
)

import striqt.sensor as ss
from striqt.cli import sensor_sweep
from striqt.cli._spec import binding_name, read_spec_or_exit
from striqt.cli.sensor_sweep import log_overloads, log_spectrogram_snr

AIR = ss.bindings.air7101b
CAPTURE = soapy_capture(port=(0, 1), center_frequency=(1e9, 2e9), gain=0.0)


def delayed(extra_data, calibration=None):
    sweep = air_sweep(CAPTURE, calibration=calibration)
    return make_delayed(extra_data, sweep=sweep, capture=CAPTURE)


# %% log_overloads


def test_log_overloads_warns_once_for_an_overload(caplog):
    with caplog.at_level(logging.DEBUG, logger='striqt.analysis'):
        log_overloads(delayed({'adc_headroom': (-1.0, 3.0)}))
    assert [r.levelno for r in caplog.records] == [logging.WARNING]


def test_log_overloads_is_silent_without_an_overload(caplog):
    with caplog.at_level(logging.DEBUG, logger='striqt.analysis'):
        log_overloads(delayed({'adc_headroom': (1.0, 3.0)}))
    assert caplog.records == []


# %% log_spectrogram_snr


def resources(calibration):
    dd = delayed({}, calibration)
    return {
        'sweep_spec': dd.config.sweep_spec,
        'source': types.SimpleNamespace(source_id='beef'),
        'format_path': None,
    }


def test_log_spectrogram_snr_logs_one_info_record_per_port(calibration_nc, caplog):
    cache = types.SimpleNamespace(name='_cached_spectrogram')
    with caplog.at_level(logging.DEBUG, logger='striqt.analysis'):
        log_spectrogram_snr(
            resources(calibration_nc),
            cache,
            CAPTURE,
            spectrogram_result(shape=(2, 4, 8)),
        )
    assert [r.levelno for r in caplog.records] == [logging.INFO, logging.INFO]


def test_log_spectrogram_snr_is_silent_for_another_cache(calibration_nc, caplog):
    cache = types.SimpleNamespace(name='ssb_iq_cache')
    with caplog.at_level(logging.DEBUG, logger='striqt.analysis'):
        log_spectrogram_snr(
            resources(calibration_nc),
            cache,
            CAPTURE,
            spectrogram_result(shape=(2, 4, 8)),
        )
    assert caplog.records == []


# %% _spec.read_spec_or_exit


def test_read_spec_or_exit_returns_the_spec_of_read_spec(synthetic_spec_path):
    assert read_spec_or_exit(synthetic_spec_path) == ss.read_spec(synthetic_spec_path)

    spec = read_spec_or_exit(synthetic_spec_path, output_path='elsewhere/run')
    assert spec == ss.read_spec(synthetic_spec_path, output_path='elsewhere/run')
    assert spec.sink.path == 'elsewhere/run'


def test_read_spec_or_exit_raises_a_click_exception_for_another_suffix(tmp_path):
    with pytest.raises(click.ClickException):
        read_spec_or_exit(tmp_path / 'spec.txt')


@pytest.mark.parametrize(
    'extensions',
    [
        {'import_path': '../nope', 'import_name': 'missing_ext'},
        {'import_path': '.', 'import_name': 'missing_ext'},
    ],
    ids=['missing_directory', 'missing_module'],
)
def test_read_spec_or_exit_raises_a_click_exception_for_a_failed_extension(
    tmp_path, isolated_extension_import, extensions
):
    import yaml

    tree = {'binding': 'single_tone', 'extensions': extensions}
    path = tmp_path / 'spec.yaml'
    path.write_text(yaml.safe_dump(tree))

    with pytest.raises(click.ClickException):
        read_spec_or_exit(path)


# %% _spec.binding_name


def test_binding_name_of_a_deployed_spec_is_the_name_of_its_plan_class():
    from conftest import SITE_DIR

    deployed = read_spec_or_exit(SITE_DIR / 'site-captures.yaml')
    assert isinstance(deployed, ss.specs.DeployedCapturePlan)
    plan = ss.specs.action.resolve_source_entry(deployed, None, 'bench-jetson')

    # the `binding` key of both files is `site_single_tone`
    assert binding_name(deployed) == binding_name(plan) == 'site_single_tone'
    assert binding_name(read_spec_or_exit(SITE_DIR / 'site-cpu.yaml')) == (
        'site_single_tone'
    )


# %% run


def test_run_sets_the_prompt_on_the_callbacks(monkeypatch, synthetic_spec_path):
    seen = {}

    class FakeManager:
        def set_callbacks(self, callbacks):
            seen['callbacks'] = callbacks
            raise _Stop

    monkeypatch.setattr(ss, 'open_resources', lambda spec, path: FakeManager())
    prompt = RecordingPrompt('y')

    with pytest.raises(_Stop):
        sensor_sweep.run(synthetic_spec_path, prompt=prompt)

    callbacks = seen['callbacks']
    assert callbacks.prompt is prompt
    assert callbacks.on_source_opened is None


class _Stop(Exception):
    pass
