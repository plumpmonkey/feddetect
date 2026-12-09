"""Shared test configuration: the repository on the import path and TensorFlow configured once."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# TensorFlow is configured here, at collection, before any test module imports it. The
# observation runners require the configuration `configure_tf` sets, CPU only with both
# thread pools at two, and refuse a process TensorFlow was initialised in before it could
# be reached (`run_observation_annotated.require_configured_tf`). Tests that enter a
# runner's `run()` in this process therefore need the process to hold that configuration,
# which is also what a real run and `preflight_observation.main` give themselves. It makes
# the suite's own TensorFlow behaviour the same on a machine with a GPU and one without.
from training import configure_tf  # noqa: E402

configure_tf()


def pytest_addoption(parser):
    parser.addoption('--require-realdata', action='store_true',
                     help='fail, rather than skip, a realdata test whose data is absent')


def _required(config):
    return config.getoption('--require-realdata')


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """With --require-realdata, a realdata test that skipped is reported as failed."""
    outcome = yield
    report = outcome.get_result()
    if report.skipped and _required(item.config) and item.get_closest_marker('realdata'):
        report.outcome = 'failed'
        report.longrepr = f'realdata test skipped under --require-realdata: {report.longrepr}'


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """With --require-realdata, a module that skips itself at collection is reported as
    failed: only realdata modules skip at collection."""
    outcome = yield
    report = outcome.get_result()
    if report.skipped and _required(collector.config):
        report.outcome = 'failed'
        report.longrepr = f'module skipped under --require-realdata: {report.longrepr}'


@pytest.fixture
def fixture_configuration(tmp_path_factory):
    """`observation_protocol.configuration` reads the tracked fixture configuration rather
    than the production export's, for tests that build a manifest by hand."""
    import observation_fixture as of
    with of.fixture_source(of.config_export(tmp_path_factory.mktemp('config-export'))):
        yield
