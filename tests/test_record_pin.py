"""A consumer pinned to the calibration it reads: from the record on disk, through the runner
and its command line, to what the run records.

The fixture runs a calibration producer and derives its record with `set_alarm_k`, as a
calibration run does. The record's digest is `calibration_compat.record_digest`, printed by
`python calibration_compat.py digest RECORD_FILE`.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import calibration_compat as cc  # noqa: E402
import observation_fixture as of  # noqa: E402
import observation_identity as oi  # noqa: E402
import set_alarm_k  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.fixture(scope='module')
def produced(tmp_path_factory):
    """A calibration record on disk, from a producer run on a fixture corpus, and a second
    seed's corpus for the consumer."""
    import run_observation_annotated as annotated
    tmp = tmp_path_factory.mktemp('record-pin')
    cal = of.build_fixture(tmp, seed=42, name='data42')
    arr = of.build_fixture(tmp, seed=43, export=cal.export, name='data43')
    with of.fixture_source(cal.export):
        annotated.run(cal.data, tmp/'calibration', seed=42, role='calibration',
                      reserved_seeds='45,46,47', acquisition='session')
    started = json.loads((tmp/'calibration'/'started.json').read_text())
    record_dir = tmp/'record'
    record_dir.mkdir()
    assert set_alarm_k.main([str(tmp/'calibration'), '--write', '--output', str(record_dir/'alarm.txt'),
                             '--base', started['base'], '--code', started['code_identity'],
                             '--seeds', '42', '--reserved-seeds', '45,46,47', '--alpha', '0.5']) == 0
    record, why = set_alarm_k.select_validated(str(record_dir/'alarm.txt'))
    assert record is not None, why
    return {'tmp': tmp, 'cal': cal, 'arr': arr, 'record': record_dir/'alarm.txt',
            'pin': cc.record_digest(record)}


def edited_copy(produced, where):
    """The record with its threshold changed, and its one stream score with it, and nothing
    else: the identity sidecar is copied unchanged, so the reader's own checks still pass."""
    where.mkdir()
    for f in produced['record'].parent.iterdir():
        shutil.copy2(f, where/f.name)
    line = (where/'alarm.txt').read_text()
    fields = set_alarm_k.parse_record(line.strip().splitlines()[-1])
    tau = fields['alarm_tau']
    line = line.replace(f' alarm_tau={tau} ', ' alarm_tau=-999.0 ', 1)
    line = line.replace(f' stream_scores={fields["stream_scores"]} ', ' stream_scores=-999.0 ', 1)
    (where/'alarm.txt').write_text(line)
    return where/'alarm.txt'


def test_the_digest_command_prints_the_reader_s_digest_of_the_record(produced):
    done = subprocess.run([sys.executable, 'calibration_compat.py', 'digest', str(produced['record'])],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == produced['pin']


def test_an_edited_record_read_from_disk_is_refused_by_the_runner_before_any_output(produced):
    """The edited record passes the reader's checks, so only the pin stops it: the runner
    refuses it at entry, and no run directory is created."""
    import run_observation_annotated as annotated
    edited = edited_copy(produced, produced['tmp']/'edited')
    record, why = set_alarm_k.select_validated(str(edited))
    assert record is not None and record['alarm_tau'] == '-999.0', why
    assert cc.record_digest(record) != produced['pin']
    out = produced['tmp']/'refused'
    with of.fixture_source(produced['cal'].export):
        with pytest.raises(oi.IdentityError, match='not the record this run was launched to read'):
            annotated.run(produced['arr'].data, out, calibration=edited, seed=43, role='arrival',
                          acquisition='session', record_digest=produced['pin'])
    assert not out.exists()


def test_the_command_line_forwards_the_pin(produced):
    """`--record-digest` reaches the entry check: the same edited record, run through the
    runner's own command line, is refused and leaves no run directory."""
    edited = edited_copy(produced, produced['tmp']/'edited-cli')
    out = produced['tmp']/'refused-cli'
    script = ('import runpy, sys\n'
              'import observation_fixture as of\n'
              'with of.fixture_source(sys.argv[1]):\n'
              '    sys.argv = ["run_observation_annotated.py"] + sys.argv[2:]\n'
              '    runpy.run_path("run_observation_annotated.py", run_name="__main__")\n')
    done = subprocess.run(
        [sys.executable, '-c', script, str(produced['cal'].export),
         '--data', str(produced['arr'].data), '--output', str(out), '--role', 'arrival',
         '--seed', '43', '--calibration', str(edited), '--record-digest', produced['pin']],
        cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert done.returncode != 0
    assert 'not the record this run was launched to read' in done.stderr, done.stderr[-2000:]
    assert not out.exists()


def test_a_pinned_run_reads_its_record_and_records_the_digest(produced):
    import run_observation_annotated as annotated
    out = produced['tmp']/'arrival'
    with of.fixture_source(produced['cal'].export):
        annotated.run(produced['arr'].data, out, calibration=produced['record'], seed=43,
                      role='arrival', acquisition='session', record_digest=produced['pin'])
    started = json.loads((out/'started.json').read_text())
    assert started['calibration_record_digest'] == produced['pin']
    assert (out/'complete.json').is_file()
