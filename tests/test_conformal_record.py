"""
The conformal record of procedure version 2, derived by `set_alarm_k.py` from finished runs on
disk: the threshold at the declared rank of the runs' stream scores, a level the run count must
support, every monitoring round scored, one procedure only, producers that stop after their
monitoring horizon, and a reader that recomputes the threshold it is given.

    python -m pytest tests/test_conformal_record.py
"""
import json
import math
import pickle
from pathlib import Path
from types import SimpleNamespace

import yaml

import regional_evidence as rev
import set_alarm_k
from test_set_alarm_k import (BASE, CLIENTS, MONITORING, T0, run_dir, run_script)

SEEDS = list(range(60, 79))
ROUNDS_FULL = T0 + MONITORING + 7          # the declared final round; a producer stops earlier
DECL = ('--base', BASE, '--seeds', ','.join(map(str, SEEDS)), '--reserved-seeds', '45,46,47',
        '--partition', 'STRATIFIED', '--rounds', str(ROUNDS_FULL), '--clients', str(CLIENTS))


def v2_run(tmp_path, seed, score, missing_round=None, all_inf=False, stop=True):
    """A version-2 producer: the regional-tests configuration, a region-window score recorded
    in every round, and reports through its monitoring horizon only when it stopped there."""
    d = Path(run_dir(tmp_path, f's{seed}', seed, rounds=ROUNDS_FULL, reserved_recorded='45,46,47'))
    cfg = yaml.safe_load((d / 'config.yaml').read_text())
    ann = cfg['annotation']
    ann.pop('alarm_k', None)
    ann.pop('alarm_k_local', None)
    ann['evidence'] = rev.EvidenceSettings().as_dict()
    ann['stream']['post_stream_rounds'] = ROUNDS_FULL - T0 - MONITORING
    (d / 'config.yaml').write_text(yaml.safe_dump(cfg))
    last = T0 + MONITORING if stop else ROUNDS_FULL
    series = []
    for r in range(1, last + 1):
        if r == missing_round:
            continue
        if r <= T0 or all_inf:
            series.append((r, math.inf))
        else:
            # the run's smallest score falls in its middle round, the others above it
            series.append((r, score if r == T0 + MONITORING // 2 else score + 0.5))
    with open(d / 'history.pkl', 'wb') as fh:
        pickle.dump(SimpleNamespace(metrics_centralized={'ann_score_min': series}), fh)
    if stop:
        for r in range(last + 1, ROUNDS_FULL + 1):
            (d / 'annotation' / f'reports_round_{r}.json').unlink()
    (d / 'complete.json').write_text(json.dumps({'rounds': last, 'final_round': ROUNDS_FULL,
                                                 'stopped_after_monitoring': stop}))
    return str(d)


def scores_for(n):
    return [-2.0 - 0.1 * i for i in range(n)]


def nineteen(tmp_path, **kw):
    return [v2_run(tmp_path, s, sc, **kw) for s, sc in zip(SEEDS, scores_for(len(SEEDS)))]


def record(tmp_path):
    return set_alarm_k.select_validated(tmp_path / 'alarm_k.txt')


def test_nineteen_producers_set_the_threshold_at_their_smallest_stream_score(tmp_path):
    assert run_script(tmp_path, nineteen(tmp_path), *DECL, '--alpha', '0.05') == 0
    fields, why = record(tmp_path)
    assert why == '', why
    assert fields['recipe'] == 'conformal' and fields['k'] == '19' and fields['rank'] == '1'
    assert float(fields['alarm_tau']) == min(scores_for(19))
    assert [float(v) for v in fields['stream_scores'].split(',')] == scores_for(19)
    assert set_alarm_k.threshold_problems(fields) == []


def test_the_level_is_required_and_must_be_supported_by_the_run_count(tmp_path):
    dirs = nineteen(tmp_path)
    assert run_script(tmp_path, dirs, *DECL) == 2
    nine = dirs[:9]
    decl = list(DECL)
    decl[decl.index('--seeds') + 1] = ','.join(map(str, SEEDS[:9]))
    assert run_script(tmp_path, nine, *decl, '--alpha', '0.05') == 2
    assert run_script(tmp_path, nine, *decl, '--alpha', '0.10') == 0


def test_a_monitoring_round_without_a_score_is_an_incomplete_run(tmp_path):
    dirs = nineteen(tmp_path)
    dirs[3] = v2_run(tmp_path / 'bad', SEEDS[3], -2.3, missing_round=T0 + 5)
    assert run_script(tmp_path, dirs, *DECL, '--alpha', '0.05') == 2


def test_a_run_that_scored_nothing_keeps_its_place_as_plus_infinity(tmp_path):
    dirs = nineteen(tmp_path)
    dirs[0] = v2_run(tmp_path / 'quiet', SEEDS[0], -2.0, all_inf=True)
    assert run_script(tmp_path, dirs, *DECL, '--alpha', '0.05') == 0
    fields, why = record(tmp_path)
    assert why == '' and fields['stream_scores'].split(',')[0] == 'inf'
    assert float(fields['alarm_tau']) == min(scores_for(19)[1:])


def test_a_threshold_that_would_be_plus_infinity_is_refused(tmp_path):
    dirs = [v2_run(tmp_path, s, -2.0, all_inf=True) for s in SEEDS]
    assert run_script(tmp_path, dirs, *DECL, '--alpha', '0.05') == 2


def test_a_score_series_is_read_by_its_exact_name_once_per_round(tmp_path):
    dirs = nineteen(tmp_path)
    d = Path(dirs[2])
    with open(d / 'history.pkl', 'rb') as fh:
        hist = pickle.load(fh)
    series = hist.metrics_centralized.pop('ann_score_min')
    hist.metrics_centralized['ann_score_min_not_the_score'] = series
    with open(d / 'history.pkl', 'wb') as fh:
        pickle.dump(hist, fh)
    assert run_script(tmp_path, dirs, *DECL, '--alpha', '0.05') == 2
    hist.metrics_centralized = {'ann_score_min': series + [series[T0 + 2]]}      # a repeated round
    with open(d / 'history.pkl', 'wb') as fh:
        pickle.dump(hist, fh)
    assert run_script(tmp_path, dirs, *DECL, '--alpha', '0.05') == 2
    hist.metrics_centralized = {'ann_score_min': [(r, math.nan if r == T0 + 2 else z) for r, z in series]}
    with open(d / 'history.pkl', 'wb') as fh:
        pickle.dump(hist, fh)
    assert run_script(tmp_path, dirs, *DECL, '--alpha', '0.05') == 2


def test_a_producer_without_its_completion_record_is_refused(tmp_path):
    dirs = nineteen(tmp_path)
    (Path(dirs[4]) / 'complete.json').unlink()
    assert run_script(tmp_path, dirs, *DECL, '--alpha', '0.05') == 2
    dirs = nineteen(tmp_path / 'again')
    (Path(dirs[4]) / 'failed.json').write_text('{}')
    assert run_script(tmp_path / 'again', dirs, *DECL, '--alpha', '0.05') == 2


def test_a_full_length_producer_is_as_good_as_one_that_stopped(tmp_path):
    dirs = nineteen(tmp_path)
    dirs[5] = v2_run(tmp_path / 'full', SEEDS[5], scores_for(19)[5], stop=False)
    assert run_script(tmp_path, dirs, *DECL, '--alpha', '0.05') == 0


def test_procedures_are_not_mixed(tmp_path):
    dirs = nineteen(tmp_path)
    dirs[0] = run_dir(tmp_path / 'v1', 's60', 60, rounds=ROUNDS_FULL)
    assert run_script(tmp_path, dirs, *DECL, '--alpha', '0.05') == 2


def test_a_threshold_edited_after_writing_is_refused_by_the_reader(tmp_path):
    assert run_script(tmp_path, nineteen(tmp_path), *DECL, '--alpha', '0.05') == 0
    path = tmp_path / 'alarm_k.txt'
    line = path.read_text().strip()
    tau = dict(t.partition('=')[::2] for t in line.split()[1:])['alarm_tau']
    path.write_text(line.replace(f'alarm_tau={tau}', 'alarm_tau=-1.0') + '\n')
    fields, why = set_alarm_k.select_validated(path)
    assert fields is None and 'alarm_tau' in why


def test_the_completion_record_has_to_say_how_the_producer_finished(tmp_path):
    base = nineteen(tmp_path)
    bad = {'no stop declaration': {'rounds': T0 + MONITORING},
           'wrong final round': {'rounds': T0 + MONITORING, 'final_round': -999,
                                 'stopped_after_monitoring': True},
           'stopped but ran on': {'rounds': 999999, 'final_round': ROUNDS_FULL,
                                  'stopped_after_monitoring': True},
           'full but short': {'rounds': T0 + MONITORING, 'final_round': ROUNDS_FULL,
                              'stopped_after_monitoring': False},
           'not a count': {'rounds': 'many', 'final_round': ROUNDS_FULL,
                           'stopped_after_monitoring': True}}
    for why, record in bad.items():
        (Path(base[7]) / 'complete.json').write_text(json.dumps(record))
        assert run_script(tmp_path, base, *DECL, '--alpha', '0.05') == 2, why
    (Path(base[7]) / 'complete.json').write_text(json.dumps(
        {'rounds': T0 + MONITORING, 'final_round': ROUNDS_FULL, 'stopped_after_monitoring': True}))
    assert run_script(tmp_path, base, *DECL, '--alpha', '0.05') == 0


def test_scores_above_zero_and_fractional_rounds_are_refused(tmp_path):
    dirs = nineteen(tmp_path)
    d = Path(dirs[1])
    with open(d / 'history.pkl', 'rb') as fh:
        hist = pickle.load(fh)
    series = hist.metrics_centralized['ann_score_min']
    for broken in ([(r, 1.0 if r > T0 else z) for r, z in series],
                   [(r + 0.9 if r == T0 + 2 else r, z) for r, z in series]):
        hist.metrics_centralized = {'ann_score_min': broken}
        with open(d / 'history.pkl', 'wb') as fh:
            pickle.dump(hist, fh)
        assert run_script(tmp_path, dirs, *DECL, '--alpha', '0.05') == 2
    import regional_evidence as rev_
    import pytest
    with pytest.raises(ValueError):
        rev_.conformal_threshold([1.0] * 19, 0.05)


def test_only_a_producer_may_stop_after_monitoring_and_is_refused_before_any_output(tmp_path):
    import pytest
    import run_observation_annotated as annotated
    out = tmp_path / 'never'
    with pytest.raises(ValueError, match='only an observational producer'):
        annotated.run(tmp_path / 'no-corpus', out, seed=45, role='control',
                      stop_after_monitoring=True)
    assert not out.exists()


def test_only_a_complete_producer_that_scored_nothing_is_quiet(tmp_path):
    quiet = Path(v2_run(tmp_path, 60, -2.0, all_inf=True))
    assert set_alarm_k.quiet_producer(quiet)
    scored = Path(v2_run(tmp_path, 61, -2.0))
    assert not set_alarm_k.quiet_producer(scored)
    empty = Path(v2_run(tmp_path, 62, -2.0, all_inf=True))
    with open(empty / 'history.pkl', 'wb') as fh:
        pickle.dump(SimpleNamespace(metrics_centralized={}), fh)     # no score series at all
    assert not set_alarm_k.quiet_producer(empty)
    failed = Path(v2_run(tmp_path, 63, -2.0, all_inf=True))
    (failed / 'failed.json').write_text('{}')
    assert not set_alarm_k.quiet_producer(failed)
    # every check the record builder makes of one run, not only its scores
    short = Path(v2_run(tmp_path, 64, -2.0, all_inf=True))
    (short / 'annotation' / f'reports_round_{T0 + 3}.json').unlink()          # a missing report
    assert not set_alarm_k.quiet_producer(short)
    moved = Path(v2_run(tmp_path, 65, -2.0, all_inf=True))
    text = (moved / 'machine.txt').read_text().replace('code_at_end=c0de00000001', 'code_at_end=other')
    (moved / 'machine.txt').write_text(text)                                    # code changed mid-run
    assert not set_alarm_k.quiet_producer(moved)
    loud = Path(v2_run(tmp_path, 66, -2.0, all_inf=True))
    (loud / 'started.json').write_text(json.dumps(
        {'condition': 'fixture-stratified10', 'num_classes': 8, 'feedback': 'intervening'}))
    assert not set_alarm_k.quiet_producer(loud)                                 # not a producer
    assert set_alarm_k.quiet_producer(quiet, '45,46,47') and not set_alarm_k.quiet_producer(quiet, '60')
