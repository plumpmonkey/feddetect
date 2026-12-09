"""
Shared references: the sufficient statistics a site
releases, the batch rule that survives version changes, retries and restarts, attack-only
publication with Benign never pooled, the server's pooling and its publication and
republication rules, and a client adopting a published reference with its own threshold.

    python -m pytest tests/test_lifecycle_shared.py
"""
import json
import os

import numpy as np
import pytest

from annotation import (AnnotationLedger, ReferenceStats, SharedReference, load_moments,
                        load_shared_reference, save_moments, save_shared_reference)
from lifecycle import (LifecycleSettings, moment_report, moment_samples, pool_moments,
                       publish_shared, should_publish)

ST = LifecycleSettings.from_config({})
D = 46


def feats(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0.0, 1.0, size=(n // 3, D)),
                           rng.normal(5.0, 2.0, size=(n // 3, D)),
                           rng.normal(-4.0, 1.5, size=(n - 2 * (n // 3), D))]).astype(np.float32)


def ledger_at(tmp_path, name='l.json'):
    return AnnotationLedger(str(tmp_path / name))


def add(ledger, idx, cls, server_round, use='fit', version=1):
    idx = np.asarray(idx)
    ledger.add(idx, np.full(len(idx), cls), server_round, 'regioncal', [use] * len(idx),
               version=version, purpose='evidence')


# ----------------------------------------------------------------------------- the statistics
def test_the_statistics_are_sums_so_two_sites_add_to_one_sample_set():
    X = feats(600, 1)
    a, b = X[:250], X[250:]
    na, sa, Sa = ReferenceStats.moments(a)
    nb, sb, Sb = ReferenceStats.moments(b)
    mean, cov = ReferenceStats.from_moments(na + nb, sa + sb, Sa + Sb, 0.05)
    whole_mean, whole_cov = ReferenceStats.from_moments(*ReferenceStats.moments(X), 0.05)
    assert np.allclose(mean, whole_mean)
    assert np.allclose(cov, whole_cov)
    assert np.allclose(mean, X.astype(np.float64).mean(0))


def test_the_pooled_covariance_is_exactly_the_estimator_add_class_uses():
    """The convention is the sample covariance, the scatter about the mean over n - 1,
    which is what `np.cov` gives `add_class`. A pooled reference and a locally fitted one
    are compared against the same threshold and blended with the same tied covariance, so
    they must be the same estimator, exactly."""
    for n in (30, 300):
        X = feats(n, 2).astype(np.float64)
        _, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X), 0.05)
        direct = np.cov(X - X.mean(0), rowvar=False)
        direct = 0.95 * direct + 0.05 * (np.trace(direct) / D) * np.eye(D)
        assert np.allclose(cov, direct, rtol=1e-10, atol=1e-10), n


def test_the_population_form_would_differ_by_the_bessel_correction():
    # the statistics give the population covariance directly; at the batch minimum the two
    # differ by about 3%
    X = feats(30, 4).astype(np.float64)
    n, total, second = ReferenceStats.moments(X)
    _, sample = ReferenceStats.from_moments(n, total, second, 0.0)
    mean = total / n
    population = second / n - np.outer(mean, mean)
    assert np.allclose(sample, population * n / (n - 1))
    assert not np.allclose(sample, population, rtol=1e-3)


def test_the_report_covers_the_fitting_labels_and_the_version_each_was_drawn_under(tmp_path):
    ledger = ledger_at(tmp_path)
    add(ledger, np.arange(0, 20), 2, 5, 'fit', version=1)
    add(ledger, np.arange(20, 35), 2, 7, 'fit', version=2)
    add(ledger, np.arange(35, 45), 2, 7, 'val', version=2)      # validation is not fitting evidence
    idx, versions = moment_samples(ledger, 2)
    assert len(idx) == 35 and sorted(np.unique(versions).tolist()) == [1, 2]
    assert int((versions == 1).sum()) == 20 and int((versions == 2).sum()) == 15


# ----------------------------------------------------------------------------- the batch rule
def test_a_residual_batch_below_the_threshold_stays_unpublished(tmp_path):
    X, ledger = feats(), ledger_at(tmp_path)
    add(ledger, np.arange(0, 29), 2, 5)
    assert moment_report(X, ledger, [2], 0, 30, {}, 5) == {}
    add(ledger, np.arange(29, 30), 2, 6)
    out = moment_report(X, ledger, [2], 0, 30, {}, 6)
    assert set(out) == {2} and out[2]['n'] == 30


def test_each_later_report_must_add_a_whole_batch(tmp_path):
    X, ledger = feats(), ledger_at(tmp_path)
    add(ledger, np.arange(0, 30), 2, 5)
    first = moment_report(X, ledger, [2], 0, 30, {}, 5)
    add(ledger, np.arange(30, 55), 2, 7)
    assert moment_report(X, ledger, [2], 0, 30, first, 7) == {}     # 25 more is not a batch
    add(ledger, np.arange(55, 62), 2, 9)
    second = moment_report(X, ledger, [2], 0, 30, first, 9)
    assert second[2]['n'] == 62


def test_a_report_is_cumulative_and_replaces_its_predecessor(tmp_path):
    X, ledger = feats(), ledger_at(tmp_path)
    add(ledger, np.arange(0, 30), 2, 5, version=1)
    first = moment_report(X, ledger, [2], 0, 30, {}, 5)
    add(ledger, np.arange(30, 70), 2, 9, version=2)
    second = moment_report(X, ledger, [2], 0, 30, first, 9)
    # the second report covers every sample, not only the new ones, so the server never
    # adds one twice however it combines the reports it holds
    assert second[2]['n'] == 70
    whole = ReferenceStats.moments(X[np.arange(0, 70)])
    assert np.allclose(second[2]['sum'], whole[1])
    assert second[2]['versions'] == {'1': 30, '2': 40}


def test_a_version_change_neither_resets_the_requirement_nor_duplicates_a_contribution(tmp_path):
    X, ledger = feats(), ledger_at(tmp_path)
    add(ledger, np.arange(0, 30), 2, 5, version=1)
    first = moment_report(X, ledger, [2], 0, 30, {}, 5)
    add(ledger, np.arange(30, 40), 2, 7, version=2)      # a new version, ten more samples
    assert moment_report(X, ledger, [2], 0, 30, first, 7) == {}
    add(ledger, np.arange(40, 60), 2, 9, version=3)
    third = moment_report(X, ledger, [2], 0, 30, first, 9)
    assert third[2]['n'] == 60 and third[2]['versions'] == {'1': 30, '2': 10, '3': 20}


def test_a_restart_reads_what_was_released_and_does_not_release_it_again(tmp_path):
    X, ledger = feats(), ledger_at(tmp_path)
    add(ledger, np.arange(0, 40), 2, 5)
    first = moment_report(X, ledger, [2], 0, 30, {}, 5)
    save_moments(str(tmp_path), 3, first)
    ledger.save()
    # the run stops and starts again: the ledger and the released report are both on disk
    again = load_moments(str(tmp_path), 3)
    assert again[2]['n'] == 40
    assert moment_report(X, ledger_at(tmp_path), [2], 0, 30, again, 8) == {}


def test_a_retry_of_the_same_round_releases_nothing_new(tmp_path):
    X, ledger = feats(), ledger_at(tmp_path)
    add(ledger, np.arange(0, 35), 2, 5)
    first = moment_report(X, ledger, [2], 0, 30, {}, 5)
    assert moment_report(X, ledger, [2], 0, 30, first, 5) == {}


# ----------------------------------------------------------------------------- what is pooled
def test_benign_is_never_pooled(tmp_path):
    X, ledger = feats(), ledger_at(tmp_path)
    add(ledger, np.arange(0, 100), 0, 5)          # Benign, in quantity
    add(ledger, np.arange(100, 140), 2, 5)
    out = moment_report(X, ledger, [0, 2], 0, 30, {}, 5)
    assert set(out) == {2}, "Benign describes a site's own normal traffic and is never shared"


def test_the_initial_attack_classes_report_their_historical_rows_at_version_zero(tmp_path):
    X, ledger = feats(), ledger_at(tmp_path)
    historical = {1: np.arange(200, 260)}         # class 1 is known from the start
    out = moment_report(X, ledger, [0, 1], 0, 30, {}, 3, historical)
    assert set(out) == {1} and out[1]['n'] == 60
    assert out[1]['versions'] == {'0': 60}
    assert np.allclose(out[1]['sum'], ReferenceStats.moments(X[historical[1]])[1])


def test_historical_rows_and_annotated_labels_are_one_cumulative_report(tmp_path):
    X, ledger = feats(), ledger_at(tmp_path)
    add(ledger, np.arange(0, 40), 1, 6, version=2)
    out = moment_report(X, ledger, [1], 0, 30, {}, 6, {1: np.arange(200, 230)})
    assert out[1]['n'] == 70 and out[1]['versions'] == {'0': 30, '2': 40}


# ----------------------------------------------------------------------------- pooling
def report_of(X, idx, cls, versions=None, server_round=5):
    n, total, second = ReferenceStats.moments(X[idx])
    return {'cls': cls, 'n': n, 'sum': total.tolist(), 'second': second.tolist(),
            'versions': versions or {'1': n}, 'round': server_round}


def test_the_pool_equals_the_statistics_of_the_concatenated_samples():
    X = feats(600, 7)
    a, b, c = np.arange(0, 60), np.arange(60, 130), np.arange(130, 170)
    reports = {'0': {2: report_of(X, a, 2)}, '1': {2: report_of(X, b, 2)},
               '2': {2: report_of(X, c, 2)}}
    pooled = pool_moments(reports, 0.05)[2]
    whole_mean, whole_cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[np.arange(0, 170)]), 0.05)
    assert pooled['n'] == 170
    assert np.allclose(pooled['mean'], whole_mean)
    assert np.allclose(pooled['cov'], whole_cov)
    assert pooled['contributors'] == {'0': 60, '1': 70, '2': 40}


def test_the_pool_keeps_the_versions_each_site_drew_under():
    X = feats(600, 8)
    reports = {'0': {2: report_of(X, np.arange(0, 40), 2, {'0': 10, '1': 30})},
               '3': {2: report_of(X, np.arange(40, 80), 2, {'2': 40})}}
    pooled = pool_moments(reports, 0.05)[2]
    assert pooled['versions'] == {'0': {'0': 10, '1': 30}, '3': {'2': 40}}


def test_pooling_a_replaced_report_does_not_double_count():
    X = feats(600, 9)
    early = {'0': {2: report_of(X, np.arange(0, 40), 2)}}
    later = {'0': {2: report_of(X, np.arange(0, 90), 2)}}      # cumulative, replacing
    assert pool_moments(early, 0.05)[2]['n'] == 40
    assert pool_moments(later, 0.05)[2]['n'] == 90             # not 130


# ----------------------------------------------------------------------------- publication
def published(n, contributors, server_round=6):
    return SharedReference(cls=2, n=n, mean=[0.0] * D, cov=[[0.0] * D] * D,
                           contributors=contributors, versions={}, published_round=server_round)


def test_a_first_publication_needs_the_minimum_from_one_or_more_sites():
    assert should_publish({'n': 29, 'contributors': {'0': 29}}, None, 30, 30) is False
    assert should_publish({'n': 30, 'contributors': {'0': 30}}, None, 30, 30) is True
    # a single contributing site is enough for a first publication
    assert should_publish({'n': 40, 'contributors': {'3': 40}}, None, 30, 30) is True


def test_a_republication_needs_a_batch_more_or_a_new_site():
    standing = published(40, {'0': 40})
    assert should_publish({'n': 60, 'contributors': {'0': 60}}, standing, 30, 30) is False
    assert should_publish({'n': 70, 'contributors': {'0': 70}}, standing, 30, 30) is True
    assert should_publish({'n': 45, 'contributors': {'0': 40, '1': 5}}, standing, 30, 30) is True


def test_publication_writes_the_record_the_attribution_reads(tmp_path):
    X = feats(600, 11)
    reports = {'0': {2: report_of(X, np.arange(0, 40), 2, {'1': 40})},
               '5': {2: report_of(X, np.arange(40, 80), 2, {'2': 40})}}
    pooled = pool_moments(reports, 0.05)
    out = publish_shared(pooled, str(tmp_path), 30, 30, 9, load_shared_reference, save_shared_reference)
    assert [r.cls for r in out] == [2]
    back = load_shared_reference(str(tmp_path), 2)
    assert back.n == 80 and back.published_round == 9
    assert back.contributors == {'0': 40, '5': 40}
    assert back.versions == {'0': {'1': 40}, '5': {'2': 40}}
    mean, cov = back.arrays()
    assert mean.shape == (D,) and cov.shape == (D, D)
    # a second call with the same pool publishes nothing further
    assert publish_shared(pooled, str(tmp_path), 30, 30, 10, load_shared_reference,
                          save_shared_reference) == []


def test_two_publications_of_one_class_are_separate_revisions(tmp_path):
    X = feats(600, 12)
    first = pool_moments({'0': {2: report_of(X, np.arange(0, 40), 2)}}, 0.05)
    publish_shared(first, str(tmp_path), 30, 30, 6, load_shared_reference, save_shared_reference)
    a = load_shared_reference(str(tmp_path), 2)
    second = pool_moments({'0': {2: report_of(X, np.arange(0, 90), 2)}}, 0.05)
    publish_shared(second, str(tmp_path), 30, 30, 11, load_shared_reference, save_shared_reference)
    b = load_shared_reference(str(tmp_path), 2)
    assert a.revision.revision_id != b.revision.revision_id
    assert b.published_round == 11 and b.n == 90


# ----------------------------------------------------------------------------- adoption
def test_a_shared_candidate_takes_the_published_mean_and_the_client_s_own_threshold():
    rng = np.random.default_rng(13)
    X = np.concatenate([rng.normal(0.0, 1.0, size=(300, D)),
                        rng.normal(9.0, 1.0, size=(300, D))]).astype(np.float32)
    y = np.array([0] * 300 + [2] * 300, dtype=np.int64)
    own = ReferenceStats(0.05).fit(X[:300], y[:300], [0])
    own.calibrate(X[:300], 0.02)
    threshold_before = own.threshold

    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[300:]), 0.05)
    own.add_shared_class(mean, cov, 2, 0.5)
    assert 2 in own.classes and np.allclose(own.means[2], mean)
    assert own.threshold == threshold_before          # no threshold is shared
    own.calibrate(X[:300], 0.02)                      # the client sets its own
    # after the recalibration, the class the shared mean describes is not flagged at this site
    assert float((own.score(X[300:]) >= own.threshold).mean()) < 0.2


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
