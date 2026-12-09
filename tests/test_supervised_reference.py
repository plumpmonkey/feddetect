"""The conventional FedAvg reference refits its scaler on its own training rows.

The stored features are already standardised by the frozen historical scaler. Standardising
them again by their own partition moments is the exact affine map onto a scaler fit on the
same rows in raw units, because both scalers are affine and the historical one cancels.
These check that identity rather than assuming it.
"""
import numpy as np
import pytest

from run_observation_chronological import MemoryWatch
from run_observation_supervised import ScaledView, partition_moments


@pytest.fixture
def watch():
    w = MemoryWatch()
    yield w
    w.stop.set()


def _client(tmp_path, cid, rows=500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(3.0, 2.0, size=(rows, 46)).astype(np.float32)
    x[:, 13] = 0.0          # a feature the historical scaler already collapsed
    np.save(tmp_path/f'x{cid}.npy', x)
    return x


def test_the_view_standardises_the_rows_its_moments_were_fit_on(tmp_path, watch):
    _client(tmp_path, 0)
    m = partition_moments(tmp_path, [0], watch, 'client')
    seen = ScaledView(tmp_path/'x0.npy', m['mean'], m['scale'])[np.arange(500)]
    live = np.asarray(seen)[:, m['scale'] != 1.0]
    np.testing.assert_allclose(live.mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(live.std(axis=0), 1, atol=1e-4)


def test_restandardising_stored_features_equals_refitting_on_raw_units(tmp_path, watch):
    """Restandardising stored features by their own moments equals a scaler refit on raw units."""
    stored = _client(tmp_path, 0).astype(np.float64)
    historical_mean = np.linspace(-2, 5, 46)
    historical_scale = np.linspace(0.5, 3, 46)
    raw = stored*historical_scale + historical_mean
    keep = stored.std(axis=0) > 0
    direct = (raw[:, keep]-raw[:, keep].mean(axis=0))/raw[:, keep].std(axis=0)
    via = (stored[:, keep]-stored[:, keep].mean(axis=0))/stored[:, keep].std(axis=0)
    np.testing.assert_allclose(direct, via, atol=1e-9)


def test_a_constant_feature_passes_through_rather_than_dividing_by_zero(tmp_path, watch):
    _client(tmp_path, 0)
    m = partition_moments(tmp_path, [0], watch, 'client')
    assert m['degenerate_features'] == 1
    assert m['scale'][13] == 1.0
    view = ScaledView(tmp_path/'x0.npy', m['mean'], m['scale'])
    assert np.isfinite(view[np.arange(500)]).all()


def test_federation_moments_pool_every_client(tmp_path, watch):
    rows = np.vstack([_client(tmp_path, cid, seed=cid) for cid in range(3)]).astype(np.float64)
    m = partition_moments(tmp_path, range(3), watch, 'federation')
    assert m['rows'] == len(rows)
    np.testing.assert_allclose(m['mean'], rows.mean(axis=0), atol=1e-5)
    live = m['scale'] != 1.0
    np.testing.assert_allclose(m['scale'][live], rows.std(axis=0)[live], atol=1e-5)


def test_the_view_supports_both_indexing_paths_the_runner_uses(tmp_path, watch):
    _client(tmp_path, 0)
    m = partition_moments(tmp_path, [0], watch, 'client')
    view = ScaledView(tmp_path/'x0.npy', m['mean'], m['scale'])
    assert len(view) == 500
    assert view[0:64].shape == (64, 46)                      # confusion() slices
    assert view[np.array([3, 1, 2])].shape == (3, 46)        # fit_indexed gathers
