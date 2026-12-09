"""Small synthetic paired corpora for integration checks, never scientific evidence."""
from pathlib import Path
import json
import numpy as np
import observation_fixture as fixture
import paired_benign as paired
from build_observation_data import write, sha


def designs():
    out = {c: paired.declaration(c) for c in paired.CONDITIONS}
    for c, d in out.items():
        d.update(name=f'fixture-{c}-paired', window_size=200, observation_intervals=6,
                 final_round=10, post_discovery_drain_rounds=0)
        d['arrivals'] = [{'class': 2, 'onset': 2, 'federation_per_window': 300,
                          'presentation': 'federation_total'}]
    return out


def make(root, seed, kind, export=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if export is None:
        export = fixture.build_export(root, 42)
        # Keep the production statistical and confirmation requirements in this fixture.
        config = export / 'inputs/source/config.yaml'
        config.write_bytes(fixture.FIXTURE_CONFIG.read_bytes())
        manifest = json.loads((export / 'manifest.json').read_text())
        manifest['files']['inputs/source/config.yaml'] = sha(config)
        write(export / 'manifest.json', manifest)
    labels, features = fixture.source_table()
    cache = root / 'source'
    cache.mkdir(exist_ok=True)
    np.save(cache / 'source_labels.npy', labels.astype(np.uint8))
    names = [f'fixture-{i:02d}.csv' for i in range(20)]
    write(cache / 'source_files.json', {'all_files': names, 'training': [
        {'file': n, 'rows': len(labels)//16 + (i < len(labels)%16), 'bytes': 0, 'sha256': 'synthetic'}
        for i, n in enumerate(names[:16])], 'test_files': names[19:]})
    plan = paired.plan_pair(labels, seed, designs(), kind)
    data = root / f'{kind}-seed{seed}'
    arrays, manifests = paired.initialise(data, plan, designs(), cache / 'source_labels.npy',
                                          cache / 'source_files.json', export)
    for c in paired.CONDITIONS:
        for cid, entry in enumerate(plan['clients'][c]):
            arrays[c][cid][:] = features[entry['source_ids']]
    paired.seal(data, arrays, manifests, {'kind': 'synthetic-integration-fixture',
                                         'rows_written_per_condition': len(plan['selected_ids'])})
    return data, export, plan
