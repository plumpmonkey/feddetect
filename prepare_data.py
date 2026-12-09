"""Prepare the historical export from the CICIoT2023 CSV files.

Every corpus is built from one export: the historical tenth of the training source,
partitioned over ten clients with seed 42, its feature scaling, the historical roles of
each client's rows, and the common test population. This script makes that export from
the 169 CSV files of the dataset in three steps.

1. Selection and first scaling. The sorted CSV files are split by count: the first 80
   per cent form the training source and the last 5 per cent the common test. A
   stratified 10 per cent of the training rows is selected with seed 42, and a
   StandardScaler fitted on those rows is applied to both populations. The results are
   cached as pickles in the working directory.
2. Partition and historical scaling. `dataset.prepare_dataset` partitions the selection
   over ten clients, derives each client's historical roles, and standardises every
   feature on the historical fitting rows of the initially known classes, so that
   classes arriving later have no influence on the feature scales.
3. Export. Each client's features, labels, source positions and roles, the scaler, the
   common test population and its 34-class labels are written with a manifest of their
   SHA-256 digests.

    python prepare_data.py --csv-dir <directory with the part-*.csv files> \\
        [--out data/export] [--work data/work]

The export is written to `--out`, and the 34-class test labels to a directory beside it
named `<out>-test-subtypes`, where `build_observation_data.py` looks for them. Both are
refused if they already exist. The script reads the CSV files twice and holds the
selection in memory: it needs about 12 GB and takes about ten minutes.
"""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from includes.mapping import X_columns, class_mapping_8, class_mapping_34, y_column

ROOT = Path(__file__).resolve().parent
EXPORT_CONFIG = ROOT / 'fixtures' / 'export_config.yaml'
SEED = 42
PERCENT = 10
CLIENTS = 10
INITIAL_CLASSES = [0, 1, 7]
TRAIN_PICKLE = f'training_data_{PERCENT}_pct_trainscaled.pkl'
TEST_PICKLE = f'testing_data_{PERCENT}_pct_trainscaled.pkl'
SCALER_PICKLE = f'scaler_{PERCENT}_pct.pkl'


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + '\n')


def split_files(csv_dir):
    """The training and test files of the sorted inventory, split by file count."""
    files = sorted(f for f in os.listdir(csv_dir) if f.endswith('.csv'))
    if len(files) < 20:
        raise SystemExit(f'{csv_dir} holds {len(files)} CSV files; expected the 169 of CICIoT2023')
    return files, files[:int(len(files) * 0.8)], files[int(len(files) * 0.95):]


def inventory(csv_dir):
    """The SHA-256 digest of every CSV file with the selection parameters, so that cached
    pickles are reused only for the same source."""
    files = split_files(csv_dir)[0]
    return {'seed': SEED, 'percent': PERCENT,
            'files': [[name, sha(os.path.join(csv_dir, name))] for name in files]}


def build_pickles(csv_dir, work):
    """Step 1: the stratified selection and the first scaling, cached as pickles in `work`.

    The labels are read first, so the stratified split is made over the label vector alone
    and the full 37-million-row frame is never held in memory. The selected rows keep the
    order the split returns them in.
    """
    files, training, test = split_files(csv_dir)
    log(f'{len(files)} files: {len(training)} training, {len(test)} test')
    labels, lengths = [], []
    for name in training:
        y = pd.read_csv(os.path.join(csv_dir, name), usecols=[y_column])[y_column].map(class_mapping_34)
        lengths.append(len(y))
        labels.append(y.to_numpy())
    labels = np.concatenate(labels)
    log(f'training rows: {len(labels):,}')
    keep_idx, _, _, _ = train_test_split(np.arange(len(labels)), labels, test_size=1 - PERCENT / 100,
                                         random_state=SEED, stratify=labels)
    keep = np.zeros(len(labels), bool)
    keep[keep_idx] = True

    parts, start = [], 0
    for name, n in zip(training, lengths):
        df = pd.read_csv(os.path.join(csv_dir, name))
        parts.append(df[keep[start:start + n]])
        start += n
    train_df = pd.concat(parts, ignore_index=True)
    del parts
    train_df[y_column] = train_df[y_column].map(class_mapping_34)
    # The concatenation is in file order; put the rows in the order of the split.
    train_df = train_df.iloc[np.argsort(np.argsort(keep_idx))].reset_index(drop=True)

    scaler = StandardScaler()
    train_df[X_columns] = scaler.fit_transform(train_df[X_columns])
    train_df.to_pickle(work / TRAIN_PICKLE)
    with open(work / SCALER_PICKLE, 'wb') as fh:
        pickle.dump(scaler, fh)
    log(f'wrote {TRAIN_PICKLE} {train_df.shape}')
    del train_df

    test_df = pd.concat([pd.read_csv(os.path.join(csv_dir, name)) for name in test], ignore_index=True)
    test_df[y_column] = test_df[y_column].map(class_mapping_34)
    test_df[X_columns] = scaler.transform(test_df[X_columns])
    test_df.to_pickle(work / TEST_PICKLE)
    log(f'wrote {TEST_PICKLE} {test_df.shape}')
    write_json(work / 'source.json', inventory(csv_dir))
    return files


def client_roles(cfg, cid, y):
    """A client's historical roles, built from its labels as the client builds them."""
    from annotation import client_roles as roles_of
    from lifecycle import StreamSettings
    acfg = cfg['annotation']
    stream = StreamSettings.from_config(acfg['stream'])
    initial = cfg['config_fit']['adaptive_fedavg']['initial_selected_classes']
    arrivals, mixture, initial = stream.for_client(cid, initial)
    return roles_of(y, cid, cfg['random_seed'], initial, arrivals, mixture,
                    stream.monitoring_rounds, stream.window_size, acfg['stream_fraction'],
                    **stream.role_options(acfg.get('arriving_stream_fraction')))


def export(work, out, files):
    """Steps 2 and 3, run in `work`, where `dataset` reads the cached pickles."""
    from omegaconf import OmegaConf
    import dataset
    from dataset import get_historical_scaler, prepare_dataset
    from lifecycle import roles_config
    from partition_data import _partition_stratified

    cfg = yaml.safe_load(EXPORT_CONFIG.read_text())
    assert cfg['random_seed'] == SEED and cfg['num_clients'] == CLIENTS and cfg['train_size_pct'] == PERCENT
    inputs = out / 'inputs'
    (inputs / 'source').mkdir(parents=True)
    shutil.copyfile(EXPORT_CONFIG, inputs / 'source' / 'config.yaml')

    log('partitioning and re-standardising on the historical fitting rows')
    # The test frame keeps its 34-class label beside the eight-class one up to the partition
    # step, which turns it into the test dataset in order. Its labels are captured there; the
    # last call is the one whose test dataset the loader returns.
    captured = {}
    partition = dataset.partition_data

    def capturing(train_df, test_df, *args, **kwargs):
        captured['subtype'] = test_df['subtype'].to_numpy(dtype=np.int64)
        captured['label'] = test_df[y_column].to_numpy(dtype=np.int64)
        captured['features'] = test_df[X_columns].to_numpy(dtype=np.float32)
        return partition(train_df, test_df, *args, **kwargs)

    dataset.partition_data = capturing
    try:
        xs, ys, _, _, test, _ = prepare_dataset(
            cfg['num_clients'], cfg['data_path'], cfg['train_size_pct'], cfg['validation_ratio'],
            cfg['random_seed'], cfg['batch_size'], cfg['test_loader_batch_size'], cfg['num_classes'],
            cfg['partition_mode'], cfg['simulation_mode'], OmegaConf.create(cfg).config_fit.adaptive_fedavg,
            pickle_suffix='_trainscaled', scaler_fit_classes=INITIAL_CLASSES, lifecycle=roles_config(cfg))
    finally:
        dataset.partition_data = partition
    mean, scale = get_historical_scaler()
    np.savez(inputs / 'scaler.npz', mean=mean, scale=scale)

    # The same partition applied to source positions and 34-class labels, so every
    # exported row can be traced to its row of the selection.
    raw = pd.read_pickle(work / TRAIN_PICKLE)
    ids = pd.DataFrame({'position': np.arange(len(raw)), 'subtype': raw[y_column].to_numpy(),
                        'label': raw[y_column].map(class_mapping_8).to_numpy()})
    del raw
    px, py, pv, _ = _partition_stratified(ids, ['position', 'subtype'], CLIENTS, cfg['validation_ratio'], SEED)

    tape = {'seed': SEED, 'clients': CLIENTS, 'initial_classes': INITIAL_CLASSES,
            'features': list(X_columns), 'client': []}
    for cid, (x, y) in enumerate(zip(xs, ys)):
        y = np.asarray(y, dtype=np.int64).reshape(-1)
        if not np.array_equal(y, py[cid]):
            raise RuntimeError(f'client {cid}: the position partition does not match the feature partition')
        roles = client_roles(cfg, cid, y)
        tape['client'].append({'cid': cid, 'fit': roles['fit_idx'].tolist(), 'cal': roles['cal_idx'].tolist(),
                               'val': roles['val_idx'].tolist()})
        np.save(inputs / f'x{cid}.npy', np.asarray(x, dtype=np.float32))
        np.save(inputs / f'y{cid}.npy', y)
        np.savez(inputs / f'ids{cid}.npz', position=px[cid]['position'].to_numpy(dtype=np.int64),
                 subtype=px[cid]['subtype'].to_numpy(dtype=np.int64),
                 original_validation=pv[cid]['position'].to_numpy(dtype=np.int64))
        log(f'client {cid}: {len(y):,} rows')
    write_json(inputs / 'tape.json', tape)

    log('writing the common test population')
    n = sum(int(y.shape[0]) for _, y in test)
    xt = np.lib.format.open_memmap(inputs / 'test_x.npy', mode='w+', dtype=np.float32, shape=(n, len(X_columns)))
    yt = np.lib.format.open_memmap(inputs / 'test_y.npy', mode='w+', dtype=np.int64, shape=(n,))
    offset = 0
    for x, y in test.as_numpy_iterator():
        xt[offset:offset + len(y)] = x
        yt[offset:offset + len(y)] = y
        offset += len(y)
    xt.flush()
    yt.flush()
    # A second pass over the loader checks that the written arrays are its batches, row for row.
    offset, features_equal, labels_equal = 0, True, True
    for x, y in test.as_numpy_iterator():
        features_equal &= bool(np.array_equal(np.asarray(x, dtype=np.float32), xt[offset:offset + len(y)]))
        labels_equal &= bool(np.array_equal(np.asarray(y, dtype=np.int64), yt[offset:offset + len(y)]))
        offset += len(y)
    loader = {'loader_rows_equal': offset == n, 'loader_features_bit_exact': features_equal,
              'loader_labels_equal_test_y': labels_equal}
    del xt, yt

    files_digest = {str(p.relative_to(out)): sha(p) for p in sorted(inputs.rglob('*')) if p.is_file()}
    identity = hashlib.sha256(json.dumps(files_digest, sort_keys=True).encode()).hexdigest()
    write_json(out / 'manifest.json', {'schema': 1, 'identity': identity, 'files': files_digest,
                                       'source_files': files, 'seed': SEED, 'percent': PERCENT})
    return files_digest, captured, loader


def test_subtypes(work, out, files_digest, captured, loader):
    """The 34-class label of every common test row, beside the export.

    The labels are the ones captured at the loader's partition step. The checks confirm,
    before anything is written, that they are one per exported test row, that they map to
    the exported eight-class labels, that they follow the test pickle's row order, and that
    the exported arrays are the loader's batches.
    """
    subtype, label = captured['subtype'], captured['label']
    test_y = np.asarray(np.load(out / 'inputs' / 'test_y.npy', mmap_mode='r'))
    test_x = np.load(out / 'inputs' / 'test_x.npy', mmap_mode='r')
    lookup = np.array([class_mapping_8[c] for c in range(34)], dtype=np.int64)
    rows = len(subtype) == len(test_y)
    # The exported rows are the partition frame's rows in the same order, so the subtype
    # captured beside each frame row belongs to the exported row at the same position.
    same_rows = rows and all(np.array_equal(captured['features'][i:i + 65536], test_x[i:i + 65536])
                             for i in range(0, len(test_y), 65536))
    checks = {'rows_equal': rows,
              'exported_rows_are_the_partition_frame_in_order': bool(same_rows),
              'coarse_mapping_of_subtype_equals_test_y': rows and bool(np.array_equal(lookup[subtype], test_y)),
              'captured_label_equals_test_y': rows and bool(np.array_equal(label, test_y)),
              'subtype_follows_the_test_pickle': rows and bool(np.array_equal(
                  subtype, pd.read_pickle(work / TEST_PICKLE)[y_column].to_numpy(dtype=np.int64))),
              **loader}
    if not all(checks.values()):
        raise RuntimeError(f'the 34-class test labels do not correspond to the export: {checks}')
    artefact = out.with_name(out.name + '-test-subtypes')
    artefact.mkdir()
    np.save(artefact / 'test_y34.npy', subtype)
    write_json(artefact / 'provenance.json', {
        'export': out.name, 'test_x_sha256': files_digest['inputs/test_x.npy'],
        'test_y_sha256': files_digest['inputs/test_y.npy'],
        'label_mapping': {'coarse': 'includes.mapping.class_mapping_8', 'fine': 'includes.mapping.class_mapping_34'},
        'checks': checks, 'subtype_counts': np.bincount(subtype, minlength=34).tolist(),
        'files': {'test_y34.npy': sha(artefact / 'test_y34.npy')}})
    log(f'wrote {artefact}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--csv-dir', required=True, help='directory holding the CICIoT2023 CSV files')
    ap.add_argument('--out', default='data/export', help='export directory to create')
    ap.add_argument('--work', default='data/work', help='directory for the intermediate pickles')
    args = ap.parse_args()
    csv_dir = Path(args.csv_dir).resolve()
    out, work = Path(args.out).resolve(), Path(args.work).resolve()
    for path in (out, out.with_name(out.name + '-test-subtypes')):
        if path.exists():
            raise SystemExit(f'{path} exists; remove it or choose another --out')
    work.mkdir(parents=True, exist_ok=True)
    cached = work / 'source.json'
    reuse = all((work / name).is_file() for name in (TRAIN_PICKLE, TEST_PICKLE, SCALER_PICKLE, 'source.json'))
    if reuse:
        log('checking the cached pickles against the CSV files')
        if json.loads(cached.read_text()) != json.loads(json.dumps(inventory(csv_dir))):
            raise SystemExit(f'the pickles in {work} were built from another source or selection; '
                             f'remove them or choose another --work')
    out.mkdir(parents=True)
    if reuse:
        log(f'using the cached pickles in {work}')
        files = split_files(csv_dir)[0]
    else:
        files = build_pickles(csv_dir, work)
    here = Path.cwd()
    os.chdir(work)
    try:
        digest, captured, loader = export(work, out, files)
    finally:
        os.chdir(here)
    test_subtypes(work, out, digest, captured, loader)
    log(f'export complete: {out}')


if __name__ == '__main__':
    main()
