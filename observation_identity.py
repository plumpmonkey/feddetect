"""Procedure identity, provenance and entry verification for the observation runners.

The procedure identity digests the fixed historical anchor, the source code, the corpus
definition, the declared design, the runtime learning stack, the common test population and
the procedure version. Every run and every calibration record carries it, so an artefact
says exactly what produced it.

Whether a run may read a calibration record is decided by the compatibility components:
every component except the source code. Source code differences alone are recorded, never
refused; a change that alters what a record means moves `PROCEDURE_VERSION` instead.
Provenance is recorded and verified per run and is permitted to differ between seeds.

Identity and provenance are kept apart because the seed varies the corpus draw, the
partition and the stream, while the historical export, the frozen scaler and the common test
population do not.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from build_observation_data import ROOT, SOURCE, sha

# Code whose content defines the population or the procedure: what a run computes and what
# it acquires. The first group is the runtime; the second constructs the corpus, the roles
# and the stream. Their hashes are recorded in every procedure identity, so a run and a
# record say which source produced them. A difference here is reported, not refused:
# compatibility is decided by `COMPATIBILITY_COMPONENTS`, which excludes the code.
#
# `VERIFICATION_CODE_FILES` below holds the code that decides what may be compared but
# computes nothing a run consumes. The identity asks "did this record and this run come
# from the same procedure", which a list of hashed files answers only when every file in
# the list defines behaviour.
#
# `set_alarm_k.py` is here: it derives the thresholds a record carries, which is
# behaviour, and it also holds the scope machinery, which is checking, so an edit to
# `SCOPE_EXCLUDED` moves this identity.
PROCEDURE_CODE_FILES = (
    # The supervised reference is deliberately absent: it consumes no calibration record
    # and cannot affect one, so binding it would invalidate records on unrelated edits.
    'run_observation_annotated.py', 'run_observation_chronological.py',
    'observation_protocol.py',
    # Behaviour-bearing: it decides the execution backend, the order results come back
    # in and what a run directory records. `execution_backend` in the scope catches a
    # changed backend; this catches a changed backend that keeps its name.
    'observation_execution.py',
    'annotation.py', 'lifecycle.py', 'client.py', 'improved_server.py', 'model.py',
    # The regional tests of procedure version 2: the evidence, its combination and the
    # conformal threshold.
    'regional_evidence.py',
    # The acquisition session contract decides what a round may acquire, so a record produced under one operating point is not
    # readable by a run under another.
    'acquisition_sessions.py',
    # Adaptive allocation divides the session's draw and tapers it.
    'adaptive_allocation.py',
    'knowledge.py', 'model_expansion.py', 'seeding.py', 'set_alarm_k.py',
    'training.py',
    # The declared condition and everything the builder and the supply preflight derive
    # from it: a change here changes what a corpus is.
    'observation_design.py',
    'build_observation_data.py', 'paired_benign.py', 'design_base_observation.py', 'includes/mapping.py',
    'dataset.py',
)

# Code that decides what may be compared and computes nothing a run consumes. Hashed into
# `verification_identity`, which every run records beside its procedure identity and which
# gates nothing. A change to a check is therefore visible in the provenance without
# invalidating artefacts the change could not have affected.
VERIFICATION_CODE_FILES = (
    'observation_identity.py',
    'calibration_compat.py',
)

# Export files the build and the runs actually consume. The stored `identity` scalar in
# the export manifest is copied, never recomputed, so the anchor is derived from these.
CONSUMED_EXPORT_FILES = tuple(sorted(
    ['inputs/tape.json', 'inputs/scaler.npz', 'inputs/source/config.yaml',
     'inputs/test_x.npy', 'inputs/test_y.npy']
    + [f'inputs/{stem}{cid}{ext}' for cid in range(10)
       for stem, ext in (('ids', '.npz'), ('x', '.npy'), ('y', '.npy'))]))

# The version of the observation procedure, compared between a calibration record and the
# run reading it. It changes with any change to what a run computes or acquires from the
# same inputs, so that a record set under one behaviour does not calibrate another:
# detection, scoring, thresholds, label selection, acquisition, release, fitting,
# aggregation, expansion or evaluation. Comments, docstrings, messages, logging and checks
# that decide nothing a run consumes do not change it.
#
# Version 2 runs the regional tests. Version 3 adds that a detector version change retires
# the watches of the revisions it does not keep, and baseline construction reads no block
# under a retired revision (lifecycle `retire_episodes`, `blocked_regions`), so no block
# outlives its revision. The gate-3 population is declared per run and recorded, and has
# no effect on a known-only stream.
PROCEDURE_VERSION = 3

# The identity components a record and a consuming run must share. Everything in the
# procedure identity except `code`, whose file hashes are provenance.
COMPATIBILITY_COMPONENTS = ('anchor', 'corpus', 'design', 'runtime', 'test_population',
                            'procedure_version')

# Splitting, numerical and learning behaviour the repository code hashes do not cover.
# SciPy computes the regional tests of procedure version 2: the beta-binomial tail, the
# pairwise distances of the MMD kernel and the log-sum-exp of the combination.
RUNTIME_PACKAGES = ('numpy', 'pandas', 'scikit-learn', 'scipy', 'tensorflow', 'keras', 'flwr')

# Manifest keys that describe this seed's draw rather than the procedure.
PROVENANCE_KEYS = ('seed', 'source_rows', 'selected_source_rows', 'files')

# The calibration-compatibility subset of the declaration.
# Arrivals stay outside it, so seeds and arrival schedules under one
# condition share a record; `ownership` and `history` are inside it because they change
# fitting and the initial monitor even at one client count. The client count is derived
# from the manifest's client list below.
DESIGN_KEYS = ('schema', 'subset_percent', 'features', 'num_classes', 'ownership', 'history',
               'initial_classes', 'window_size', 'observation_intervals',
               'initial_training_rounds', 'label_release_lag', 'final_round')

# A reference arm has no detector and consumes no record, so the reserved set does not
# constrain it. It still verifies its inputs, its anchor and its design. The non-adaptive
# reference is an arrival consumer whose head never grows:
# it consumes a record, streams arrivals and follows the arrival seed rule.
ROLES = ('calibration', 'control', 'arrival', 'nonadaptive', 'reference')
CONSUMER_ROLES = ('control', 'arrival', 'nonadaptive')

TRAIN_FILE_FRACTION = 0.8
TEST_FILE_FRACTION = 0.95


class IdentityError(Exception):
    """Entry verification failed. Raised rather than asserted: python -O drops asserts."""


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def components_digest(components):
    """The procedure identity of a set of components, recomputed from the components.

    A calibration record stores the components its producing runs wrote and carries this
    digest as its `base`, so a reader can check that the two agree instead of taking the
    recorded identity on trust.
    """
    return _digest(components)


def runtime_versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for name in RUNTIME_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = 'absent'
    return out


def export_anchor(source=None):
    """Recompute the historical anchor from the export files the build consumes.

    The builder copies `source_export_identity` from the export manifest without
    recomputing it, so altering the tape's role assignment and updating its recorded hash
    leaves that scalar unchanged. Hashing the consumed files directly does not.
    """
    source = Path(SOURCE if source is None else source)
    try:
        recorded = json.loads((source/'manifest.json').read_text())['files']
    except (OSError, KeyError, ValueError) as exc:
        raise IdentityError(f'historical export manifest unreadable: {exc!r}')
    files = {}
    for name in CONSUMED_EXPORT_FILES:
        path = source/name
        if not path.exists():
            raise IdentityError(f'historical export is missing a consumed file: {name}')
        files[name] = sha(path)
        if name not in recorded:
            raise IdentityError(f'export manifest does not record a consumed file: {name}')
        if files[name] != recorded[name]:
            raise IdentityError(f'historical export file differs from its recorded hash: {name}')
    return _digest(files), files


def corpus_inventory(data):
    """The corpus definition, checked against the file-count split rule.

    Training is files[:floor(0.8N)] and test is files[floor(0.95N):] of the sorted CSV
    inventory. These are file counts, not row percentages, and the middle is unused.
    """
    path = Path(data)/'source_files.json'
    try:
        inventory = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise IdentityError(f'source inventory unreadable: {exc!r}')
    names = inventory.get('all_files')
    training = [entry['file'] for entry in inventory['training']]
    test = list(inventory['test_files'])
    if names is None:
        # Without `all_files` the boundaries cannot be checked, and a corpus accepted
        # without it would carry a different identity from one that records it.
        raise IdentityError(
            'source inventory records no all_files; the boundaries cannot be checked and '
            'this dataset cannot share an identity with one that records them')
    if names != sorted(names):
        raise IdentityError('source inventory is not in sorted order')
    n = len(names)
    want_train = names[:math.floor(TRAIN_FILE_FRACTION*n)]
    want_test = names[math.floor(TEST_FILE_FRACTION*n):]
    if training != want_train or test != want_test:
        raise IdentityError('source inventory does not match the file-count split rule')
    return {'inventory_sha256': sha(path), 'all_files': names,
            'training_files': len(training), 'test_files': len(test)}


def design_fields(manifest):
    missing = [k for k in DESIGN_KEYS if k not in manifest]
    if missing:
        raise IdentityError(f'manifest is missing declared design fields: {missing}')
    fields = {k: manifest[k] for k in DESIGN_KEYS}
    fields['clients'] = len(manifest['clients'])
    if manifest.get('schema') == 3:
        fields.update({k: manifest[k] for k in ('sampling', 'ordinary_draws')})
        fields['paired_construction'] = 'paired-benign-v1'
    return fields


def procedure_identity(data, manifest, source=None):
    """The digest of everything that produced a run, and its components.

    It records the computation and the acquisition behaviour, source code included. It
    does not record which checks interpreted the run; that is `verification_identity`.
    Compatibility between a record and a run is decided on `COMPATIBILITY_COMPONENTS`,
    by `compatibility_problems`.
    """
    source = SOURCE if source is None else source
    anchor, _ = export_anchor(source)
    design = design_fields(manifest)
    components = {
        'anchor': anchor,
        'code': {p: sha(ROOT/p) for p in PROCEDURE_CODE_FILES},
        'corpus': corpus_inventory(data),
        'design': design,
        'runtime': runtime_versions(),
        'test_population': test_population(source, design['num_classes']),
        'procedure_version': PROCEDURE_VERSION,
    }
    return _digest(components), components


def compatibility_problems(record_components, run_components):
    """Why a record's stored components do not calibrate this run, as a list of strings.

    Compares `COMPATIBILITY_COMPONENTS` only; the design is compared field by field so a
    refusal names the field. A component the record does not carry is a problem, not a
    match: a record without a procedure version has no stated compatibility.
    """
    if not isinstance(record_components, dict) or not record_components:
        return ['the record stores no identity components, so its compatibility cannot be checked']
    out = []
    for name in COMPATIBILITY_COMPONENTS:
        if name not in record_components:
            out.append(f'the record states no {name}, so its compatibility with this run is '
                       f'not established')
            continue
        have, want = record_components[name], run_components.get(name)
        if have == want:
            continue
        if name == 'design' and isinstance(have, dict) and isinstance(want, dict):
            for field in sorted(set(have) | set(want)):
                a, b = have.get(field, '<absent>'), want.get(field, '<absent>')
                if a != b:
                    out.append(f'design.{field} differs: record {a!r}, run {b!r}')
        elif name in ('anchor', 'procedure_version'):
            out.append(f'{name} differs: record {have!r}, run {want!r}')
        else:
            out.append(f'{name} differs between the record and this run')
    return out


def source_comparison(record_components, run_components, record_base, run_identity):
    """What a run records about the source code of the record it reads: both procedure
    identities, whether the source code is the same, and the files whose hashes differ."""
    have = (record_components or {}).get('code') or {}
    want = (run_components or {}).get('code') or {}
    differing = sorted(p for p in set(have) | set(want) if have.get(p) != want.get(p))
    return {'record_procedure_identity': record_base, 'run_procedure_identity': run_identity,
            'same_source': not differing, 'differing_source_files': differing}


def test_population(source, num_classes):
    """What the common test population's labels are, bound from the export and, at 34
    classes, from the recovered-subtype artefact beside it, read from disk rather than
    from any manifest. The eight-class labels are already
    inside the anchor through `test_y.npy`; the artefact is not, so its digest, its
    provenance digest and its label mapping enter here."""
    if num_classes == 8:
        return {'labels': 'export test_y.npy, inside the anchor'}
    import build_observation_data as builder
    source = Path(source)
    try:
        bound = builder.verify_subtypes_artefact(source, json.loads((source/'manifest.json').read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise IdentityError(f'the recovered 34-class test labels do not verify: {exc}') from None
    return bound


def verification_identity():
    """The digest of the code that interpreted a run, recorded and never compared.

    A change to a checker does not invalidate an artefact it could not have affected, and
    recording the digest keeps the change visible: a run says which checks read it, and a
    changed check shows up as a changed digest.
    """
    return _digest({p: sha(ROOT/p) for p in VERIFICATION_CODE_FILES})


def condition_name(manifest):
    """Which declaration this corpus was built to, for the record and the run's provenance.

    It is the declaration's own name rather than a design field, so it is not in
    `DESIGN_KEYS` and does not enter the procedure identity: two conditions that differ
    only in what they are called are the same procedure. It is recorded so that a record
    says which condition set it without the reader having to compare design blocks.
    """
    design = manifest.get('design')
    if isinstance(design, dict) and design.get('name'):
        return str(design['name'])
    return 'undeclared'


def provenance(data, manifest):
    return {'manifest_sha256': sha(Path(data)/'manifest.json'),
            'condition': condition_name(manifest),
            **{k: manifest[k] for k in PROVENANCE_KEYS if k != 'files'},
            'source_export_identity': manifest.get('source_export_identity'),
            'files': dict(manifest['files'])}


def snapshot_procedure(output, entry, extra=()):
    """Save the identity components and every bound source at its repository path."""
    import shutil
    output = Path(output)
    code = dict(entry['components']['code'])
    code.update({name: sha(ROOT/name) for name in extra})
    for name, expected in code.items():
        target = output/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
        if sha(target) != expected:
            raise IdentityError(f'code changed after entry verification: {name}')
    (output/'procedure.json').write_text(json.dumps(entry['components'], indent=2)+'\n')
    return code


def verify_files(data, manifest, required=()):
    """Step 1 and 2: the inventory is complete, and every recorded file hashes true.

    Completeness matters in both directions. An unrecorded file in the directory is an
    input nothing verifies, and a deleted entry would otherwise exempt its file from the
    hash check, so the caller's required names are checked as well.
    """
    data = Path(data)
    recorded = manifest.get('files')
    if not isinstance(recorded, dict) or not recorded:
        raise IdentityError('manifest records no file inventory')
    absent = sorted(name for name in required if name not in recorded)
    if absent:
        raise IdentityError(f'manifest does not record required inputs: {absent}')
    present = {p.name for p in data.iterdir() if p.name not in ('manifest.json', 'building.json')}
    unrecorded = sorted(present - set(recorded))
    if unrecorded:
        raise IdentityError(f'dataset holds files the manifest does not record: {unrecorded}')
    inventory = {}
    for name, expected in sorted(recorded.items()):
        path = data/name
        if not path.exists():
            raise IdentityError(f'recorded input is missing: {name}')
        # Resolved, so the symlinked test arrays are hashed by content, not by link.
        inventory[name] = sha(path.resolve())
        if inventory[name] != expected:
            raise IdentityError(f'input identity mismatch: {name}')
    # The manifest itself is an input. Without it a run could be handed a rewritten
    # manifest mid-flight and the file hashes would all still agree with the new one.
    inventory['manifest.json'] = sha(data/'manifest.json')
    return inventory


def freeze_inputs(data, inventory):
    """Drop write permission on every consumed input, and on the directories holding them.

    Hashing at entry and exit cannot see a file that is edited and restored in between,
    and a read-only memory map does observe an external edit. Read-only files are not
    enough on their own: an unwritable file in a writable directory can be unlinked and
    replaced, which leaves its mode untouched and defeats the check entirely. The
    directories go read-only too, so entries cannot be created, removed or renamed.

    A failure to protect an input raises, so the caller never believes in protection it
    does not have.

    This closes the accidental case: a stray writer, a second job pointed at the same
    directory, a rebuild started by mistake. It does not stop the owner restoring the
    mode first, so it raises the bar rather than making the inputs immutable. Returns the
    original modes for the caller to restore in a finally block; also written to the run
    directory, so a killed run can be undone by hand.
    """
    data = Path(data)
    modes, directories = {}, set()
    try:
        for name in sorted(inventory):
            path = (data/name).resolve()
            modes[str(path)] = path.stat().st_mode
            directories.add(path.parent)
        # Directories last: a read-only directory still permits chmod on its entries, but
        # doing the files first keeps the window in which either is writable shortest.
        for path in sorted(directories):
            modes[str(path)] = path.stat().st_mode
        for target, mode in modes.items():
            Path(target).chmod(mode & ~0o222)
    except OSError as exc:
        thaw_inputs(modes)
        raise IdentityError(f'cannot hold the inputs read-only for the run: {exc!r}') from None
    return modes


def thaw_inputs(modes):
    """Restore the modes freeze_inputs recorded. Safe to call more than once."""
    for path, mode in (modes or {}).items():
        try:
            Path(path).chmod(mode)
        except OSError:
            continue


def verify_unchanged(data, inventory):
    """End of run: the inputs consumed are the inputs verified at entry, and no others.

    Rehashing the entry inventory is not enough on its own: the manifest is itself an
    input, and a file added during the run is invisible to a check that only walks what
    was recorded at entry. This does not detect modification followed by restoration; only holding the inputs
    immutable does that.
    """
    data = Path(data)
    for name, expected in sorted(inventory.items()):
        path = data/name
        if not path.exists():
            raise IdentityError(f'input disappeared during the run: {name}')
        if sha(path.resolve()) != expected:
            raise IdentityError(f'input changed during the run: {name}')
    present = {p.name for p in data.iterdir() if p.name != 'building.json'}
    added = sorted(present - set(inventory))
    if added:
        raise IdentityError(f'files appeared in the dataset during the run: {added}')


def _same_array(built, exported, what):
    if len(built) != len(exported):
        raise IdentityError(f'{what}: {len(built)} rows against the export\'s {len(exported)}')
    for start in range(0, len(exported), 65536):
        stop = min(start+65536, len(exported))
        if not np.array_equal(np.asarray(built[start:stop]), np.asarray(exported[start:stop])):
            raise IdentityError(f'{what}: differs from the export at row {start}')


def _coarse(values, num_classes):
    """Dataset class of each label: the identity at eight classes, class_mapping_8 at 34."""
    if num_classes == 8:
        return np.asarray(values)
    import observation_design as od
    return od.coarse_lookup()[np.asarray(values)]


def reconcile_history(data, manifest, source=None):
    """Step 3: everything derived from the anchor matches the anchor.

    Shapes, counts and disjointness are not enough, and neither are the features alone.
    Historical labels decide what each row trains as, and the common test arrays decide
    what every number is measured on, so both are compared against the export too.
    Checking a dataset against its own manifest establishes internal consistency only.

    Two ownership paths. Under `export` ownership every
    client's first `old_training_rows` are its export client's rows in order, and the tape's
    roles apply unchanged. Under `reowned` ownership the exported training rows are spread
    over the declared clients, and `old_row_map` is verified as a bijection over them, byte
    by byte; the tape check is replaced by the draw-mode history check of verify_design.

    On both paths the recorded ownership is then held, row for row, to the allocation the
    ownership planner gives for this seed: the historical selection and the additions
    recomputed from the recorded source labels, the export's own identities, the fold or
    the matrix draw, and the validation split. No
    count-based rule stands in for that comparison; see verify_planned_ownership.
    """
    import observation_design as od
    data, source = Path(data), Path(SOURCE if source is None else source)
    num_classes = int(manifest.get('num_classes', 8))
    path = manifest.get('ownership_path', 'export')
    try:
        design = od.check_manifest_agrees(manifest)
    except od.DesignError as exc:
        raise IdentityError(f'manifest disagrees with its design block: {exc}') from None
    if path == 'paired-benign-v1':
        from paired_benign import verify
        verify(data, manifest, source)
        return
    if path == 'export':
        selection = _reconcile_export_ownership(data, manifest, source, num_classes)
    elif path == 'reowned':
        selection = _reconcile_reowned(data, manifest, source, num_classes)
    else:
        raise IdentityError(f'unknown ownership path {path!r}')
    plan = planned_ownership(design, data, manifest, source, selection)
    verify_planned_ownership(design, data, manifest, plan, selection[0])
    # The evaluation population is shared by every seed and every arm, so a difference
    # here changes every reported number while leaving each dataset self-consistent.
    _same_array(np.load(data/'test_x.npy', mmap_mode='r'), np.load(source/'inputs/test_x.npy', mmap_mode='r'),
                'common test population test_x.npy')
    test_y = np.load(data/'test_y.npy', mmap_mode='r')
    exported_test_y = np.load(source/'inputs/test_y.npy', mmap_mode='r')
    if num_classes == 8:
        _same_array(test_y, exported_test_y, 'common test population test_y.npy')
    else:
        # The subtypes are recovered through the export's own loader path and checked
        # against these arrays. The artefact beside the export is the authority: the corpus's file must be its bytes, the manifest must
        # name it, and the labels must be one subtype per test row that maps onto the
        # export's classes. A manifest hash is never the authority for its own file.
        bound = test_population(source, num_classes)
        labels = manifest.get('test_labels') or {}
        if labels.get('test_y34_sha256') != bound['test_y34_sha256'] or labels.get('provenance_sha256') != bound['provenance_sha256']:
            raise IdentityError('the manifest names other 34-class test labels than the artefact beside the export')
        if sha((data/'test_y.npy').resolve()) != bound['test_y34_sha256']:
            raise IdentityError('34-class test labels are not the recovered artefact beside the export')
        if test_y.ndim != 1 or len(test_y) != len(exported_test_y) or not np.issubdtype(test_y.dtype, np.integer):
            raise IdentityError('34-class test labels are not one integer label per exported test row')
        for start in range(0, len(test_y), 65536):
            stop = min(start+65536, len(test_y))
            block = np.asarray(test_y[start:stop])
            if block.size and (block.min() < 0 or block.max() > 33):
                raise IdentityError(f'34-class test label outside the subtypes at row {start}')
            if not np.array_equal(_coarse(block, num_classes), np.asarray(exported_test_y[start:stop])):
                raise IdentityError(f'34-class test labels do not map onto the export\'s classes at row {start}')


def _reconcile_export_ownership(data, manifest, source, num_classes):
    tape = json.loads((source/'inputs/tape.json').read_text())
    for cid, declared in enumerate(manifest['clients']):
        entry = tape['client'][cid]
        if entry['cid'] != cid:
            raise IdentityError(f'export tape is not in client order at {cid}')
        if manifest.get('history', {'source': 'tape'})['source'] == 'tape':
            with np.load(data/f'roles{cid}.npz') as z:
                for key in ('fit', 'cal', 'val'):
                    if not np.array_equal(z[key], np.asarray(entry[key], dtype=np.int64)):
                        raise IdentityError(f'client {cid}: historical {key} rows differ from the export tape')
                    # Each role holds at least one row. A client with no calibration rows
                    # gets no detector version 0 (`client.py`) and reports
                    # `win_cov_rate: 1.0` every round without measuring it. The builder
                    # refuses to make such a corpus; this refuses one that already exists.
                    if not len(z[key]):
                        raise IdentityError(
                            f'client {cid}: the export tape gives it no historical {key} '
                            f'rows, so it would run without a detector version and report '
                            f'coverage it never measured')
        nold = declared['old_training_rows']
        built = np.load(data/f'x{cid}.npy', mmap_mode='r')
        exported = np.load(source/f'inputs/x{cid}.npy', mmap_mode='r')
        if len(exported) != nold:
            raise IdentityError(f'client {cid}: export holds {len(exported)} historical rows, manifest declares {nold}')
        _same_array(built[:nold], exported, f'client {cid}: historical features')
        built_y = np.load(data/f'y{cid}.npy', mmap_mode='r')
        exported_y = np.load(source/f'inputs/y{cid}.npy', mmap_mode='r')
        _same_array(_coarse(built_y[:nold], num_classes), exported_y, f'client {cid}: historical labels')
        if num_classes != 8:
            with np.load(source/f'inputs/ids{cid}.npz') as ids:
                _same_array(built_y[:nold], ids['subtype'].astype(np.int64), f'client {cid}: historical subtypes')
        del built, exported, built_y, exported_y
    return recomputed_selection(data, manifest)


def recomputed_selection(data, manifest):
    """The historical selection and this seed's additions, recomputed from the source labels
    the corpus recorded rather than read from it, with the recorded orders held to them.
    Returns (labels, old, extra, draws)."""
    import build_observation_data as builder
    import observation_design as od
    for name in ('source_labels.npy', 'old_source_order.npy', 'extra_source_order.npy'):
        if not (data/name).is_file():
            raise IdentityError(f'the corpus records no {name}, so its ownership cannot be recomputed')
    labels = np.load(data/'source_labels.npy', mmap_mode='r')
    if labels.ndim != 1 or len(labels) != int(manifest['source_rows']):
        raise IdentityError('source_labels.npy does not hold one label per declared source row')
    labels = np.asarray(labels)
    try:
        old, extra, draws = builder.select_source(labels, int(manifest['seed']), int(manifest['subset_percent']))
    except od.DesignError as exc:
        raise IdentityError(f'the recorded selection cannot be recomputed: {exc}') from None
    if not np.array_equal(np.load(data/'old_source_order.npy'), old):
        raise IdentityError('old_source_order.npy is not the historical selection the labels give')
    if not np.array_equal(np.load(data/'extra_source_order.npy'), extra):
        raise IdentityError('extra_source_order.npy is not the additional selection this seed gives')
    return labels, old, extra, draws


def planned_ownership(design, data, manifest, source, selection):
    """The ownership planner's allocation for this corpus: `plan_ownership` over the
    recomputed selection and the export's own identities, exactly as the builder and the
    preflight run it. This is the expensive half of the
    ownership check; `verify_planned_ownership` is the comparison, kept apart so one plan
    can be held against more than one copy of a corpus."""
    import build_observation_data as builder
    labels, old, extra, draws = selection
    if design['subset_percent'] != int(manifest['subset_percent']):
        raise IdentityError(f'manifest subset_percent {manifest["subset_percent"]} is not the design\'s {design["subset_percent"]}')
    if design['clients'] != len(manifest['clients']):
        raise IdentityError(f'manifest holds {len(manifest["clients"])} clients, design declares {design["clients"]}')
    identities = []
    for e in range(TAPE_EXPORT_CLIENTS):
        with np.load(Path(source)/f'inputs/ids{e}.npz') as z:
            ident = {k: z[k].copy() for k in ('position', 'subtype', 'original_validation')}
        for k in ('position', 'original_validation'):
            arr = ident[k]
            if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer) or (arr.size and (arr.min() < 0 or arr.max() >= len(old))):
                raise IdentityError(f'export client {e} names {k} positions outside the historical selection')
        if not np.array_equal(labels[old[ident['position']]], ident['subtype']):
            raise IdentityError(f'export client {e}: the recorded source labels are not the export\'s subtypes at its positions')
        identities.append(ident)
    return builder.plan_ownership(design, labels, old, extra, identities, draws)


def verify_planned_ownership(design, data, manifest, plan, labels):
    """The recorded ownership is the plan, row for row: the path; each client's source ids
    in array order, its historical prefix, and its label array as the design's classes of
    those rows; its validation rows under export ownership; the excluded validation ids;
    and the old-row map under re-ownership.

    The rule is the planner's output, not a count-based bound on it: the builder's fold and
    split stratify by the 34 subtypes, so several subtypes' rounding accumulates in one
    class."""
    import observation_design as od
    data = Path(data)
    path = manifest.get('ownership_path', 'export')
    if plan['path'] != path:
        raise IdentityError(f'the corpus records {path} ownership, the declaration plans {plan["path"]}')
    if len(plan['clients']) != len(manifest['clients']):
        raise IdentityError('the plan and the manifest hold different numbers of clients')
    seed = manifest['seed']
    for cid, entry in enumerate(plan['clients']):
        ids = np.load(data/f'source_ids{cid}.npy')
        want = np.asarray(entry['source_ids'])
        if ids.shape != want.shape or not np.array_equal(ids, want):
            raise IdentityError(f'client {cid}: owned source rows are not the ownership planner\'s allocation for seed {seed}')
        if int(manifest['clients'][cid]['old_training_rows']) != int(entry['nold']):
            raise IdentityError(f'client {cid}: historical prefix {manifest["clients"][cid]["old_training_rows"]} '
                                f'is not the allocation\'s {entry["nold"]}')
        y = np.asarray(np.load(data/f'y{cid}.npy', mmap_mode='r'))
        classes = od.design_classes(labels[ids], design['num_classes'])
        if y.shape != classes.shape or not np.array_equal(y, classes):
            raise IdentityError(f'client {cid}: labels are not the design\'s classes of its owned source rows')
        if entry['validation_ids'] is not None:
            if not (data/f'validation_ids{cid}.npy').is_file():
                raise IdentityError(f'client {cid}: an export-owned corpus records validation_ids{cid}.npy')
            got = np.load(data/f'validation_ids{cid}.npy')
            if got.shape != entry['validation_ids'].shape or not np.array_equal(got, entry['validation_ids']):
                raise IdentityError(f'client {cid}: validation rows are not the allocation\'s split')
    additional = np.load(data/'additional_validation_ids.npy')
    want = np.asarray(plan['additional_validation_ids'])
    if additional.shape != want.shape or not np.array_equal(additional, want):
        raise IdentityError('additional validation ids are not the allocation\'s split')
    if plan['old_row_map'] is not None:
        original = np.load(data/'original_validation_ids.npy')
        want = np.asarray(plan['original_validation_ids'])
        if original.shape != want.shape or not np.array_equal(original, want):
            raise IdentityError('original validation ids are not the allocation\'s exclusions')
        with np.load(data/'old_row_map.npz') as z:
            for k, want in plan['old_row_map'].items():
                if k not in z or z[k].shape != want.shape or not np.array_equal(z[k], want):
                    raise IdentityError(f'old_row_map column {k} is not the allocation\'s')


def _reconcile_reowned(data, manifest, source, num_classes):
    """Every exported training row is owned exactly once, at the recorded place, with the
    export's bytes and a consistent label, and its source id is the one the export's own
    position names in an independently recomputed historical selection; the excluded
    validation rows are owned nowhere."""
    if not (data/'old_row_map.npz').exists():
        raise IdentityError('a re-owned corpus records no old_row_map')
    with np.load(data/'old_row_map.npz') as z:
        m = {k: z[k] for k in ('export_cid', 'export_position', 'source_id', 'new_cid', 'new_position')}
    n_clients = len(manifest['clients'])
    prefixes = [int(c['old_training_rows']) for c in manifest['clients']]
    n_map = len(m['source_id'])
    for k, arr in m.items():
        if arr.ndim != 1 or len(arr) != n_map or not np.issubdtype(arr.dtype, np.integer):
            raise IdentityError(f'old_row_map column {k} is not one integer per mapped row')
    source_rows = int(manifest['source_rows'])
    # The historical selection and this seed's additions, recomputed from the labels
    # rather than read from the corpus, so the recorded orders are checked, not trusted.
    selection = recomputed_selection(data, manifest)
    labels, old, extra, _ = selection
    export_nold = []
    for e in range(TAPE_EXPORT_CLIENTS):
        exported = np.load(source/f'inputs/x{e}.npy', mmap_mode='r')
        exported_y = np.load(source/f'inputs/y{e}.npy', mmap_mode='r')
        with np.load(source/f'inputs/ids{e}.npz') as ids:
            subtype = ids['subtype'].astype(np.int64)
            export_positions = ids['position'].astype(np.int64)
        export_nold.append(len(exported))
        if len(export_positions) != len(exported) or export_positions.min() < 0 or export_positions.max() >= len(old):
            raise IdentityError(f'export client {e} names positions outside the historical selection')
        sel = np.flatnonzero(m['export_cid'] == e)
        positions = m['export_position'][sel]
        if len(sel) != len(exported) or not np.array_equal(np.sort(positions), np.arange(len(exported))):
            raise IdentityError(f'old_row_map does not cover export client {e} exactly once')
        # the anchor: the source id the export's own position names
        anchored = old[export_positions[positions]]
        if not np.array_equal(m['source_id'][sel], anchored):
            raise IdentityError(f'old_row_map source ids for export client {e} are not the export\'s source rows')
        for cid in np.unique(m['new_cid'][sel]):
            if not 0 <= int(cid) < n_clients:
                raise IdentityError(f'old_row_map names client {cid} outside the corpus')
            here = sel[m['new_cid'][sel] == cid]
            order = np.argsort(m['new_position'][here], kind='stable')
            here = here[order]
            new_pos, old_pos = m['new_position'][here], m['export_position'][here]
            if new_pos.min() < 0 or new_pos.max() >= prefixes[int(cid)]:
                raise IdentityError(f'client {cid}: an exported row is mapped outside its historical prefix')
            built = np.load(data/f'x{cid}.npy', mmap_mode='r')
            built_y = np.load(data/f'y{cid}.npy', mmap_mode='r')
            source_ids = np.load(data/f'source_ids{cid}.npy', mmap_mode='r')
            for start in range(0, len(here), 65536):
                stop = min(start+65536, len(here))
                a, b = new_pos[start:stop], old_pos[start:stop]
                if not np.array_equal(np.asarray(built[a]), np.asarray(exported[b])):
                    raise IdentityError(f'client {cid}: exported historical features differ from export client {e}')
                if not np.array_equal(_coarse(built_y[a], num_classes), np.asarray(exported_y[b])):
                    raise IdentityError(f'client {cid}: exported historical labels differ from export client {e}')
                if num_classes != 8 and not np.array_equal(np.asarray(built_y[a]), subtype[b]):
                    raise IdentityError(f'client {cid}: exported historical subtypes differ from export client {e}')
                if not np.array_equal(np.asarray(source_ids[a]), m['source_id'][here[start:stop]]):
                    raise IdentityError(f'client {cid}: source_ids{cid} disagree with the export\'s source rows')
            del built, built_y, source_ids
        del exported, exported_y
    # destination (client, position) pairs are a bijection over every historical prefix
    total = sum(export_nold)
    if n_map != total or sum(prefixes) != total:
        raise IdentityError('old_row_map and the historical prefixes do not cover the exported rows exactly')
    dest = m['new_cid'].astype(np.int64)*(max(prefixes)+1) + m['new_position'].astype(np.int64)
    if len(np.unique(dest)) != n_map:
        raise IdentityError('old_row_map sends two exported rows to one place')
    if len(np.unique(m['source_id'])) != n_map:
        raise IdentityError('old_row_map repeats a source row')
    # Every owned row is a selected source row: an exported one in its prefix, an
    # addition after it; and the excluded validation rows are owned nowhere.
    old_training = np.unique(m['source_id'])
    extra_set = np.sort(extra)
    for cid in range(n_clients):
        ids = np.load(data/f'source_ids{cid}.npy')
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or (ids.size and (ids.min() < 0 or ids.max() >= source_rows)):
            raise IdentityError(f'client {cid}: a source id lies outside the source')
        if not np.isin(ids[:prefixes[cid]], old_training).all():
            raise IdentityError(f'client {cid}: a historical prefix row is not an exported training row')
        added = ids[prefixes[cid]:]
        if not np.isin(added, extra_set).all():
            raise IdentityError(f'client {cid}: an added row is not in this seed\'s additional selection')
    expected = np.concatenate([old[np.load(source/f'inputs/ids{e}.npz')['original_validation']]
                               for e in range(TAPE_EXPORT_CLIENTS)])
    original = np.load(data/'original_validation_ids.npy')
    if not np.array_equal(original, expected):
        raise IdentityError('original validation ids differ from the export\'s excluded rows')
    owned = np.concatenate([np.load(data/f'source_ids{cid}.npy') for cid in range(n_clients)])
    if len(np.unique(owned)) != len(owned):
        raise IdentityError('a source row is owned by two clients')
    additional = np.load(data/'additional_validation_ids.npy')
    if not np.isin(additional, extra_set).all():
        raise IdentityError('an additional validation id is not in this seed\'s additional selection')
    excluded = np.concatenate((original, additional))
    if np.isin(excluded, owned).any():
        raise IdentityError('an excluded validation row is owned by a client')
    return selection


def verify_design(data, manifest, known_only=False):
    """Step 4: the role and window arrays agree with the declared design.

    Everything is recomputed from the declaration and the arrays, never read back from
    the manifest as the authority: holdings from the label
    arrays; the arrival presentation from the declaration and those holdings, then compared
    with the recorded table; each client's background weights from its historical prefix;
    and every window's full class composition against the plan those give. Ownership is
    held to its declared rule: a re-owned corpus's holdings are the matrix's division of
    each class; which rows each client owns is step 3's comparison with the planner.
    """
    import observation_design as od
    data = Path(data)
    try:
        design = od.check_manifest_agrees(manifest)
    except od.DesignError as exc:
        raise IdentityError(f'manifest disagrees with its design block: {exc}') from None
    if design['schema'] == 3:
        # Identity/role reconstruction ran in reconcile_history; enforce stream kind here.
        if known_only != (manifest.get('stream_kind') == 'known_only'):
            raise IdentityError('paired corpus stream kind disagrees with requested role')
        return
    num_classes, K = design['num_classes'], design['clients']
    if len(manifest['clients']) != K:
        raise IdentityError(f'manifest holds {len(manifest["clients"])} clients, design declares {K}')
    if design['history']['source'] == 'draw':
        _verify_drawn_history(data, manifest, design)
    ys = [np.load(data/f'y{cid}.npy', mmap_mode='r') for cid in range(K)]
    for cid, y in enumerate(ys):
        if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or (y.size and (y.min() < 0 or y.max() >= num_classes)):
            raise IdentityError(f'client {cid}: labels are not integers in [0, {num_classes})')
    holdings = np.stack([np.bincount(np.asarray(y), minlength=num_classes) for y in ys], axis=1)
    recorded_holdings = np.asarray(manifest.get('holdings'), dtype=np.int64)
    if recorded_holdings.shape != (K, num_classes) or not np.array_equal(recorded_holdings.T, holdings):
        raise IdentityError('holdings recorded in the manifest are not the label arrays\' holdings')
    _verify_ownership_rule(design, manifest, holdings)
    expected = od.arrival_counts(design, holdings)
    recorded = manifest.get('arrival_presentation') or {}
    if set(recorded) != {str(c) for c in expected}:
        raise IdentityError('arrival_presentation does not name exactly the declared arriving classes')
    for c, table in expected.items():
        got = np.asarray(recorded[str(c)])
        if got.shape != table.shape or not np.issubdtype(got.dtype, np.integer) or (got < 0).any():
            raise IdentityError(f'arrival_presentation for class {c} is not a table of non-negative integers per window and client')
        if not np.array_equal(got, table):
            raise IdentityError(f'arrival_presentation for class {c} is not what the declaration and the holdings give')
    intervals, size = design['observation_intervals'], design['window_size']
    key = 'known_only_windows' if known_only else 'windows'
    for cid, declared in enumerate(manifest['clients']):
        y = np.asarray(ys[cid])
        nold = int(declared['old_training_rows'])
        if not 0 <= nold <= len(y):
            raise IdentityError(f'client {cid}: historical prefix {nold} is outside its {len(y)} rows')
        weights = {c: int(np.count_nonzero(y[:nold] == c)) for c in design['initial_classes']}
        if declared.get('background_weights') is not None and {int(k): v for k, v in declared['background_weights'].items()} != weights:
            raise IdentityError(f'client {cid}: recorded background weights are not the historical prefix\'s composition')
        per_client = {c: table[:, cid] for c, table in expected.items()}
        try:
            plan = od.window_plan(design, weights, per_client, known_only)
        except od.DesignError as exc:
            raise IdentityError(f'client {cid}: the declaration gives no window plan: {exc}') from None
        with np.load(data/f'roles{cid}.npz') as z:
            windows = z[key]
            hist = np.concatenate([z[k] for k in ('fit', 'cal', 'val')])
        if windows.shape != (intervals, size):
            raise IdentityError(f'client {cid}: windows are {windows.shape}, design declares {(intervals, size)}')
        if len(np.unique(windows)) != windows.size:
            raise IdentityError(f'client {cid}: windows repeat a row')
        rows_n = len(y)
        _check_row_identities(cid, windows, hist, rows_n)
        for m, (w, demand) in enumerate(zip(windows, plan)):
            got = np.bincount(y[w], minlength=num_classes)
            want = np.zeros(num_classes, dtype=np.int64)
            for c, n in demand.items():
                want[c] = n
            if not np.array_equal(got, want):
                c = int(np.flatnonzero(got != want)[0])
                raise IdentityError(f'client {cid}: window {m+1} presents {got[c]} rows of class {c}, '
                                    f'the declaration gives {want[c]}')
        if np.intersect1d(windows, hist).size:
            raise IdentityError(f'client {cid}: windows overlap the historical roles')
        if len(np.unique(hist)) != len(hist):
            raise IdentityError(f'client {cid}: historical roles overlap one another')
        if rows_n != declared['training_rows']:
            raise IdentityError(f'client {cid}: partition holds {rows_n} rows, manifest declares {declared["training_rows"]}')
    del ys


def _verify_ownership_rule(design, manifest, holdings):
    """Holdings follow the declared ownership. Re-owned: each class is the matrix\'s exact
    division of its total. Export-owned: the path is recorded only for a design that
    reproduces it. Which rows each client owns is not a property of counts on either path;
    step 3 holds it to the planner\'s allocation (verify_planned_ownership)."""
    import observation_design as od
    path = manifest.get('ownership_path', 'export')
    num_classes, K = design['num_classes'], design['clients']
    if path == 'reowned':
        matrix = od.shares_matrix(design)
        for c in range(num_classes):
            want = od.divide_class(int(holdings[c].sum()), matrix[c])
            if [want[k] for k in range(K)] != holdings[c].tolist():
                raise IdentityError(f'class {c}: holdings are not the declared ownership\'s division of the class')
    elif not od.reproduces_export_ownership(design):
        raise IdentityError('export ownership is recorded for a design that does not reproduce it')


def _check_row_identities(cid, windows, hist, rows_n):
    """Row identities are integers inside the partition. Checked before any array is
    indexed by them: uniqueness alone is not enough, since a negative index is a valid
    Python lookup, so -1 and the last positive index name one observation while
    comparing as two distinct values through every other check."""
    for name, arr in (('windows', windows), ('historical roles', hist)):
        if not np.issubdtype(arr.dtype, np.integer):
            raise IdentityError(f'client {cid}: {name} are {arr.dtype}, not integer row identities')
        if arr.size and (arr.min() < 0 or arr.max() >= rows_n):
            raise IdentityError(
                f'client {cid}: {name} index outside [0, {rows_n}): '
                f'min {arr.min()}, max {arr.max()}')


def _verify_drawn_history(data, manifest, design):
    """Draw-mode roles: within the client's initial-class rows, disjoint, at the declared
    fraction and split, and reproducible from the recorded seed."""
    import observation_design as od
    seeds = manifest.get('history_seeds') or []
    if len(seeds) != design['clients']:
        raise IdentityError('a draw-mode corpus records one history seed per client')
    for cid in range(design['clients']):
        y = np.load(data/f'y{cid}.npy', mmap_mode='r')
        try:
            fit, cal, val = od.draw_history(design, np.asarray(y), int(seeds[cid]))
        except od.DesignError as exc:
            # `draw_history` refuses a split that realises a role with no row, which is a
            # corpus whose clients would run without a detector version; it is an entry
            # failure, so it is reported as one rather than as an unexpected DesignError.
            raise IdentityError(f'client {cid}: {exc}') from None
        with np.load(data/f'roles{cid}.npz') as z:
            for name, want in (('fit', fit), ('cal', cal), ('val', val)):
                if not np.array_equal(z[name], want):
                    raise IdentityError(f'client {cid}: drawn historical {name} rows are not the declared draw')
        del y


# The export anchor has ten clients whatever a corpus declares.
TAPE_EXPORT_CLIENTS = 10


def check_seed_role(role, seed, record, reserved_declared=None):
    """Step 8's role rule.

    A producer's seed must avoid the reserved set; a control's seed must be in it and not
    among the calibration seeds; an arrival consumer, adaptive or not, follows its declared
    policy.

    A producer consumes no record, so a reserved set read from one is empty for it and
    the rule it is meant to obey would never fire. It declares the set itself instead,
    and that declaration is what the record it goes on to produce must carry.
    """
    if role not in ROLES:
        raise IdentityError(f'unknown run role {role!r}; expected one of {ROLES}')
    if role == 'calibration':
        if reserved_declared is None:
            raise IdentityError(
                'a calibration producer declares its reserved control seeds; without them '
                'nothing establishes that it is not calibrating on a held-out seed')
        declared = _parse_seeds(reserved_declared)
        if not declared:
            raise IdentityError(
                'a calibration producer declares a non-empty reserved control set; an empty '
                'one satisfies the rule without holding anything back')
        if seed in declared:
            raise IdentityError(f'seed {seed} is reserved for control evaluation and cannot calibrate')
        return
    reserved = _seed_list(record, 'reserved') if record else set()
    calibration = _seed_list(record, 'seeds') if record else set()
    if role == 'reference':
        return
    if role == 'control':
        if seed not in reserved:
            raise IdentityError(f'seed {seed} is not in the record\'s reserved control seeds {sorted(reserved)}')
        if seed in calibration:
            raise IdentityError(f'seed {seed} produced this calibration and cannot also be its control')
    elif seed in reserved:
        raise IdentityError(f'seed {seed} is reserved for control evaluation and cannot run arrivals')


def _parse_seeds(raw):
    try:
        return {int(s) for s in str(raw).split(',') if s.strip()}
    except ValueError:
        raise IdentityError(f'not a seed list: {raw!r}') from None


def _seed_list(record, field):
    raw = record.get(field)
    if raw in (None, '', 'none'):
        if field == 'reserved':
            raise IdentityError('calibration record declares no reserved control seeds')
        return set()
    return _parse_seeds(raw)


def verify_entry(data, manifest, role, seed, cfg=None, record=None, known_only=False,
                 required=(), source=None, reserved_declared=None, transfer=None,
                 record_digest=None):
    """The entry sequence, run before any model is created or fitted.

    Producers execute 1 to 4 and 8, and still compute and persist their own procedure
    identity: skipping the record-dependent steps waives those checks, not identity
    construction. Both consumer roles execute all eight.

    With `record_digest`, the record read must be exactly that calibration
    (`calibration_compat.record_digest`, over every field of the record, thresholds
    included); anything else is refused before it is used. A consumer records the digest
    of the record it read either way.

    Step 5 compares the record's stored identity components with this run's on
    `COMPATIBILITY_COMPONENTS`. The source code is not compared; both procedure identities
    and the differing source files are returned as `calibration_source` for the run to
    record.

    With `transfer`, a declaration read by `calibration_compat.load_transfer`, steps 5 to 7
    are replaced by the two-level verifier `calibration_compat.verify_transfer`, where every
    difference in a compatibility component or in the scope has to be named in the
    declaration.
    """
    if role not in ROLES:
        raise IdentityError(f'unknown run role {role!r}; expected one of {ROLES}')
    source = SOURCE if source is None else source
    scope_permissions = []
    inventory = verify_files(data, manifest, required)                       # 1 and 2
    identity, components = procedure_identity(data, manifest, source)
    reconcile_history(data, manifest, source)                                # 3
    verify_design(data, manifest, known_only)                                # 4
    transferred, calibration_source, calibration_record_digest = None, None, None
    if role in CONSUMER_ROLES:
        if record is None:
            raise IdentityError(f'a {role} run requires a bound calibration record')
        from calibration_compat import record_digest as digest_of
        calibration_record_digest = digest_of(record)
        if record_digest is not None and record_digest != calibration_record_digest:
            raise IdentityError(f'the calibration record digests to {calibration_record_digest}, '
                                f'not to the pinned {record_digest}: it is not the record this '
                                f'run was launched to read')
        calibration_source = source_comparison(record.get('components'), components,
                                               record.get('base'), identity)
        if transfer is not None:
            from calibration_compat import verify_transfer
            transferred = verify_transfer(transfer, record, cfg, components, identity)
            scope_permissions = transferred['scope_permissions']
        else:
            # The record's own integrity first: its stored components reproduce its base.
            from calibration_compat import require_observation_record
            require_observation_record(record)
            problems = compatibility_problems(record.get('components'), components)  # 5
            if problems:
                raise IdentityError('the calibration record is not compatible with this run: '
                                    + '; '.join(problems))
            from calibration_compat import validate_calibration
            scope_permissions = validate_calibration(record, cfg, components)   # 6 and 7
    elif record is not None:
        raise IdentityError(f'a {role} run must not consume a calibration record')
    elif record_digest is not None:
        raise IdentityError(f'a {role} run consumes no record, so it is pinned to none')
    elif transfer is not None:
        raise IdentityError(f'a {role} run consumes no record, so it declares no transfer')
    if manifest['seed'] != seed:                                             # 8
        raise IdentityError(f'manifest seed {manifest["seed"]} is not the declared seed {seed}')
    check_seed_role(role, seed, record, reserved_declared)
    return {'procedure_identity': identity, 'components': components,
            'verification_identity': verification_identity(),
            'provenance': provenance(data, manifest), 'inventory': inventory,
            # empty unless this run read a record derived under another arm, which the
            # narrow permission in calibration_compat allows in exactly one direction
            'scope_permissions': scope_permissions,
            # None unless this run read a record under a declared transfer; the run writes
            # it beside started.json so the differences it carried are on the record
            'transfer': transferred,
            # None unless this run read a record: the record's procedure identity beside
            # this run's, and the source files whose hashes differ between the two
            'calibration_source': calibration_source,
            # None unless this run read a record: the digest of the calibration it read
            'calibration_record_digest': calibration_record_digest}
