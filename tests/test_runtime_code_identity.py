"""
The runtime code a run records and rechecks at its end is the code it runs.

`run_observation_annotated.CODE_FILES` is hashed into each run's `code` provenance at the start
and again at the end, where a difference fails the run as "code changed during run". A module the
runner executes and the list omits escapes both, although the procedure identity binds it at
entry.

    python -m pytest tests/test_runtime_code_identity.py
"""
import sys
from pathlib import Path

import observation_identity as oi
import run_observation_annotated as runner

ROOT = Path(runner.__file__).resolve().parent
# Files of the procedure identity that configure a run and describe its corpus rather than execute
# in its rounds. Entry verification binds them, and the runner reads them before its first round.
DESIGN_FILES = {'observation_design.py', 'build_observation_data.py', 'paired_benign.py', 'design_base_observation.py',
                'includes/mapping.py', 'dataset.py'}


def test_every_procedure_module_the_runner_executes_is_in_its_runtime_code():
    import adaptive_allocation  # noqa: F401  imported by the client only when a session draw is divided
    import client  # noqa: F401
    import improved_server  # noqa: F401
    loaded = {str(Path(m.__file__).resolve().relative_to(ROOT)) for m in list(sys.modules.values())
              if getattr(m, '__file__', None) and Path(m.__file__).resolve().is_relative_to(ROOT)}
    executed = (loaded & set(oi.PROCEDURE_CODE_FILES)) - DESIGN_FILES
    assert executed - set(runner.CODE_FILES) == set()
    assert {'regional_evidence.py', 'adaptive_allocation.py'} <= set(runner.CODE_FILES)


def test_every_runtime_file_exists_and_is_bound_by_the_procedure_identity():
    assert all((ROOT / f).is_file() for f in runner.CODE_FILES)
    assert set(runner.CODE_FILES) <= set(oi.PROCEDURE_CODE_FILES)
