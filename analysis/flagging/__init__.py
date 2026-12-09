"""Flagged shares of the monitor by region, against each region's calibration share, in the base condition.

`python -m analysis.flagging` writes derived/flagging/arrival/region_flags.csv and
region_scores.csv (analysis.flagging.arrival) and derived/flagging/control/region_flags.csv
(analysis.flagging.control).
"""
from analysis import results

COND = 'stratified10-five-abundant-first'
REGIONS = {0: 'Benign', 1: 'DDoS', 7: 'DoS'}


def run_dir(seed, role):
    """The base condition's run of a role at a seed, under the alarm-triggered policy."""
    found = results.select(condition=COND, seed=seed, role=role, policy='session')
    if len(found) != 1:
        raise LookupError(f'{COND} {role} seed {seed}: {len(found)} runs in the archive')
    return results.run_dir(found[0]['run_id'])
