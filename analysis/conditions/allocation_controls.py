"""The paper's table of historical fitting supply, thresholds and known-only controls by client
allocation (`tab:allocation-controls`), written to paper/tables/allocation_controls.tex.

Fitting observations are the federation's historical fitting rows of the method corpora at seeds
110 to 112 (T4_history, `fit, federation`), which must be the same at every seed. The threshold
is the calibration record's log10 tau, read from the control runs (T9_controls, `tau`), and must
be the same for the three controls of an allocation. A control alarms when it has at least one
alarmed round; the labels are those its clients revealed, listed by control seed.
"""
import pandas as pd

from analysis import results
from analysis.conditions import common as C

LABELS = ((C.BASE, 'Base'), (C.ALLOCATIONS[0], 'Skewed HalfBenign'), (C.ALLOCATIONS[1], 'OneClass'))


def grouped(n):
    """An integer with LaTeX thousands separators."""
    return f'{int(n):,}'.replace(',', '{,}')


def rows():
    tables = C.derived('tables')
    history = pd.read_csv(tables / 'T4_history.csv', dtype=str).set_index('condition')
    controls = pd.read_csv(tables / 'T9_controls.csv')
    out = []
    for cond, label in LABELS:
        fit = history.loc[C.SHORT[cond], 'fit, federation']
        assert ' to ' not in fit, (cond, fit)
        z = controls[controls.condition == cond].sort_values('seed')
        assert tuple(z.seed) == C.CONTROL_SEEDS[cond], (cond, tuple(z.seed))
        tau = z.tau.unique()
        assert len(tau) == 1, (cond, tau)
        alarming = int((z.alarmed_rounds > 0).sum())
        labels = ', '.join(grouped(n) for n in z.labels_total)
        out.append(f'{label} & {grouped(fit.replace(",", ""))} & ${tau[0]:.3f}$ & {alarming} of {len(z)} & {labels} \\\\')
    return out


def main():
    body = '\n'.join(rows())
    tex = f"""% Historical supply, thresholds and known-only controls for each client allocation, from
% tables/T4_history.csv (fit, federation) and tables/T9_controls.csv (threshold, alarmed rounds,
% labels acquired). Base controls are seeds 100 to 102, the others 200 to 202.
\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Historical fitting observations, thresholds and known-only controls by allocation.}}
\\label{{tab:allocation-controls}}
\\begin{{tabular}}{{lrrrr}}
\\toprule
Allocation & Fitting & $\\log_{{10}}\\tau$ & Controls & Labels revealed \\\\
 & observations & & alarming & by control \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}

\\smallskip
\\begin{{minipage}}{{0.9\\linewidth}}\\footnotesize
Fitting observations and labels are federation totals. Labels are listed by control seed, 100 to 102 for the base and 200 to 202 for the other allocations.
\\end{{minipage}}
\\end{{table}}
"""
    path = results.output_dir('paper', 'tables') / 'allocation_controls.tex'
    path.write_text(tex)
    print(f'{path.name}: {len(LABELS)} rows')


if __name__ == '__main__':
    main()
