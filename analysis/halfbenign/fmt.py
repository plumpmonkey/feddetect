"""Table writing and number formatting. Every table is written three times under
derived/halfbenign/tables/: <name>.csv at full precision, <name>.md for reading with its note,
and <name>.tex as a booktabs tabular (the note stays in the Markdown)."""
import csv
import math
import re

from analysis.halfbenign import common as C

NO_OUTPUT = 'n.o.'          # the class had no output that round, so its recall is zero by construction
UNDEFINED = 'undef.'        # no test observation was predicted as the class


def isnan(x):
    return x is None or x == '' or (isinstance(x, float) and math.isnan(x))


def pct(x, nd=1):
    return UNDEFINED if isnan(x) else f'{100 * float(x):.{nd}f}'


def num(x, nd=1, sign=False):
    if isnan(x):
        return '---'
    return f'{float(x):+.{nd}f}' if sign else f'{float(x):.{nd}f}'


def count(x):
    return '---' if isnan(x) else f'{int(round(float(x))):,}'


def seeds(cells):
    return ' / '.join(str(c) for c in cells)


def signed(y, nd=1):
    """A signed difference; one that rounds to zero is written without a sign."""
    s = f'{float(y):+,.{nd}f}'
    return s[1:] if float(s.replace(',', '')) == 0 else s


def mean_range(vals, scale=1.0, nd=1, sign=False):
    """Mean and range over the defined values, with the count when any value is undefined."""
    v = [float(x) * scale for x in vals if not isnan(x)]
    if not v:
        return '---'
    f = (lambda y: signed(y, nd)) if sign else (lambda y: f'{y:,.{nd}f}')
    s = f'{f(sum(v) / len(v))} ({f(min(v))} to {f(max(v))})'
    return s if len(v) == len(vals) else f'{s}, n = {len(v)} of {len(vals)}'


def _tex(cell):
    s = str(cell)
    for a, b in (('\\', '\\textbackslash{}'), ('&', '\\&'), ('%', '\\%'), ('#', '\\#'), ('_', '\\_'),
                 ('−', '$-$'), ('≥', '$\\geq$'), ('≤', '$\\leq$'), ('–', '--'), ('×', '$\\times$'),
                 ('≈', '$\\approx$'), ('→', '$\\rightarrow$')):
        s = s.replace(a, b)
    return re.sub(r'(?<![\w$])-(?=\d)', '$-$', s)      # a minus sign, not a hyphen, before a number


def write(name, header, rows, csv_rows=None, note=None, align=None):
    """rows: formatted cells; csv_rows: full-precision dicts (default: the formatted rows)."""
    TABLES = C.tables_dir()
    full = csv_rows if csv_rows is not None else [dict(zip(header, r)) for r in rows]
    if full:
        keys = []
        for r in full:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(TABLES / f'{name}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in full:
                w.writerow({k: ('' if isnan(v) else v) for k, v in r.items()})
    with open(TABLES / f'{name}.md', 'w') as f:
        f.write('| ' + ' | '.join(header) + ' |\n')
        f.write('|' + '|'.join('---' for _ in header) + '|\n')
        for r in rows:
            f.write('| ' + ' | '.join(str(x) for x in r) + ' |\n')
        if note:
            f.write('\n' + note.strip() + '\n')
    align = align or 'l' * min(2, len(header)) + 'r' * max(0, len(header) - 2)
    tex = ['\\begin{tabular}{' + align + '}', '\\toprule', ' & '.join(_tex(h) for h in header) + ' \\\\', '\\midrule']
    tex += [' & '.join(_tex(c) for c in r) + ' \\\\' for r in rows]
    tex += ['\\bottomrule', '\\end{tabular}']
    (TABLES / f'{name}.tex').write_text('\n'.join(tex) + '\n')
    print(f'{name}: {len(rows)} rows')
