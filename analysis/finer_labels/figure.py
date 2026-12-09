"""The figure of the 34-class condition: recall of each arriving type at round 57 under FedDetect,
the chronological reference and the full-access reference, from the measures in fine34.json.
Written as fine34_type_recall.pdf and .png under derived/finer_labels/figures/ and paper/figures/.
"""
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from analysis import results  # noqa: E402
from analysis.finer_labels.measures import APPROACHES, LABEL  # noqa: E402
from analysis.finer_labels.tables import entry  # noqa: E402


def figure(D, seeds):
    """Recall of each arriving type at round 57, one marker per seed and approach, with the families
    separated by vertical lines."""
    fig, ax = plt.subplots(figsize=(6.8, 3.6), constrained_layout=True)
    colours = {'arrival': '#166b91', 'chronological': '#267d5b', 'supervised': '#69549c'}
    marker = {'arrival': 'o', 'chronological': 's', 'supervised': '^'}
    for k, r in enumerate(APPROACHES):
        for i, c in enumerate(D['arriving']):
            for s in seeds:
                v = (entry(D, s, r) or {}).get('recall_57', {}).get(c)
                if v is None:
                    continue
                ax.scatter(i + (k - 1) * 0.24, 100 * v, s=13, color=colours[r], marker=marker[r], label=LABEL[r] if (i == 0 and s == seeds[0]) else None, zorder=3)
    ax.set_xticks(range(len(D['arriving'])))
    ax.set_xticklabels([D['names'][c].replace('_', ' ') for c in D['arriving']], rotation=60, ha='right', fontsize=6.5)
    ax.set_ylabel('Recall at round 57 (%)'); ax.set_ylim(-3, 103); ax.set_xlim(-0.6, len(D['arriving']) - 0.4)
    ax.grid(axis='y', color='.9', lw=.5)
    edges = [i for i in range(1, len(D['arriving'])) if D['family'][D['arriving'][i]] != D['family'][D['arriving'][i - 1]]]
    for x in edges:
        ax.axvline(x - 0.5, color='#bbbbbb', linewidth=0.6)
    bounds = [-0.5] + [x - 0.5 for x in edges] + [len(D['arriving']) - 0.5]
    fams = list(dict.fromkeys(D['family'][c] for c in D['arriving']))
    for f, a, b in zip(fams, bounds[:-1], bounds[1:]):
        ax.text((a + b) / 2, 104.5, f, ha='center', va='bottom', fontsize=6.5, color='.3')
    fig.legend(frameon=False, fontsize=7, ncol=3, loc='outside upper center', scatterpoints=1)
    # Saved once and copied: each further save of a figure under constrained layout reruns the layout,
    # which can move the tight bounding box by a fraction of a point.
    out = results.output_dir('derived', 'finer_labels', 'figures')
    fig.savefig(out / 'fine34_type_recall.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    fig.savefig(out / 'fine34_type_recall.png', dpi=200, bbox_inches='tight', metadata={'Software': None})
    plt.close(fig)
    for name in ('fine34_type_recall.pdf', 'fine34_type_recall.png'):
        shutil.copyfile(out / name, results.output_dir('paper', 'figures') / name)
