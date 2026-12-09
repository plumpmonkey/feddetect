"""The class t-SNE figure beside the class-overlap heatmap.

Draws exactly the sample of the overlap heatmap (conditions.class_overlap: 2,000 rows of each
class from the seed-110 base-condition corpus, generator seed 20261129) by the same
deterministic procedure, and checks agreement with the heatmap's rounded distance matrix in
derived/figures/class_overlap.json, which conditions.class_overlap writes.

Writes journey_class_tsne.pdf and its wrapper journey_class_tsne.tex, and
derived/figures/class_tsne.json with the values below.

Two things are measured besides the picture:
- the class composition of each observation's ten nearest neighbours in the 46
  standardised features, which does not depend on the embedding;
- how far the embedding keeps those neighbourhoods, and whether the composition read
  from the embedding is stable across perplexity and initialisation.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from analysis.figures import conditions as c
from analysis.figures.common import CORPUS_NAME, INPUTS, NAMES, ORDER, figures_dir, output, records_dir, sha

K = 10                                   # neighbours per observation
MAIN = dict(perplexity=30, random_state=0)
CHECKS = [dict(perplexity=30, random_state=1), dict(perplexity=50, random_state=0)]
HIGHLIGHT, BENIGN, OTHER = '#0b3a50', '#e3a36f', '#d9d9d9'


def sample(corpus=None):
    """The overlap heatmap's sample, drawn by the same code path in the same order."""
    root, prov = c.corpus_files(corpus)
    files = prov['files']
    for name in [f'x{k}.npy' for k in range(10)] + [f'y{k}.npy' for k in range(10)]:
        path = root / name
        digest = sha(path.read_bytes())
        assert digest == files[name], name
        INPUTS[f'corpus:{CORPUS_NAME}/{name}'] = digest
    ys = [np.load(root / f'y{k}.npy') for k in range(10)]
    xs = [np.load(root / f'x{k}.npy', mmap_mode='r') for k in range(10)]
    labels = np.concatenate(ys)
    owner = np.concatenate([np.full(len(y), k) for k, y in enumerate(ys)])
    local = np.concatenate([np.arange(len(y)) for y in ys])
    rng = np.random.default_rng(c.OVERLAP_SEED)
    samples = {}
    for k in range(8):
        pick = rng.choice(np.flatnonzero(labels == k), size=c.PER_CLASS, replace=False)
        parts = []
        for client in range(10):
            rows = local[pick[owner[pick] == client]]
            parts.append(np.asarray(xs[client][np.sort(rows)], dtype=np.float64))
        samples[k] = rng.permutation(np.concatenate(parts))
    # Agreement with the heatmap's rounded distance matrix.
    D, _, _ = c.mean_js(samples, 'width')
    published = json.loads((records_dir() / 'class_overlap.json').read_text())
    M = D[np.ix_(ORDER, ORDER)]
    assert np.allclose(np.round(M, 4), np.array(published['matrix_equal_width']), atol=1e-4)
    return root, prov, samples


def neighbours(X, k):
    """Indices of each row's k nearest other rows. An exact duplicate can be returned
    before the row itself, so the row is removed wherever it appears."""
    idx = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(X).kneighbors(X, return_distance=False)
    out = np.empty((len(X), k), dtype=np.int64)
    for i, row in enumerate(idx):
        row = row[row != i]
        out[i] = row[:k]
    return out


def composition(nn, y):
    """Share of each class's neighbours that belong to each class, rows in ORDER."""
    C = np.zeros((8, 8))
    for a in range(8):
        counts = np.bincount(y[nn[y == a]].ravel(), minlength=8)
        C[a] = counts / counts.sum()
    return C[np.ix_(ORDER, ORDER)]


def preservation(nn_high, nn_low):
    return float(np.mean([len(set(h) & set(l)) / len(h) for h, l in zip(nn_high, nn_low)]))


def embed(X, perplexity, random_state):
    return TSNE(n_components=2, perplexity=perplexity, init='pca', learning_rate='auto',
                max_iter=1000, random_state=random_state, n_jobs=-1).fit_transform(X)


def figure(E, y):
    """A 3 x 3 grid filling the text width: eight panels, one per class, and the legend in the
    ninth cell, so each panel is about 1.8 inches across."""
    fig, axes = plt.subplots(3, 3, figsize=(c.WIDTH, 6.2), layout='constrained')
    benign = y == 0
    for ax, cls in zip(axes.ravel(), ORDER):
        this = y == cls
        rest = ~this & ~benign
        ax.scatter(E[rest, 0], E[rest, 1], s=.8, c=OTHER, lw=0, rasterized=True)
        if cls != 0:
            ax.scatter(E[benign, 0], E[benign, 1], s=.8, c=BENIGN, lw=0, rasterized=True)
        ax.scatter(E[this, 0], E[this, 1], s=1.1, c=HIGHLIGHT, lw=0, rasterized=True)
        ax.set_title(NAMES[cls], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal', adjustable='datalim')
        # A light frame around each panel, so its title cannot be read as the next panel's.
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color('#9a9a9a')
            s.set_linewidth(.6)
    key = axes.ravel()[-1]
    key.axis('off')
    handles = [plt.Line2D([], [], ls='', marker='o', ms=5, color=HIGHLIGHT, label='Class named in\nthe panel title'),
               plt.Line2D([], [], ls='', marker='o', ms=5, color=BENIGN, label='Benign'),
               plt.Line2D([], [], ls='', marker='o', ms=5, color=OTHER, label='Other classes')]
    key.legend(handles=handles, loc='center', frameon=False, labelspacing=1.2, fontsize=8)
    return fig


def main(corpus=None):
    root, prov, samples = sample(corpus)
    X = np.concatenate([samples[k] for k in range(8)])
    y = np.concatenate([np.full(len(samples[k]), k) for k in range(8)])
    nn_high = neighbours(X, K)
    high = composition(nn_high, y)

    runs = {}
    for params in [MAIN] + CHECKS:
        E = embed(X, **params)
        nn_low = neighbours(E, K)
        key = f"perplexity {params['perplexity']}, seed {params['random_state']}"
        runs[key] = dict(embedding=E, preservation=preservation(nn_high, nn_low),
                         composition=composition(nn_low, y))
    main_key = f"perplexity {MAIN['perplexity']}, seed {MAIN['random_state']}"
    fig = figure(runs[main_key]['embedding'], y)
    c.save(fig, 'journey_class_tsne', [f'corpus {CORPUS_NAME}: x*.npy, y*.npy',
                                       f'the overlap sample: {c.PER_CLASS} rows per class, seed {c.OVERLAP_SEED}',
                                       f't-SNE {main_key}, PCA initialisation, 1,000 iterations'])
    caption = ('t-SNE projection (perplexity 30) of the 16,000 standardised observations of '
               'Figure~\\ref{fig:journey-class-overlap}. Every panel shows the same '
               'embedding and highlights its named class. Distances between groups and group sizes are not '
               'interpretable.')
    path = figures_dir() / 'journey_class_tsne.tex'
    path.write_text('\n'.join([
        '% Generated by analysis/figures/class_tsne.py.',
        r'\begin{figure}[htbp]', r'\centering',
        r'\includegraphics[width=\linewidth]{feddetect/figures/journey_class_tsne.pdf}',
        rf'\caption{{{caption}}}', r'\label{fig:journey-class-tsne}', r'\end{figure}', '']))
    output(path, ['journey_class_tsne.pdf'])

    names = [NAMES[k] for k in ORDER]
    values = dict(
        manifest_sha256=prov['manifest_sha256'], per_class=c.PER_CLASS, seed=c.OVERLAP_SEED,
        neighbours=K, order=names,
        composition_46_features=np.round(high, 4).tolist(),
        same_class_share_46_features=dict(zip(names, np.round(np.diag(high), 4).tolist())),
        benign_share_46_features=dict(zip(names, np.round(high[:, 0], 4).tolist())),
        embeddings={key: dict(neighbourhood_preservation=round(r['preservation'], 4),
                              same_class_share=dict(zip(names, np.round(np.diag(r['composition']), 4).tolist())),
                              benign_share=dict(zip(names, np.round(r['composition'][:, 0], 4).tolist())))
                    for key, r in runs.items()},
        figure=main_key)
    (records_dir() / 'class_tsne.json').write_text(json.dumps(values, indent=1) + '\n')
