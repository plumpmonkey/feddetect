# Analysis

`python -m analysis` regenerates every table and figure of the paper that is computed from
runs. It reads the results archive and writes to `output/`:

| Directory | Contents |
|---|---|
| `output/derived/<package>/` | intermediate tables, one directory per package below |
| `output/paper/tables/`, `output/paper/figures/` | the paper's tables and figures, under the file names the manuscript inputs |

The packages run in this order, and each can also be run on its own with
`python -m analysis.<package>`:

| Package | Runs read | Produces |
|---|---|---|
| `base` | the base condition (abundant-first): controls, arrival runs of FedDetect, periodic annotation and the no-expansion baseline, both references, and the 19 calibration records | per-round records, confirmations, label use by purpose and class, recall trajectories and endpoints, and the regional tests of the monitor |
| `flagging` | the base condition's controls and arrival runs | the share of each region's observations flagged per window |
| `overall` | the base condition's final aggregate models | the overall performance and per-class precision and F1 tables |
| `conditions` | rare-first, less and more Spoofing, skewed HalfBenign and OneClass, with the base condition | discovery, recognition, support and adoption by condition, and the evaluation of saved client models on the common test |
| `halfbenign` | the HalfBenign study's two allocations | discovery, recall and Benign flagging by allocation, controls and calibration |
| `finer_labels` | the 34-class condition and the base condition | the per-type recall table and figure, and retention at each expansion |
| `figures` | the intermediate tables of the packages above | the paper's charts and the tables built with them |

The `conditions` package evaluates saved client models on the common test population, so it
needs the prepared export (`--export`, default `data/export`). The `figures` package draws a
sample of the base condition's seed-110 corpus for the class-overlap and t-SNE figures
(`--corpus`, default `data/corpora/stratified10-five-abundant-first-seed110`).

Displays that are drawn rather than computed (the architecture, round-order and monitor
diagrams, the rule tables and the condition tables) are not generated.

## The results archive

The archive is deposited at Zenodo, https://doi.org/10.5281/zenodo.25017463.

The archive holds a reduced copy of every run the paper reports, 72 in the main conditions
and 88 in the HalfBenign study. The 76 calibration producers of the main conditions are
not archived as runs, but the calibration records the analysis reads are included.
Its root is `results/` or the directory in `FEDDETECT_RESULTS`.

```
runs.csv                          run_id, study, condition, seed, role, policy
runs/<run_id>/                    files of one run, in the layout the runner wrote them
    started.json, complete.json   configuration, provenance and final metrics
    config.yaml                   the resolved run configuration
    rNN-aggregate.json            the aggregate model's evaluation on the common test, per round
    rNN-cK.json                   client K's report for round NN: monitoring, annotation, fitting
    annotation/                   client ledgers, states and detector-version indices
    rNN-*.npz                     saved weights, only for the rounds the analysis evaluates
    local-eval.json               client models evaluated at rounds 3, 29 and 57
    acceptance.json               the completion check the run passed before it was collected
records/<name>/alarm.txt          calibration records: the pooled records of the base, 34-class
                                  and HalfBenign-study conditions, and the base condition's
                                  nineteen producer records
corpora/<corpus>/manifest.json    the manifests of the corpora the runs used
supporting/stream-labels/         results of the earlier training study plotted in the
                                  stream-labels figure, supplied as data
```

A run id names its condition, seed, role and, for the periodic arm, its policy, for example
`stratified10-five-abundant-first-seed110-arrival-periodic`. The ids are those of
`run_experiments.py`. An archived run holds only the files the analysis reads from it, so
the set differs between runs: a run whose per-round reports are all the analysis needs holds
those alone. Where the analysis reads the summary the run's completion check wrote, the run
holds it as `acceptance.json` or `observation_report.json`.

Each corpus manifest records the SHA-256 digest of every array of the corpus. A corpus built
with `build_observation_data.py` from an export made by `prepare_data.py` has the same arrays,
so its manifest differs from the archived one only in the digest of the export it names.
