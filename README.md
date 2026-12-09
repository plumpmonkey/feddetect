# FedDetect

This repository contains the code and the experiment definitions behind the paper
*FedDetect: Empirical Limits of Discovering and Learning Emerging Attacks with Few Labels in
Federated Intrusion Detection*, which is not yet published (see Citation below). The paper
also forms the FedDetect part of the PhD thesis *Federated Intrusion Detection under Data
Heterogeneity and Emerging Attacks*.

FedDetect is a federated intrusion detection procedure for traffic whose attack classes
change over time. Each client monitors its own traffic against the classes the federation
already knows, and requests a small number of labels when that traffic departs from them.
When the returned labels confirm a new class, the shared model gains an output for it, every
existing output is preserved, and the federation goes on learning and monitoring the class.
The experiments use CICIoT2023 and simulate ten clients (seven in one condition) observing a
stream into which five attack families arrive one after another.

The results are reproduced in three steps. A preparation script builds the data from the
public CICIoT2023 files, a driver runs every experiment the paper reports, and the analysis
package regenerates the tables and figures from the published results archive.

## Contents

| Path | What it holds |
|---|---|
| `prepare_data.py` | builds the historical export from the CICIoT2023 CSV files |
| `build_observation_data.py`, `paired_benign.py` | build a corpus for one condition and seed: the client partition, the historical roles and the observation windows |
| `conditions/` | the declared traffic conditions, one JSON file each, described in `conditions/README.md` |
| `run_observation_annotated.py` | FedDetect, one round at a time, in the roles `calibration`, `control`, `arrival` and `nonadaptive`, under session or periodic label acquisition |
| `run_observation_chronological.py` | the chronological full-label reference: FedAvg on the traffic FedDetect is presented, with every presented label |
| `run_observation_supervised.py` | the full-access reference: FedAvg with every training row labelled from the first round |
| `set_alarm_k.py`, `calibration_compat.py` | pool calibration runs into a record of the alarm threshold, and decide whether a run may read a record |
| `run_experiments.py` | the runs the paper reports and the commands that produce them |
| `analysis/` | regeneration of the paper's tables and figures |
| `client.py`, `improved_server.py`, `knowledge.py`, `model.py`, `model_expansion.py` | the federation: the client's annotation round and fitting, the server's report processing and evaluation, the class-to-output mapping and output expansion |
| `lifecycle.py`, `annotation.py`, `regional_evidence.py`, `acquisition_sessions.py` | the monitor and its references, the label ledger and allocator, the regional drift evidence and the acquisition sessions |
| `observation_design.py`, `observation_protocol.py`, `observation_identity.py`, `observation_execution.py` | condition declarations, the run configuration, the identities that bind a run to its data, and the serial and process-pool backends |
| `preflight_observation.py`, `observation_fixture.py`, `tests/` | an end-to-end check of every runner on a miniature corpus, and the unit tests |

The code retains an Other output and a SMOTE option from an earlier design. Both are off in
every run of the paper.

## Requirements

The code runs on CPU under Linux with Python 3.12. `requirements.txt` pins every package
at the version the paper's runs used. Install the set exactly as pinned, without dependency
resolution, because Flower 1.22 declares an older protobuf than TensorFlow 2.20 requires
and the two run together with the pinned version. PyTorch's CPU build comes from PyTorch's
own index:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

A run uses up to 7 GB of memory and preparing the data about 12 GB. The corpus builder and
the runners stop if less than 8 GB of memory remains available while they work, so a
machine with at least 24 GB is advisable for one step at a time. A corpus occupies about
1.8 GB on disk and is needed only while its runs execute.

## Data

Download the CSV release of CICIoT2023 (169 files named `part-*.csv`) from the Canadian
Institute for Cybersecurity and place the files in `data/CICIoT2023/`. Then run

```bash
python prepare_data.py --csv-dir data/CICIoT2023
```

The sorted files are split by count: the first 80 per cent form the training source and the
last 5 per cent the common test population. The script selects a stratified tenth of the
training source with seed 42, partitions it over ten clients, standardises the features on
the historical rows of the initially known classes, and writes the export to `data/export/`
with a manifest of SHA-256 digests. It takes about ten minutes. Every corpus is built from
the export and the CSV files.

## Checking the installation

```bash
python -m pytest -q                        # the unit tests
python preflight_observation.py            # every runner and role on a miniature corpus
```

The unit tests take about ten minutes with `pytest -n 8 --dist loadfile` (pytest-xdist). The
preflight builds its own synthetic corpus, needs no dataset, and takes about two and a half
hours.

## Running the experiments

`run_experiments.py` holds the paper's runs: 148 in the main conditions and 88 in the
HalfBenign study. Each run has an id such as `stratified10-five-abundant-first-seed110-arrival`.

```bash
python run_experiments.py list --condition stratified10-five-abundant-first
python run_experiments.py run stratified10-five-abundant-first-seed110-chronological
python run_experiments.py commands --study main > main.sh
```

A run of FedDetect reads the alarm threshold of its condition, which is calibrated on
nineteen runs that see only the initially known classes. Runs therefore go in stages: build
the seed-42 reference corpus where the HalfBenign study needs it, build the corpora, run the calibration producers, pool each condition's producers into its
record (`python run_experiments.py record <condition>`), and run the controls, arrival runs
and references. `commands` prints the commands of the selected runs, and of the calibration
producers any of them depends on, in that order. Within a stage the commands are
independent, so they can be spread over several machines, each with the repository, the
export and the corpus of the run it executes. A corpus links to the export's test arrays by
absolute path, so keep the repository at the same path on every machine or build the corpus
where it is used. The runners make their inputs read-only while they run, so runs that share
a corpus or the export should not run concurrently on one machine or shared file system.

A run writes to `runs/<run id>/`. To pool a condition's record, its nineteen producer
directories must be on one machine; the record is `data/records/<condition>/alarm.txt`, and
the `alarm.txt.identity-*.json` files written beside it travel with it to every machine that
runs a consumer. A run that reads a record is pinned to it: the command passes the record's
digest (`python calibration_compat.py digest <record>`), and the runner refuses a record
whose digest differs.

| Condition | Runs | Hours per run |
|---|---|---|
| Abundant-first, the base condition | 19 calibration, 3 controls, 15 at the arrival seeds | 0.4 to 1.5 |
| Rare-first, less Spoofing, more Spoofing | 6 each, reading the base condition's record | 0.5 to 1.5 |
| Skewed HalfBenign, OneClass | 19 calibration, 3 controls, 9 at the arrival seeds, each | 0.4 to 1.1 |
| Finer labels, 34 classes | 19 calibration, 3 controls, 9 at the arrival seeds | 0.5 to 2.2 |
| HalfBenign study, two allocations | 19 calibration, 10 controls, 15 at the arrival seeds, each | 0.4 to 1.1 |

The hours were measured on 16-vCPU AMD EPYC (4th generation) machines running one run at a
time. The main conditions take about 150 machine-hours in all, and the HalfBenign study about
60.

Runs are seeded. On one processor type with the pinned packages a run repeats exactly, but
TensorFlow's floating-point results can differ between processor types, and over a long run
such a difference can change which observations are flagged and when a class is confirmed.
On other hardware the runs therefore reproduce the paper's results statistically rather than
bit for bit.

## Regenerating the tables and figures

The results archive, deposited at Zenodo (https://doi.org/10.5281/zenodo.25017463), holds a
reduced copy of every run the paper reports except the 76 calibration producers of the main
conditions: the per-round records, the annotation ledgers and states and the run metadata. It
also holds the calibration records the analysis reads, those of the base, 34-class and
HalfBenign-study conditions. Two inputs
come from the data steps above: the export, whose common test population is used to evaluate
saved client models, and the base condition's seed-110 corpus, from which the class-overlap
and t-SNE figures sample. Unpack the archive into `results/`, or point `FEDDETECT_RESULTS`
at it, and run

```bash
python prepare_data.py --csv-dir data/CICIoT2023            # if not done already
python run_experiments.py corpus stratified10-five-abundant-first 110
python -m analysis
```

The analysis takes about five minutes. The tables and figures are written to `output/paper/`
and the intermediate tables to `output/derived/`; `analysis/README.md` describes the
archive's layout. The analysis is written for the archived runs: it reads the archive's run
index and record names, and it checks outcomes the paper reports, such as every arriving
family being confirmed, so runs repeated on other hardware may need those checks relaxed.
The diagrams and hand-written tables of the paper, and the appendix displays of the
supporting studies, are not generated.

## Citation

If you use this code or the results archive, please cite the paper. It has not yet been
published. It is in preparation for submission in January 2027, and this section will give
the published reference once it is available.

> Jonathan White, Phil Legg and Jim Smith. *FedDetect: Empirical Limits of Discovering and
> Learning Emerging Attacks with Few Labels in Federated Intrusion Detection.* Manuscript in
> preparation, 2026.

```bibtex
@unpublished{white2026feddetect,
  author = {White, Jonathan and Legg, Phil and Smith, Jim},
  title  = {{FedDetect}: Empirical Limits of Discovering and Learning Emerging Attacks
            with Few Labels in Federated Intrusion Detection},
  note   = {Manuscript in preparation, to be submitted in January 2027},
  year   = {2026}
}
```

`CITATION.cff` holds the same reference for citation tools. The results archive has its
own DOI, [10.5281/zenodo.25017463](https://doi.org/10.5281/zenodo.25017463).

## Licence

The code is released under the MIT licence (see `LICENSE`).
