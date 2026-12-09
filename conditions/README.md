# Declared conditions

One JSON file per condition a corpus can be built to. Seven declarations use schema 2 of
`observation_design.py`: the builder reads one with
`build_observation_data.py --design <file>`, and the supply preflight certifies one with
`design_base_observation.py --design <file> --seed <n> [--output <dir>]`, which reads the
source labels of a built corpus (`--labels`, by default the seed-42 reference corpus that
`python build_observation_data.py --seed 42` builds). The two paired
declarations use schema 3 of `paired_benign.py`, which builds both conditions of the pair
together from one seed.

## Format

Every schema-2 declaration carries the fields in `observation_design.REQUIRED`:

| Field | Meaning |
|---|---|
| `schema` | the schema version, 2 |
| `name` | the condition's name, which is the file name without `.json` |
| `subset_percent` | the share of the source the corpus is drawn from, in per cent |
| `num_classes` | 8 (coarse classes) or 34 (subtypes) |
| `clients` | the number of clients |
| `ownership` | the partition family (`STRATIFIED`, `HALF_BENIGN`, `LEAVE_ONE_OUT`, `ONE_CLASS`) and its parameters |
| `initial_classes` | the classes the model knows before the first window, in dataset classes |
| `history` | where the historical rows come from: `tape` (the export's own roles) or `draw`, with a `fraction` of each initial-class holding and its `roles` split into fit, calibration and validation |
| `window_size` | rows per observation window |
| `observation_intervals` | the number of observation windows |
| `arrivals` | one entry per arriving class: `class`, `onset` window, `presentation`, and the rows per window, as `per_client_per_window` under `per_holder` presentation or `federation_per_window` under `federation_total` |
| `initial_training_rounds`, `label_release_lag`, `final_round` | the round schedule |
| `budget_per_client`, `post_discovery_budget_per_client`, `post_discovery_drain_rounds` | the annotation budget |

A declaration may also carry the fields in `observation_design.OPTIONAL`. `run_cap` is
the per-client label cap of the session and periodic arms, the same in both; a
declaration without it runs at `acquisition_sessions.RUN_CAP`, 14,500. `session_ceiling`
is the inclusive per-client, per-round label ceiling, `acquisition_sessions.CEILING` (800)
when absent. `adaptive_allocation` and `replay` are false when absent.

A supply report's "longest feasible prefix" is the longest prefix of that declaration's
horizon every client can present; it is not a maximum, and a prefix may end before a
later arrival. A certificate covers its declaration and seed only.

In dataset classes, 0 is Benign, 1 DDoS, 2 Mirai, 3 Recon, 4 Spoofing, 5 Web,
6 BruteForce and 7 DoS. Every eight-class declaration starts from Benign, DDoS and DoS.

## Five-arrival conditions

These declare 18,000-row windows, 26 observation windows and 57 rounds, at 25 per cent
unless the table says otherwise. Each declares `"run_cap": 18850`, which is
14,500 × 26/20 and keeps the labelled share of presented traffic equal to that of a
twenty-window condition at 14,500.

| File | What it declares |
|---|---|
| `stratified10-five-abundant-first` | ten stratified clients, tape history; all five unfamiliar coarse classes arrive per holder at their natural share, at windows 5, 9, 13, 17 and 21, most abundant first: Mirai, Spoofing, Recon, Web, BruteForce |
| `stratified10-five-rare-first` | the same five slots with the assignment reversed, rarest first |
| `stratified10-five-spoofing-half` | `stratified10-five-abundant-first` with Spoofing at 99 rows per client per window instead of 198 |
| `stratified10-five-spoofing-double` | the same with Spoofing at 396 |
| `oneclass7-shared-background-five` | seven clients, six each holding one of the six attack classes other than DDoS exclusively over a shared Benign and DDoS background, under the five-arrival schedule as federation totals |
| `halfbenign10-skew-five-30pct` | Benign 90 per cent to even clients, the arriving classes 90 per cent to odd clients, DDoS and DoS shared, under the five-arrival schedule as federation totals, drawn from 30 per cent of the source |
| `fine34-five-families` | `stratified10-five-abundant-first` at subtype granularity: the same five slots, each carrying every subtype of its coarse family at that family's per-window rate, seventeen arriving subtypes |

## Paired conditions

`halfbenign10-paired-benign-2000` and `stratified10-paired-benign-2000` are one pair. Both
are built from the same source rows at the same seed and differ only in who owns them.
Ten per cent of each class is held in reserve outside the cohort. The cohort is the remaining Benign
rows and 30 per cent of the remaining rows of each attack class, and history is a global
draw of 20 per cent of each initial-class cohort, split 60/20/20 into fit, calibration and
validation.

Each client presents 2,000 rows per window over 26 windows and 57 rounds. The five coarse
classes arrive at windows 5, 9, 13, 17 and 21 in the abundant-first order, as federation
totals of 1,140, 220, 152, 10 and 6 rows per window. Under `halfbenign` the even clients
hold and present Benign only, and the odd clients hold every attack class and present
every arrival. Under `stratified` the same holdings and window totals are spread over all
ten clients.

The annotation figures are those of the 18,000-row conditions scaled to a 2,000-row
window: 11 labels per client per round in the ordinary ladder, split by `ordinary_draws`,
a session ceiling of 89 and a run cap of 2,094. Every field other than `name`, the window
and round schedule, the arrivals and the annotation figures is fixed by
`paired_benign.declaration`, and the two declarations of a pair may differ only in `name`
and `ownership`.

## History

The two schema-2 conditions that change ownership, `oneclass7-shared-background-five` and
`halfbenign10-skew-five-30pct`, declare draw-mode history at 35 per cent of each
initial-class holding, split 60/20/20. The fraction is part of each declaration and of its
identity. The rest keep the tape's own roles, which requires the tape's ten stratified
clients and its initial set: every `stratified10-five` and `fine34-five-families`.

Each of the three role shares must be positive, and the realised split must leave every
role with at least one row at every client. A client with no calibration rows never gets a
detector version, and would then report full monitoring coverage without having measured
any.

## Thirty-four classes

`fine34-five-families` builds a corpus in subtype space: its rows reconcile against the
export's bytes at both granularities, and its common test population is the
recovered-subtype artefact beside the export rather than the export's eight-class labels.
Its initial set is the tape's, seventeen subtypes, because tape history requires it. Each
arriving family's per-window rate is split across the family's subtypes, and the subtype
rates sum to the family's rate in `stratified10-five-abundant-first`, so the federation
presents the same volume of each arriving coarse class as that condition does.
