# Changelog

Historical implementation notes and result records. For the supported layout,
commands, current splits, and limitations, see [`README.md`](README.md).

## 2026-12-05 - Metric terminology

- Renamed the HD classifier's binary C1-versus-rest scores to
  `non_c1_accuracy` and `non_c1_f1`. They measure delay-class membership, not
  timing violations.
- Documented that actual violations require per-sample slack and are defined
  by `slack < 0`; the current dataset does not provide those labels.
- Clarified the GNN target: the first four `n_atslew` channels are
  cone-relative arrivals; the remaining four are transformed slew channels.
  The reported arrival-time R2/MSE use only the first four channels.
- Added the non-C1 scores to the HD metadata and pipeline summaries, and
  changed the similarity plot annotations to describe its C1/non-C1 decision
  boundary.

## 2026-12-04 - Multi-class HD and benchmark split

- Replaced the earlier one-class ODHD classifier with multi-class HD using a
  random Fourier feature encoder and five learned class hypervectors.
- Made `bench` the default split: 12 train, 2 validation, and 7 test designs.
  GPU repositories became optional for this default run.
- Added `gnn_runaway.py` to evaluate a saved TimingGCN checkpoint without
  training another epoch.
- Centralized GNN output paths and optional Python 3.12/DGL environment
  fallback in `paths.py`.
- The prior README recorded a `bench` multi-class HD macro F1 of 0.817 for
  net delay and 0.852 for cell delay. The raw run directory is not present in
  the current local results tree; treat these as previously reported scores,
  not a current reproducible result.

## 2026-11-30 - Earlier model and evaluation work

- Initially added ODHD with 10,000-dimensional bipolar hypervectors, five
  prototypes, cosine similarity, and prototype fine-tuning.
- Added timing, inference, and memory reporting to the K-means, Decision Tree,
  and Random Forest workflows.
- Changed K-means variant selection to use local Ridge heads as the primary
  prediction method; other prediction heads remained available for
  comparison.
- Introduced design-grouped validation workflows and training-derived class
  boundaries. Later split changes and model workflows are described in the
  README.

### Historical result records

The following values are retained for context only. They are not results for
the current default `bench` split and should not be compared as if they were
produced by one common run.

| Model or source | Net macro F1 | Cell macro F1 | Provenance |
|---|---:|---:|---|
| Decision Tree | 0.8082 | 0.8799 | Local saved metrics CSVs; legacy 14-train/7-test split |
| One-class ODHD | 0.7611 | 0.7907 | Local saved metrics CSVs; legacy model and split |
| Random Forest | 0.8228 | 0.8880 | Values from `random_forest_info.md`; legacy experiment |
| K-means | about 0.81 | about 0.88 | Rounded values from `k_means_info.md`; metric definition not recorded |
| Multi-class HD | 0.817 | 0.852 | Previously reported `bench` run; raw artifacts unavailable locally |

Current experiment outputs are generated under `results/`, which is ignored
by Git. The saved November 30 CSVs have no complete pipeline summary and use
the previous 14/7 train-test arrangement.
