# STA_workspace: what changed in the final push

| | |
|---|---|
| Repo | `STA_Analyser/` (`origin/main`) |
| Commits | `edebd44` → `704cd5c` ("final push", 2026-12-04) |
| Size | 7 files, +467 / −188 lines (1 new file, no deletions) |
| Full diff | `cd STA_Analyser && git diff edebd44 704cd5c` |

`changes.md` in this folder is the same diff copied out of a terminal pager, so several blocks
appear two or more times. Use the `git diff` command above if you need the exact patch.

---

## Summary

1. **The project is finalized on the `bench` split.** `paths.APPROACH` is now `"bench"` (the 21
   sky130 benchmarks: 12 train / 2 val / 7 test). Only `TimingPredict/` and `netlists/` are required
   next to `STA_Analyser/`. The five GPU repos are now optional and unused.
2. **`slack_hd.py` was rewritten.** The one-class ODHD model is gone. In its place is a
   **multi-class HD** classifier: a random-Fourier-feature (RFF) encoder plus one class hypervector
   per delay class, trained with Adam. Pooled test macro F1 on `bench` went from **72 / 58** to
   **81.7 / 85.2** (net / cell).
3. **New script `gnn_runaway.py`.** It evaluates a saved TimingGCN checkpoint (`best.pth` or
   `last.pth`) on train / val / test without training. It is safe to run while `train_gnn.py` is
   still training.
4. **`paths.py` gained shared helpers:** `gnn_results_dir()`, `gnn_checkpoint()`, `ensure_venv()`,
   plus the constants `GNN_TRAIN_SCRIPT` and `GNN_RUNAWAY_SCRIPT`.
5. **Small changes:** `train_gnn.py` uses the new helpers, `k_means_net_delay.py` has a clearer
   error message, the `run_pipeline.py` docstring was updated, and `STA_Analyser/README.md` has
   three wording edits.

---

## Breaking and behaviour changes: read these first

| What changed | Effect | What to do |
|---|---|---|
| `APPROACH` changed from `"1"` to `"bench"` in `paths.py` | Every model and `run_pipeline.py` now uses the benchmark-only split unless you pass `--approach` or set `$STA_APPROACH`. | **Do not run `compare_approaches.py --apply`** and do not run the `compare` stage of `run_all_linux.sh` (it calls `compare_approaches.py --apply`). Both overwrite the `APPROACH` line. |
| Only `netlists/` and `TimingPredict/` are required siblings | `import paths` no longer stops when a GPU repo is missing. `python paths.py` lists the GPU repos as `present` / `absent (optional, unused)`. | Nothing. Approaches `"1"` and `"2"` still exist, but they need the hardened GPU blocks. |
| HD non-C1 metrics | `non_c1_accuracy` and `non_c1_f1` score predicted delay class ≠ C1 against true delay class ≠ C1. They are class-derived metrics, **not timing violations**. | A true timing violation is `slack < 0`; these datasets do not provide actual slack labels, so no timing-violation scores are reported. |
| HD output schema (`results/slack_hd_approach<A>/{net_delay,cell_delay}/`) | `metrics.csv` and `val_metrics.csv` include `non_c1_accuracy` / `non_c1_f1`; `metadata.json` records `test_pooled_non_c1` and states that slack-based violation metrics are unavailable. The `R1`..`R4`, `R` and `R_meaning` fields are gone. `pooled_predictions.csv` has `sim_C1`..`sim_C5`, and `similarity` means similarity to the *predicted* class. `tuning.csv` includes `val_non_c1_accuracy`. `similarity_by_class.png` plots the C1-vs-non-C1 margin, with the classification boundary at 0. | Scripts that read the old columns must be updated. Results from old slack_hd runs can't be compared with new ones. |
| Names kept on purpose | The pipeline key is still `odhd` (`run_pipeline.py`, `compare_approaches.py`), and the results folder is still `slack_hd_approach<A>`, even though the model is no longer ODHD. | Don't rename them without updating `run_pipeline.py`'s `MODELS` / `EXPECTED`. |
| Automatic venv switch | `train_gnn.py` and `gnn_runaway.py` call `paths.ensure_venv('dgl')` at import time. If DGL is missing, they re-run the same command with `../.venv312` (Windows) or `../.venv312_linux` (Linux) and exit with its return code. | `python train_gnn.py` now works from the system Python. If no venv exists, you get a clear error instead of an `ImportError`. |

---

## File by file

### `slack_hd.py`: ODHD replaced by multi-class HD (+247 / −165)

**Why.** The new docstring gives two reasons the one-class model reached only 72% / 58% macro F1:
- a single similarity to C1 cannot separate five classes;
- the ID × LEVEL encoding gave every feature the same weight.

**Old vs new**

| Step | Old: ODHD (one-class) | New: multi-class HD |
|---|---|---|
| Prepare | Each feature quantised into L levels at training quantiles | Task-specific extra features (`EXTRAS`) are appended. A `QuantileTransformer` maps each feature to a standard normal (fitted on training rows, clipped to ±5). Optionally each feature is scaled by mutual information with the class (MI / max MI). |
| Encode | Bipolar ID × LEVEL hypervectors, `sign(sum_f ID_f * LEVEL_f[q_f])` | Random Fourier features: `H = cos(X W + b)`, W ~ N(0, γ²), b ~ U(0, 2π), L2-normalised |
| Learn | One prototype = sign of the bundled C1 (or C1+C2) encodings | Five class hypervectors, initialised by bundling each class, then refined by Adam on the cross-entropy of `scale · cosine(H, P_k)`. The scale is learned too. |
| Predict | Thresholds R1 > R2 > R3 > R4 on the similarity give C1..C5 | `argmax_k cosine(H, P_k)` |
| non-C1 | similarity < R1 | predicted class ≠ C1 (delay-class proxy, not a timing violation) |
| Tuning grid | 18 candidates: D ∈ {2000, 5000, 10000} × L ∈ {16, 32, 64} × normal ∈ {C1, C1+C2} | 6 per task: γ (3 values, see `GAMMAS`) × MI on/off. Each is trained at D=4000 for 8 epochs, lr 1e-3. |
| Final fit | The selected config on up to 40k rows per design | The selected config refitted at D=10000 for 20 epochs, lr 2e-3 with a cosine schedule, on up to 40k rows per design |
| `--quick` | 2 fixed candidates | 2 candidates, D=2000, 3 epochs |

The selection rule is unchanged: the best mean per-design macro F1 on the validation designs.

`EXTRAS` (each one is skipped if its inputs are not in the feature set):
- net: `man*net_cap`, `hpwl*net_cap`, `man*sink_cap` (Elmore-like R × load products)
- cell: `max_d_L`, `max_t_L`, `max_d_E` (the label is max(rise, fall))

`GAMMAS`: net (1.0, 1.6, 2.4), cell (0.4, 0.64, 0.96).

**Code-level changes**

- Removed: `HDEncoder`, `ODHD`, `NORMAL_SETS`, `FULL_GRID`, `QUICK_GRID`, `ODHD.score()`,
  `ODHD.bins()`.
- Added: `Prep`, `RFFEncoder`, `MultiClassHD` (`fit`, `similarity` → (n, 5) array, static
  `predict`, `params`), `EXTRAS`, `GAMMAS`, `TUNE_TRAIN` / `FINAL_TRAIN` / `QUICK_TRAIN`,
  `full_grid(task_key)`, `quick_grid(task_key)`, and the constants `BATCH = 2048`,
  `MI_ROWS = 60000`, `CLIP = 5.0`.
- Changed: `CHUNK` went from 2048 to 8192. New imports: `math`, `torch`,
  `sklearn.feature_selection.mutual_info_classif`, `sklearn.preprocessing.QuantileTransformer`
  (all already in the venv pins).
- Signature changes:
  - `tune(train, val, edges, grid, feature_names, log)` → `tune(train, val, edges, grid, train_cfg, task_key, names, log)`
  - `run_task(..., grid, seed, log)` → `run_task(..., quick=False, seed, log)`; the grid is now built inside
  - `_plots(out, pooled, val_rows, test_rows, sim, y, R)` → `_plots(out, pooled, val_rows, test_rows, margin, y)`
  - `_row` now reads `model.params` instead of `model.cfg`
- The training log now prints per-epoch loss / train accuracy and the validation non-C1
  accuracy for every candidate.

**Historical results on `bench`** (the values below were reported as violation scores by the
older code; they are C1-vs-non-C1 delay-class scores, not slack-derived timing-violation metrics.
POOLED row of `results/slack_hd_approachbench/<task>/metrics.csv`, 7 test designs.)

| Task | Selected | Accuracy | Macro F1 | Non-C1 accuracy | Non-C1 F1 |
|---|---|---|---|---|---|
| net delay | γ = 1.0, MI on | 0.816 | 0.817 | 0.950 | 0.968 |
| cell delay | γ = 0.64, MI on | 0.855 | 0.852 | 0.963 | 0.976 |

### `gnn_runaway.py`: new (137 lines)

Tests a saved TimingGCN checkpoint without training any further.

**GNN target.** The arrival-time channels are cone-relative propagated arrivals:
primary inputs and sequential outputs start at zero, with no clock-network latency,
SDC input delays, or required times. The per-design `at_r2` / `at_mse` metrics use
the four arrival-time channels only; they are not absolute STA arrival or slack
metrics. The GNN training and best-checkpoint validation loss use all eight
`n_atslew` channels: those four arrivals plus four transformed slew channels.

```
../.venv312/Scripts/python.exe gnn_runaway.py                  # checkpoints/best.pth of paths.APPROACH
../.venv312/Scripts/python.exe gnn_runaway.py --which last     # the latest epoch instead
../.venv312/Scripts/python.exe gnn_runaway.py --ckpt some/other.pth
```

| Flag | Default | Meaning |
|---|---|---|
| `--approach` | `paths.APPROACH` / `$STA_APPROACH` | split to evaluate |
| `--which` | `best` | `best` (lowest validation propagated `n_atslew` loss) or `last` |
| `--ckpt` | – | explicit checkpoint file; overrides `--which` |
| `--out` | `paths.gnn_results_dir()` | results folder |
| `--resident` | all | keep at most N graphs in RAM; the rest reload from disk |

Outputs, in `results/gnn_approach<A>/`:
- `runaway_per_design.csv`: R² and MSE per design and split
- `runaway_summary.json`: checkpoint, its save time and epoch, training progress from
  `history.csv`, and mean train / val / test R²
- `runaway_loss_curves.png`: train vs validation loss so far
- `runaway_stdout.log`

Safe to run during training:
- It reads the checkpoint file into memory in one go before deserialising.
- If the file is half-written, it retries up to 5 times, 3 s apart.
- Every output has the `runaway_` prefix, so it never overwrites `train_gnn.py`'s `stdout.log`,
  `history.csv`, `summary.json` or `per_design.csv`.

**Dependency to watch:** it imports `train_gnn` and reuses `per_design`, `mean_by_split`,
`write_csv`, `plot_history` and `log`. If you rename or change the signature of any of these in
`train_gnn.py`, this script breaks.

### `paths.py` (+69 / −17)

- **Docstring** now describes the final arrangement: TimingPredict + netlists only, GPU folders
  optional.
- **Siblings.** `_REQUIRED_SIBLINGS` now holds only `netlists` and `TimingPredict`. A new
  `_OPTIONAL_SIBLINGS` holds the five GPU repos. The missing-folder message no longer lists the GPU
  repos. `python paths.py` prints "All required sibling folders found." and then the
  present/absent state of each optional repo.
- **New constants**
  - `GNN_TRAIN_SCRIPT`: `STA_Analyser/train_gnn.py`
  - `GNN_RUNAWAY_SCRIPT`: `STA_Analyser/gnn_runaway.py`
- **New functions**
  - `gnn_results_dir(approach=None)`: `results/gnn_approach<A>/`
  - `gnn_checkpoint(approach=None, which="best")`: `results/gnn_approach<A>/checkpoints/<which>.pth`
  - `ensure_venv(module="dgl")`: re-runs the calling script under `VENV_PYTHON` if `module` is not
    importable (see the table above)
- **`APPROACH = "bench"`**, with a comment block that lists the modes (`bench` final, `quick`
  smoke tests, `1` / `2` need hardened GPU blocks) and warns not to let
  `compare_approaches.py --apply` overwrite it.

### `train_gnn.py` (+4 / −2)

- `import paths` and `paths.ensure_venv('dgl')` now run before the numpy / torch / DGL imports.
- The default output folder now comes from `paths.gnn_results_dir(approach)` instead of a
  hand-built path. The resulting folder is the same.

### `k_means_net_delay.py` (+5 / −1)

When a split has no graphs, `get_split()` now raises a `FileNotFoundError` that names up to three
missing designs. It explains that the GPU blocks must be hardened first (`harden_all.sh` /
`run_all_linux.sh`, then `make_dataset.py --all`) and suggests `--approach bench` or `--quick`.

### `run_pipeline.py` (+1 / −1, docstring only)

The `odhd` line now says "multi-class hyperdimensional; fixed epochs" instead of "one-class
hyperdimensional; no epochs".

### `STA_Analyser/README.md` (+4 / −2)

- The model table row now describes multi-class HD (pipeline key `odhd`).
- The compare votes now say "HD (`odhd`) net and cell macro F1".
- The HD output folder contents are now documented.

---

## Running the final setup

From inside `STA_Analyser/`. On Windows the interpreter is `../.venv312/Scripts/python.exe`; on
Linux it is `../.venv312_linux/bin/python`. No `--approach` is needed, because `bench` is the
default.

```
python paths.py                                        # check the layout and print the active approach (bench)
../.venv312/Scripts/python.exe slack_hd.py             # multi-class HD, both tasks -> results/slack_hd_approachbench/
../.venv312/Scripts/python.exe slack_hd.py --quick     # smoke test: 7 small designs, 2 candidates
../.venv312/Scripts/python.exe train_gnn.py --epochs 3 --eval-every 1
../.venv312/Scripts/python.exe gnn_runaway.py          # evaluate best.pth (can run while training)
../.venv312/Scripts/python.exe run_pipeline.py --epochs 3   # all five models + output check
```

---

## Known gaps (not fixed in this push)

`STA_Analyser/README.md` was only partly updated. It still:
- says importing `paths` checks that "all 7 sibling folders" exist (only 2 are required now);
- opens with "plus blocks of five open-source GPUs" and describes Approaches 1 / 2 as the main
  flow;
- tells you to run `compare_approaches.py --verdict-only --apply` and `bash run_all_linux.sh`
  (whose `compare` stage applies), which conflicts with the warning in `paths.py`;
- uses `--approach 1` in its "Individual scripts" examples;
- does not mention `gnn_runaway.py`.
