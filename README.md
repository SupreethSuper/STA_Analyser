# STA_analyser
The main aim of the project is to create STA analyser software, for general purpose application, but software should be optimised for GPU STA analysis

Five models predict sky130 timing (net delay, cell delay, arrival time) from gate-level
timing graphs. Each one trains, validates and tests on whole designs: 21 OpenLane benchmarks
plus blocks of five open-source GPUs, all on the SkyWater 130 nm PDK (`sky130_fd_sc_hd`).

| model | script | predicts |
|---|---|---|
| GNN (TimingGCN, DAC 2022) | `train_gnn.py` (+ `model.py`, `data_graph.py`) | net delay, cell delay, arrival time (R²) |
| K-means + per-cluster heads | `k_means_net_delay.py`, `k_means_Cell_delay.py` | net / cell delay (R², 5-class F1) |
| Decision tree | `decision_tree.py` | 5 delay classes (macro F1) |
| Random forest | `random_forest_baseline.py` | 5 delay classes (macro F1, mean ± std over seeds) |
| Multi-class HD (hyperdimensional: RFF encoder, trained class hypervectors; pipeline key `odhd`) | `slack_hd.py` | 5 delay classes = most similar class hypervector; predicted class ≠ C1 = violation |

## Project layout

This repo sits as a **sibling folder** next to the folders below. The parent folder's name and
location do not matter, but the sibling names must match **exactly**. Names are case-sensitive on
Linux and macOS.

```
<any-parent-folder>/                (STA_workspace)
├── STA_Analyser/                   <- this repo; every path lives in paths.py
├── TimingPredict/                  <- GNN repo; graphs are written to TimingPredict/data/8_rat/
├── netlists/                       <- the 21 benchmarks + techlib (sky130 .lib, merged LEF)
├── tiny-gpu-for-test-openlane/     <- GPU: tiny-gpu
├── VeriGPU/                        <- GPU: VeriGPU
├── miaow/                          <- GPU: MIAOW (AMD Southern Islands compute unit)
├── Titan-X5B-GPU/                  <- GPU: Titan-X5B
├── NyuziProcessor/                 <- GPU: Nyuzi
├── run_all_linux.sh                <- Linux: the whole pipeline in one command (see below)
├── harden_all.sh                   <- Linux script: GPU RTL -> routed netlist/DEF/SPEF/SDF
├── hardened/                       <- (generated) one folder per hardened GPU block
├── .venv312/                       <- (generated) Python 3.12 environment, Windows
└── .venv312_linux/                 <- (generated) the same on Linux, so both can share one folder
```

**Every directory, design list and split is defined in [`paths.py`](./paths.py)**, and every
script imports it. Paths are computed from the file's own location, not the working directory.
Importing `paths` checks that all 7 sibling folders exist and stops with a clear message if one is
missing. To move something, change `paths.py` only.

```
python paths.py                    # check the layout, print every path and the active approach
python paths.py --split 2          # the train / val / test designs of one approach
python paths.py --get GRAPH_DIR    # one path (used by harden_all.sh)
python paths.py --blocks miaow     # the hardened block names of one GPU
```

**Do not commit netlist data** (`.def`/`.sdf`/`.spef`/`.lib`/etc.) into this repo. It belongs
only in `netlists/` (and `hardened/`) and the team's Drive link.

## Splits

Whole designs are split, never individual nets. Each GPU contributes the blocks listed in
`paths.GPU_BLOCKS`: 1 for tiny-gpu, 6 for VeriGPU, 7 for miaow, 4 for Titan and 9 for Nyuzi.

| | train | validate | test |
|---|---|---|---|
| **Approach 1** | 21 benchmarks + tiny-gpu + VeriGPU | miaow | Titan + Nyuzi |
| **Approach 2** | 21 benchmarks + Titan + Nyuzi | tiny-gpu + VeriGPU | miaow |
| `bench` (works before hardening) | 12 benchmarks | usb_cdc_core, wbqspiflash | the 7 original test benchmarks |
| `quick` (smoke tests) | 4 small benchmarks | wbqspiflash | spm, xtea |

The validation designs pick every hyperparameter:
- the k-means variant and head
- the tree and forest settings
- the GNN's best epoch, through early stopping on validation arrival-time MSE

The test designs are only scored. The active approach is `APPROACH` in `paths.py`, which
`--approach` or `$STA_APPROACH` overrides. A design without a graph is skipped with a warning;
an empty validation or test set is an error.

## Setup

```
cd <parent-folder>
uv venv .venv312 --python 3.12
uv pip install --python .venv312 torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv312 dgl==2.2.1 torchdata==0.7.1 PyYAML pydantic numpy==1.26.4 pandas==2.2.3 scipy==1.14.1 scikit-learn==1.5.2 matplotlib==3.9.2 seaborn networkx psutil tqdm joblib
```

These are the same pins as `SlackHD_requirements.txt`. DGL 2.2 needs Python ≤ 3.12 and torch 2.3.
The GNN runs on the CPU unless `TIMINGPREDICT_DEVICE=cuda` is set and a supported GPU exists.
All commands below are run from inside `STA_Analyser/`. On Windows the interpreter is
`../.venv312/Scripts/python.exe`; on Linux it is `../.venv312_linux/bin/python`.
`run_all_linux.sh` creates the Linux environment itself.

## Everything on Linux in one command

Copy the whole parent folder to the Linux machine and run:
```
bash run_all_linux.sh              # setup -> harden -> graphs -> compare -> 3-epoch readiness run
bash run_all_linux.sh --from graphs     # resume at a stage (setup harden graphs compare ready)
bash run_all_linux.sh --only harden     # or run one stage
```
- LibreLane is used from PATH, or from its nix-shell (the repo is cloned once), or as
  pip + Docker. If none of these is available, the script says what to install.
- uv is installed for the current user if it's missing.
- Finished blocks, up-to-date graphs and a working environment are reused, so re-running is cheap.
- Output is also written to `run_all_linux.log`.
- Afterwards, copy the folder back to Windows: the Windows `.venv312/` is left untouched.

The sections below are the same steps done by hand.

## Pipeline

### 1. Benchmark graphs (any OS)
```
python make_dataset.py --benchmarks      # netlists/<d>/ -> TimingPredict/data/8_rat/<d>.graph.bin
```
Up-to-date graphs are skipped (`--force` rebuilds them). Every build is logged to
`TimingPredict/data/8_rat/build_log.jsonl`.

### 2. Harden the GPU blocks (Linux, once)
OpenROAD and OpenSTA have no Windows build. Copy the whole parent folder to a Linux machine and run:
```
bash harden_all.sh --list            # the 27 blocks
bash harden_all.sh -j 4              # all of them, 4 in parallel (a block takes ~10 min to a few hours; budget ~8 GB RAM per job)
bash harden_all.sh --gpu miaow       # or one GPU; --only a,b for chosen blocks; --resume to continue
```
Requirements:
- python3 and perl
- LibreLane (the OpenLane 2 successor) in one of these forms:
  - the Nix shell (`nix-shell --pure ~/librelane/shell.nix`, then run the script inside it)
  - `pip install librelane` plus the tools on PATH
  - `pip install librelane` plus Docker; `--dockerized` is used automatically when `openroad` isn't on PATH
- sv2v, which the script downloads into `hardened/_tools/` if it is missing

LibreLane fetches the sky130A PDK itself.

For each block the script does four things:
1. `openlane/prep_block.py` copies the RTL into `hardened/_build/<block>/`, so the GPU repos are
   never modified. It expands miaow's `.vp` files, fixes tiny-gpu's trailing commas, runs sv2v,
   and writes `config.json`. The RTL recipes are in `openlane/blocks.py`.
2. LibreLane runs to routed, extracted, post-PnR STA. Signoff DRC, LVS and XOR are off, because
   they are not needed for timing data.
3. `openlane/collect_block.py` renames the outputs to the `netlists/<d>/` convention
   (`<d>.synthesis_preroute.v`, `20-<d>.def`, `20-<d>.spef`, `<d>.cts_1.sdc`). It then writes the
   dataset-style `<d>.at.sdf` with OpenSTA (ff_n40C_1v95 as `-min`, ss_100C_1v60 as `-max`). If
   OpenSTA isn't available, it falls back to LibreLane's ff/ss corner SDFs.
4. If the flow fails, the script retries once with a bigger die. The retry die is sized from the
   failed run's synthesized netlist, so it fits both the cell area (at 60% of the original
   utilisation) and the IO pin count. Wide-port blocks such as the Nyuzi lanes and miaow's
   2048-bit VGPR buses can otherwise fail pin placement. A block that still fails is reported and
   skipped, and `harden_summary.csv` shows which GPUs still have blocks.

At the end the script writes `hardened/harden_summary.csv`, with each block's status, cell count,
WNS/TNS and runtime. It also packs the results into `hardened_results.tar.gz`. Copy that file back
and extract it into the parent folder.

### 3. GPU graphs, then choose the approach
```
python make_dataset.py --all                    # adds hardened/<block>/ graphs (benchmarks are skipped as up to date)
python compare_approaches.py                    # every model on approach 1 and 2
python compare_approaches.py --verdict-only --apply   # (or) write the winner to APPROACH in paths.py
```
`compare_approaches.py` runs the classical models in full and the GNN for `--gnn-epochs`
(default 200, validated every 10). It casts one vote per test metric:
- GNN arrival-time and net-delay R²
- k-means net and cell R²
- tree net and cell macro F1
- forest net and cell macro F1
- HD (`odhd`) net and cell macro F1

The approach with the most votes wins. A tie goes to the GNN arrival-time R². The results go to
`results/approach_comparison/comparison.csv` and `verdict.json`.

### 4. Readiness run (2–5 epochs) on the chosen approach
```
python run_pipeline.py --epochs 3
```
This runs all five models: the GNN for 3 epochs, validated every epoch; k-means capped at 3
iterations; the tree and forest in full. It then checks that every expected output file exists and
prints val/test metrics. Output goes to `results/pipeline_approach<A>_ep3/`, plus
`pipeline_summary.json` / `.csv`. Use `--gnn-resident N` to keep at most N graphs per split in RAM.
For the long run afterwards:
```
python train_gnn.py --epochs 100000 --eval-every 20 --patience 50    # stop after 50 evaluations (1000 epochs) without a better val loss; best.pth is the best epoch
```

### Individual scripts
```
python train_gnn.py --approach 1 --epochs 3 --eval-every 1     # results/gnn_approach1/
python k_means_net_delay.py --approach 1 [--max-iter N]        # results/k_means_net_delay_approach1/
python k_means_Cell_delay.py --approach 1                      # results/k_means_Cell_delay_approach1/
python decision_tree.py --approach 1                           # results/decision_tree_approach1/
python random_forest_baseline.py --approach 1                  # results/random_forest_baseline_approach1/
python slack_hd.py --approach 1                                # results/slack_hd_approach1/
python check_tree_forest_output.py                             # proves the tree/forest are classifiers (quick split)
```
Each result folder contains:
- GNN: `history.csv`, `per_design.csv`, `summary.json` (`best_epoch`; R² in both argument
  orders), `loss_curves.png`, `checkpoints/best.pth` and `last.pth`
- K-means: `summary.json`, `variants.csv`, `per_design.csv` and plots
- Tree and forest: per task (`net_delay/`, `cell_delay/`), `metrics.csv` (test designs + POOLED),
  `val_metrics.csv` (validation designs), tuning tables and plots
- HD: the same per-task layout, plus `violation_accuracy` / `violation_f1` columns, `tuning.csv`,
  `pooled_predictions.csv` (cosine similarity to every class) and `metadata.json`

## Notes
- `TimingPredict/sky130_data/` and `netlists/` hold the same 21 designs, so they are counted once.
- The graph builder (`build_graph.py`, `liberty_lut.py`, `sta_ref.py`, `make_dataset.py`) reads
  netlist, DEF, LEF, SDF and the liberty LUTs. Labels are cone-relative arrival times from
  `sta_ref.py`, and slews are not used.
- R² is reported as `r2_score(truth, pred)`. The `_paper` columns repeat the original repo's
  `r2_score(pred, truth)` order, for comparison with the DAC 2022 numbers.
