# STA_Analyser

STA_Analyser is a research pipeline for predicting pre-routing net and cell
delays from SkyWater sky130 designs. It builds graph datasets from static-timing
artifacts, extracts arc-level features, and evaluates classification and
regression models using design-level train, validation, and test splits.

The default experiment is `bench`: 12 training designs, 2 validation designs,
and 7 held-out test designs. All model and data paths are centralized in
[`paths.py`](paths.py).

> **Timing terminology:** a delay class other than C1 is a high-delay class,
> not a timing violation. A true timing violation is `slack < 0`. The current
> dataset does not provide per-sample slack labels, so the project does not
> report slack-derived violation metrics.

## 1. Project overview

The repository includes:

- **Delay-bin classifiers:** Decision Tree, Random Forest, and multi-class
  hyperdimensional (HD) classification in `models/hd_rff.py`.
- **K-means prediction baselines:** net-delay and cell-delay scripts with
  local Ridge regression heads as the primary prediction method.
- **TimingGCN:** graph-based regression for net delay, cell delay, cone-relative
  arrival time, and transformed slew targets.
- **Shared data and orchestration:** graph construction, feature extraction,
  split management, output checks, and pipeline summaries.

The five delay classes, C1 through C5, are equal-frequency bins. Their
boundaries are calculated from the training designs only. Net and cell delay
use separate boundaries and targets.

The classifiers report accuracy, macro F1, weighted F1, confusion matrices,
and per-design scores. K-means also reports regression scores for its selected
prediction head; TimingGCN reports R2 and MSE for its regression targets.
Training, inference, and memory measurements are included where supported by
the model workflow.

## 2. Architecture

The benchmark path starts from raw designs and the sky130 library, builds
TimingPredict-compatible graph files, and shares the design split across the
models. The pipeline runner launches model scripts and collects their
summaries.

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart TD
    subgraph Inputs["Design and library inputs"]
        Bench["sky130 benchmark netlists"]
        Gpu["Optional hardened GPU blocks"]
        Tech["LEF and min max Liberty"]
    end
    subgraph Build["Dataset construction"]
        Builder["preprocessing.make_dataset and build_graph"]
        Graphs["TimingPredict graph files"]
    end
    subgraph Modeling["Feature and model workflows"]
        Split["paths.py design splits"]
        Features["Shared arc feature extractors"]
        Classic["K-means, Tree, Forest, HD"]
        GraphLoader["models.data_graph"]
        Gnn["TimingGCN"]
    end
    subgraph Outputs["Evaluation and artifacts"]
        ModelFiles["Per-model metrics and plots"]
        Runner["run_pipeline.py"]
        Summary["Pipeline summary JSON and CSV"]
    end

    Bench --> Builder
    Gpu --> Builder
    Tech --> Builder
    Builder --> Graphs
    Graphs --> Split
    Runner --> Split
    Split --> Features
    Features --> Classic
    Split --> GraphLoader
    GraphLoader --> Gnn
    Runner --> Classic
    Runner --> Gnn
    Classic --> ModelFiles
    Gnn --> ModelFiles
    ModelFiles --> Runner
    Runner --> Summary
```

`paths.py` owns the sibling-directory paths, active split, and result roots.
`preprocessing.make_dataset` uses the graph builder, STA reference, and sky130
library to create graph inputs. The classical models share feature extraction;
TimingGCN consumes the graph directly. Outputs are written under `results/`.

## 3. Repository structure

```text
STA_Analyser/
|-- paths.py                     Shared paths, design groups, and splits
|-- run_pipeline.py              Run models and summarize outputs
|-- models/
|   |-- decision_tree.py         Decision Tree classifier
|   |-- random_forest.py         Random Forest classifier
|   |-- kmeans.py                Net-delay K-means and shared engine
|   |-- kmeans_cell_delay.py     Cell-delay K-means wrapper
|   |-- timing_gcn.py            TimingGCN architecture
|   |-- train_timing_gcn.py      Train and evaluate TimingGCN
|   |-- evaluate_timing_gcn.py   Evaluate a saved TimingGCN checkpoint
|   |-- data_graph.py, device.py GNN data loading and device selection
|   |-- tee.py                   Model log capture
|   `-- hd_rff.py                Multi-class HD classifier
|-- preprocessing/
|   |-- build_graph.py           Parse design and timing data into graphs
|   |-- make_dataset.py          Build graph datasets from STA inputs
|   |-- liberty_lut.py           Liberty table feature support
|   `-- sta_ref.py               Reference arrival-time propagation
|-- evaluation/
|   |-- compare_models.py        Compare GPU split approaches
|   `-- check_tree_forest_output.py  Verify classifier outputs
|-- openlane/
|   |-- blocks.py                GPU block recipes
|   |-- prep_block.py            Prepare RTL and LibreLane configuration
|   |-- collect_block.py         Collect hardening outputs
|   |-- fix_sv.py                SystemVerilog preprocessing helper
|   |-- sta_dataset_style.tcl    OpenSTA dataset timing script
|   `-- wrappers/                RTL wrapper sources
|-- tools/verifier.py            Standalone ModelSim helper
|-- results/                     Generated, gitignored experiment outputs
|-- SlackHD_requirements.txt     Python 3.12 environment install commands
|-- analysis.md                  Technical investigation notes
|-- k_means_info.md              Historical K-means notes
|-- random_forest_info.md        Historical Random Forest notes
|-- README.md                    Project usage and current status
`-- CHANGELOG.md                 Historical implementation notes
```

The historical `odhd.py`/bipolar classifier, RL modules, unified
`evaluation/metrics.py`, and `openlane/harden_all.sh` are not present in this
checkout, so no placeholders are included. The active HD implementation is
the RFF classifier in `models/hd_rff.py`.

The sibling directories `netlists/` and `TimingPredict/` are data inputs, not
subdirectories of this repository. This README is the canonical usage guide;
the additional analysis and model notes are retained as supplemental
historical references. See [Dataset requirements](#5-dataset-requirements).

## 4. Environment setup

Use Python 3.12. DGL and the graph-building workflow are tested with this
version. The install commands are also listed in
[`SlackHD_requirements.txt`](SlackHD_requirements.txt); that file is a command
checklist, not a pip-compatible requirements file.

From the repository root, create and activate the Conda environment:

```powershell
conda create -n timingpredict python=3.12 -y
conda activate timingpredict
python -m pip install --upgrade pip
python -m pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install dgl==2.2.1 torchdata==0.7.1 PyYAML pydantic
python -m pip install numpy==1.26.4 pandas==2.2.3 scipy==1.14.1 contourpy==1.3.1 scikit-learn==1.5.2
python -m pip install matplotlib==3.9.2 seaborn networkx psutil requests tqdm joblib
python -m pip check
```

These are the repository's CPU PyTorch pins. For CUDA, install PyTorch and DGL
builds compatible with the host's CUDA runtime instead. The device is selected
automatically; set `TIMINGPREDICT_DEVICE=cpu` or `TIMINGPREDICT_DEVICE=cuda` to
override it.

The optional DGL fallback looks for a Python 3.12 environment beside this
repository: `.venv312` on Windows or `.venv312_linux` on Linux. If using a
different environment, activate it before running commands and ensure DGL is
importable there. Check the required sibling directories with:

```powershell
python .\paths.py
```

## 5. Dataset requirements

`paths.py` expects this layout, with `STA_Analyser`, `netlists`, and
`TimingPredict` as siblings:

```text
<workspace>/
|-- STA_Analyser/
|-- TimingPredict/
|   `-- data/8_rat/             Generated <design>.graph.bin files
`-- netlists/
    |-- <benchmark design>/
    `-- techlib/
        |-- merged_unpadded.lef
        |-- sky130_fd_sc_hd__ff_n40C_1v95.lib
        `-- sky130_fd_sc_hd__ss_100C_1v60.lib
```

For the default benchmark experiment, provide all 21 SkyWater sky130 designs
under `netlists/` and the LEF and fast/slow Liberty files under `netlists/techlib/`.
The generated graph files are written to `TimingPredict/data/8_rat/`; they are
not expected to be committed to this repository. The models require those
graphs, even when their features are extracted by a classical model.

Build or refresh all benchmark graphs:

```powershell
python -m preprocessing.make_dataset --benchmarks
```

Build one benchmark graph:

```powershell
python -m preprocessing.make_dataset spm
```

Up-to-date graphs are skipped unless `--force` is supplied. Use
`python .\paths.py --split bench` to inspect the design assignment.

## 6. Train, validation, and test splits

`paths.py` is the source of truth. Select a split with `--approach`, or set
`STA_APPROACH`; otherwise `paths.APPROACH` (`bench`) is used. The explicit
argument takes precedence over the environment variable.

| Approach | Train designs | Validation designs | Test designs | Purpose |
|---|---:|---:|---:|---|
| `bench` | 12 | 2 | 7 | Default benchmark experiment |
| `quick` | 4 | 1 | 2 | Smoke tests only |
| `1` | 28 | 7 | 13 | GPU holdout; requires hardened GPU blocks |
| `2` | 34 | 7 | 7 | Rotated GPU holdout; requires hardened GPU blocks |

For `bench`, the validation designs are `usb_cdc_core` and `wbqspiflash`; the
seven held-out test designs are `aes192`, `jpeg_encoder`, `spm`, `synth_ram`,
`usbf_device`, `xtea`, and `y_huff`. The other 12 benchmarks are training
designs. The `quick` split uses four train, one validation, and two test
designs selected in `paths.py`.

Splits are by whole design, never by randomly separating arcs from one design.
Class boundaries and training-fitted preprocessing use training data only.
Validation designs are used for model selection and checkpoint selection;
test designs are held out for final evaluation. In approaches `1` and `2`, all
21 benchmarks stay in training and GPU blocks fill the validation and test
groups.

## 7. Run each model

Run commands from the repository root with the environment activated. Unless
otherwise noted, `bench` is the default.

### Decision Tree

```powershell
python -m models.decision_tree --approach bench --task both
```

### Random Forest

```powershell
python -m models.random_forest --approach bench --task both --seeds 0 1 2 3 4 5 6
```

For a smaller check, add `--quick --task net`.

### K-means net-delay and cell-delay models

The local Ridge head is the primary prediction method; other prediction heads
remain available in the results for comparison.

```powershell
python -m models.kmeans --approach bench
python -m models.kmeans_cell_delay --approach bench
```

Use `--quick` for a smaller design/search run, or `--max-iter N` to cap
K-means iterations.

### Multi-class hyperdimensional classifier

The current classifier is implemented in `models/hd_rff.py`. The legacy pipeline
key remains `odhd`.

```powershell
python -m models.hd_rff --approach bench --task both
```

Use `--task net` or `--task cell` to run a single target, or `--quick` for a
smaller run.

### TimingGCN

```powershell
python -m models.train_timing_gcn --approach bench --epochs 100000 --eval-every 20
```

`--epochs` is a maximum; early stopping is disabled unless `--patience N` is
provided. The default validation interval is 20 epochs. To evaluate an
existing checkpoint without training:

```powershell
python -m models.evaluate_timing_gcn --approach bench --which best
```

Use `--which last` or `--ckpt PATH` to select another checkpoint. The GNN's
reported arrival-time R2 and MSE use the four arrival channels only. These
targets are cone-relative, not absolute STA arrival times or slack. The
training and checkpoint-selection loss also includes four transformed slew
channels; the local dataset builder emits zero slews because SDF does not
contain transition-time values.

## 8. Run the complete pipeline

The default pipeline runs GNN, both K-means tasks, Decision Tree, Random
Forest, and the multi-class HD classifier:

The accepted `--models` keys are `gnn`, `kmeans_net`, `kmeans_cell`, `dt`,
`rf`, and `odhd` (`odhd` is the legacy key for the current multi-class HD
classifier).

```powershell
python .\run_pipeline.py --approach bench
```

This full run can take a long time: the GNN allows up to 100,000 epochs and
K-means runs to convergence unless capped. For a readiness check with a
short GNN run and capped K-means, run:

```powershell
python .\run_pipeline.py --approach bench --models gnn,kmeans_net,kmeans_cell --epochs 3
```

`--epochs` caps GNN epochs and K-means iterations; it does not shorten
Decision Tree, Random Forest, or HD runs. Select a subset with `--models`, for
example:

```powershell
python .\run_pipeline.py --approach bench --models dt,rf
```

Pipeline outputs are written to
`results/pipeline_approachbench/` (or `results/pipeline_approachbench_epN/`
when `--epochs N` is supplied). The runner writes `pipeline_summary.json` and
`pipeline_summary.csv` and checks each model's expected output files. Model
outputs are stored in that run's per-model subdirectories.

## 9. Generate GPU datasets

GPU datasets are optional. Approaches `1` and `2` need completed hardened
blocks in `../hardened/<block>/`, generated from the optional sibling RTL
repositories:

- `tiny-gpu-for-test-openlane`
- `VeriGPU`
- `miaow`
- `Titan-X5B-GPU`
- `NyuziProcessor`

Hardening requires a Linux OpenLane/LibreLane and sky130 toolchain. This
repository contains per-block helpers in `openlane/`, including
`prep_block.py` and `collect_block.py`, but does not contain the top-level
`harden_all.sh` orchestrator. Obtain and configure that hardening workflow
before attempting the full GPU build. `paths.py --blocks miaow` lists the
registered blocks for one GPU group.

After hardening has produced the block data, build the available GPU graphs:

```powershell
python -m preprocessing.make_dataset --gpus
```

This command skips blocks that do not have a hardened directory containing a
DEF file. To build a specific available block, pass its registered design
name, for example:

```powershell
python -m preprocessing.make_dataset tinygpu_top
```

Check that every design required by a GPU split has a graph before running
approach `1` or `2`; missing graphs are skipped by the split loader and can
leave a split empty.

## 10. Current results and limitations

### Results status

No complete `bench` pipeline summary is currently available in the local
results tree. The retained per-design CSVs are dated November 30, 2026 and
use the older 14-train/7-test split; they are historical references, not
results for the current 12/2/7 split. The `results/` directory is gitignored,
so those files are not distributed with the repository.

| Saved historical run | Net macro F1 | Cell macro F1 | Notes |
|---|---:|---:|---|
| Decision Tree | 0.8082 | 0.8799 | Local saved CSVs; 14 train / 7 test |
| One-class ODHD | 0.7611 | 0.7907 | Local saved CSVs; superseded by multi-class HD |

The last recorded multi-class HD `bench` run reported macro F1 of 0.817 for
net delay and 0.852 for cell delay. Its raw result directory is not present
in the current local results tree. Regenerate results with the commands
above before treating them as current. Older Random Forest and K-means
figures are summarized in [`CHANGELOG.md`](CHANGELOG.md) and should not be
compared directly to the current split.

### Limitations

- The benchmark test set contains seven designs; results may not generalize
  to other designs or process nodes.
- Delay-bin classification is not slack classification. No true timing
  violation metric is reported because per-sample slack is unavailable.
- GNN arrival labels are cone-relative: primary inputs and sequential outputs
  start at zero, without clock latency, SDC input delays, or required times.
- In graphs built by this repository, slew labels are zero because SDF does
  not encode transition times. The GNN loss includes transformed slew
  channels even though those targets do not carry measured slew information.
- GPU holdout approaches depend on an external hardening workflow and
  generated artifacts; this repository does not provide a complete
  `harden_all.sh` runner.
- Saved historical metrics use different splits and, for the original ODHD,
  a different classifier than the current code.

## 11. Next steps

1. Rebuild the benchmark graphs if needed and run the complete `bench`
   pipeline; preserve its summary and configuration with the results.
2. Record current per-model metrics from the same 12/2/7 split before
   comparing models.
3. Add or integrate a supported GPU hardening orchestrator, then generate all
   GPU graphs and evaluate approaches `1` and `2`.
4. If genuine timing-violation prediction is required, add per-sample slack
   labels and evaluate violation as `slack < 0`, separately from delay-class
   metrics.
5. Improve the GNN target by deriving meaningful slew labels and, for
   absolute timing claims, adding clock and SDC-aware timing labels.

For historical model changes, previous reported results, and superseded
implementation details, see [`CHANGELOG.md`](CHANGELOG.md).
