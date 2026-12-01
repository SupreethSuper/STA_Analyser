"""ODHD: one-class hyperdimensional outlier detection for net- and cell-delay bins.

The fifth model of the project (Project Status.md: "ODHD -> similarity < R
violation").  It is binned exactly like the decision tree, random forest and
k-means: the same features (the k-means extractors), the same train /
validation / test design split (paths.py, --approach) and the same five
equal-frequency delay classes C1..C5, whose cut points come from the training
designs only.

How it works
  1. Encode.  Every feature is quantised into L levels at training-design
     quantiles.  Level k of a feature is a bipolar (+1/-1) hypervector of
     dimension D obtained from level 0 by flipping D/(2(L-1)) further
     positions per step, so neighbouring values stay similar and the two ends
     are near-orthogonal.  Each feature also has a random ID hypervector.  A
     sample is   sign( sum_f  ID_f * LEVEL_f[q_f] ).
  2. Learn "normal".  One prototype hypervector = sign of the bundled
     encodings of the normal training samples: class C1 (the fastest delays),
     or C1+C2 (a tuned option).  Nothing else is learned -- it is one-class.
  3. Score.  Cosine similarity of a sample to the prototype; low similarity
     means "unlike normal" = an outlier / a likely violation.
  4. Bin.  Thresholds R1 > R2 > R3 > R4 cut the similarity into C1..C5 at the
     training class frequencies (higher similarity -> C1).  R1 is the
     project's R: similarity < R1 -> violation (reported as violation_* columns).
  D, L and the normal set are chosen by mean per-design macro F1 on the
  validation designs, the same selection rule as the tree and forest; the
  test designs are only scored.

Outputs, results/slack_hd_approach<A>/{net_delay,cell_delay}/:
  metrics.csv (test designs + POOLED), val_metrics.csv (validation + POOLED),
  tuning.csv, pooled_predictions.csv (+ similarity), metadata.json,
  confusion_matrix.png, design_macro_f1.png, similarity_by_class.png

    ../.venv312/Scripts/python.exe slack_hd.py                 # paths.APPROACH
    ../.venv312/Scripts/python.exe slack_hd.py --approach 2
    ../.venv312/Scripts/python.exe slack_hd.py --quick         # 7 small designs, 2-candidate grid
"""

import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import paths
import decision_tree as dt

N_CLASSES = dt.N_CLASSES
CLASS_LABELS = dt.CLASS_LABELS
SEED = 42
TUNE_CAP = 10000         # rows per design while tuning (prototype, thresholds, validation)
FIT_CAP = 40000          # rows per design for the final prototype / thresholds
CHUNK = 2048             # rows encoded at a time (memory stays flat)
NORMAL_SETS = {"C1": 1, "C1+C2": 2}      # normal = true class < value

FULL_GRID = [dict(dim=d, levels=l, normal=n)
             for d in (2000, 5000, 10000) for l in (16, 32, 64) for n in NORMAL_SETS]
QUICK_GRID = [dict(dim=2000, levels=16, normal="C1"), dict(dim=5000, levels=32, normal="C1+C2")]


# ------------------------------------------------------------------ encoder --
class HDEncoder:
    """Level/ID hypervector encoder; quantisation edges come from training rows."""

    def __init__(self, X_train, dim, levels, seed=SEED):
        self.dim, self.levels = dim, levels
        n_feat = X_train.shape[1]
        qs = np.linspace(0, 1, levels + 1)[1:-1]
        # unique cut points per feature (constant features get a single level)
        self.edges = [np.unique(np.quantile(X_train[:, f], qs)) for f in range(n_feat)]
        rng = np.random.default_rng(seed)
        step = max(1, dim // (2 * max(1, levels - 1)))
        self.tables = []         # per feature: (n_levels, dim) int8 = ID * LEVEL
        for f in range(n_feat):
            n_lv = len(self.edges[f]) + 1
            base = rng.choice(np.array([-1, 1], np.int8), dim)
            order = rng.permutation(dim)
            lv = np.repeat(base[None, :], n_lv, 0)
            for k in range(1, n_lv):
                lv[k:, order[(k - 1) * step:k * step]] *= -1
            ident = rng.choice(np.array([-1, 1], np.int8), dim)
            self.tables.append(lv * ident)
        self.tie = rng.choice(np.array([-1, 1], np.int8), dim)

    def encode(self, X):
        """Bipolar int8 hypervectors for a chunk of rows."""
        H = np.zeros((len(X), self.dim), np.int16)
        for f, table in enumerate(self.tables):
            H += table[np.searchsorted(self.edges[f], X[:, f], side="right")]
        out = np.sign(H).astype(np.int8)
        ties = out == 0
        if ties.any():
            out[ties] = np.broadcast_to(self.tie, out.shape)[ties]
        return out

    def bundle(self, X):
        """Sum of the encodings of X (int32), chunked."""
        acc = np.zeros(self.dim, np.int64)
        for s in range(0, len(X), CHUNK):
            acc += self.encode(X[s:s + CHUNK]).sum(0, dtype=np.int64)
        return acc

    def similarity(self, X, proto):
        """Cosine similarity of every row of X to a bipolar prototype."""
        p = proto.astype(np.float32)
        out = np.empty(len(X), np.float32)
        for s in range(0, len(X), CHUNK):
            out[s:s + CHUNK] = self.encode(X[s:s + CHUNK]).astype(np.float32) @ p
        return out / self.dim


class ODHD:
    """One-class HD model: prototype of the normal class + four similarity thresholds."""

    def __init__(self, dim, levels, normal, seed=SEED):
        self.cfg = dict(dim=dim, levels=levels, normal=normal)
        self.seed = seed

    def fit(self, X_quant, X_fit, y_fit):
        """X_quant: rows for the quantisation edges; X_fit / y_fit: rows (classes) for prototype + R."""
        self.enc = HDEncoder(X_quant, self.cfg["dim"], self.cfg["levels"], self.seed)
        normal = y_fit < NORMAL_SETS[self.cfg["normal"]]
        if not normal.any():
            raise ValueError("no normal training rows")
        acc = self.enc.bundle(X_fit[normal])
        self.proto = np.where(acc >= 0, 1, -1).astype(np.int8)
        sim = self.enc.similarity(X_fit, self.proto)
        # thresholds at the training class frequencies: top share(C1) -> C1, ...
        cum = np.cumsum(np.bincount(y_fit, minlength=N_CLASSES) / len(y_fit))[:N_CLASSES - 1]
        r = np.quantile(sim, 1.0 - cum)
        self.R = np.minimum.accumulate(r)          # R1 >= R2 >= R3 >= R4
        return self

    def score(self, X):
        return self.enc.similarity(X, self.proto)

    def bins(self, sim):
        """similarity -> class 0..4 (C1..C5): count of thresholds the similarity falls below."""
        return (sim[:, None] < self.R[None, :]).sum(1).astype(np.int8)


# ------------------------------------------------------------------ helpers --
def _cap(X, y, design, cap):
    if len(y) <= cap:
        return X, y
    seed = SEED + zlib.crc32(design.encode("utf-8"))
    idx = np.sort(np.random.default_rng(seed).choice(len(y), cap, replace=False))
    return X[idx], y[idx]


def _classes(delay, edges):
    return np.digitize(delay, edges).astype(np.int8)


def _violation(y_true, y_pred):
    """Binary 'similarity < R1 -> violation' against 'true class is not C1'."""
    t, p = y_true != 0, y_pred != 0
    tp = int((t & p).sum())
    prec = tp / p.sum() if p.sum() else 0.0
    rec = tp / t.sum() if t.sum() else 0.0
    return dict(violation_accuracy=float((t == p).mean()) if len(t) else 0.0,
                violation_f1=float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0)


def _row(design, cm, model, val_score, feature_set, train_designs, edges, viol):
    row = dt._metrics_row(design, cm, model.cfg, val_score, feature_set, train_designs, edges)
    row["model_params"] = row.pop("tree_params")
    row.update(viol)
    row.update({"R{}".format(i + 1): float(r) for i, r in enumerate(model.R)})
    return row


def _write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ one task --
def tune(train, val, edges, grid, feature_names, log=print):
    X_q = np.concatenate([train[d][0] for d in train])
    capped = {d: _cap(X, _classes(y, edges), d, TUNE_CAP) for d, (X, y) in train.items()}
    X_fit = np.concatenate([c[0] for c in capped.values()])
    y_fit = np.concatenate([c[1] for c in capped.values()])
    vcap = {d: _cap(X, _classes(y, edges), d, TUNE_CAP) for d, (X, y) in val.items()}
    rows, best, best_score = [], None, -np.inf
    for cfg in grid:
        t0 = time.time()
        model = ODHD(**cfg).fit(X_q, X_fit, y_fit)
        scores = []
        for d, (Xv, yv) in vcap.items():
            m, _ = dt.evaluate(yv, model.bins(model.score(Xv)))
            scores.append(m["macro_f1"])
        score = float(np.mean(scores))
        rows.append(dict(cfg, val_macro_f1=score, R=json.dumps([round(float(r), 5) for r in model.R]),
                         seconds=round(time.time() - t0, 1)))
        log("  D={dim:<6} L={levels:<3} normal={normal:<6} validation macro F1 {s:.4f}  ({t:.0f}s)".format(
            s=score, t=time.time() - t0, **cfg))
        if score > best_score:
            best, best_score = cfg, score
    return best, best_score, rows


def run_task(folder, task, engine, feature_set, train_designs, val_designs, test_designs, out_root,
             grid, seed=SEED, log=print):
    names = list(task.featsets[feature_set])
    out = Path(out_root) / folder
    out.mkdir(parents=True, exist_ok=True)
    log("\n{}: loading {} train / {} validation designs ({} features)".format(
        task.title, len(train_designs), len(val_designs), len(names)))
    train = {d: dt._load_design(task, engine, d, names) for d in train_designs}
    val = {d: dt._load_design(task, engine, d, names) for d in val_designs}
    delays = np.concatenate([train[d][1] for d in train_designs])
    edges = np.quantile(delays, np.linspace(0, 1, N_CLASSES + 1)[1:-1])
    log("training-derived class boundaries (ns): {}".format(edges.tolist()))

    best, val_score, tuning = tune(train, val, edges, grid, names, log)
    _write_csv(out / "tuning.csv", tuning)
    log("selected on the validation designs (macro F1 {:.4f}): {}".format(val_score, best))

    # final model: quantisation on every training row, prototype + R on capped rows
    X_q = np.concatenate([train[d][0] for d in train_designs])
    capped = [_cap(train[d][0], _classes(train[d][1], edges), d, FIT_CAP) for d in train_designs]
    model = ODHD(seed=seed, **best).fit(X_q, np.concatenate([c[0] for c in capped]),
                                        np.concatenate([c[1] for c in capped]))
    del X_q, capped, train
    log("R1..R4 (similarity thresholds): {}".format([round(float(r), 5) for r in model.R]))

    def score_set(designs, data=None, label="test", pred_path=None):
        rows, pooled, sims, trues = [], np.zeros((N_CLASSES, N_CLASSES), np.int64), [], []
        yt_all, yp_all = [], []
        for d in designs:
            X, delay = data[d] if data is not None else dt._load_design(task, engine, d, names)
            y = _classes(delay, edges)
            sim = model.score(X)
            pred = model.bins(sim)
            m, cm = dt.evaluate(y, pred)
            pooled += cm
            rows.append(_row(d, cm, model, val_score, feature_set, train_designs, edges, _violation(y, pred)))
            yt_all.append(y)
            yp_all.append(pred)
            if pred_path is not None:
                with open(pred_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if f.tell() == 0:
                        w.writerow(["design", "sample_index", "delay_ns", "true_class", "predicted_class",
                                    "correct", "similarity"])
                    w.writerows(zip([d] * len(y), range(len(y)), delay.astype(float), y.astype(int),
                                    pred.astype(int), (y == pred).astype(int), np.round(sim, 6)))
                sims.append(sim)
                trues.append(y)
            log("  {} {:24} n={:>9,} accuracy={:.4f} macro_f1={:.4f}".format(
                label, d, m["n_samples"], m["accuracy"], m["macro_f1"]))
        design_rows = list(rows)
        viol = _violation(np.concatenate(yt_all), np.concatenate(yp_all))
        rows.append(_row("POOLED", pooled, model, val_score, feature_set, train_designs, edges, viol))
        pm = dt._metrics_from_confusion(pooled)
        log("  {} POOLED                   n={:>9,} accuracy={:.4f} macro_f1={:.4f}  violation F1 {:.4f}".format(
            label, pm["n_samples"], pm["accuracy"], pm["macro_f1"], viol["violation_f1"]))
        return rows, design_rows, pooled, sims, trues

    log("{}: validation designs".format(task.title))
    val_rows, val_design_rows, _, _, _ = score_set(val_designs, val, "val")
    _write_csv(out / "val_metrics.csv", val_rows)
    del val
    pred_path = out / "pooled_predictions.csv"
    if pred_path.exists():
        pred_path.unlink()
    log("{}: held-out test designs".format(task.title))
    test_rows, test_design_rows, pooled, sims, trues = score_set(test_designs, None, "test", pred_path)
    _write_csv(out / "metrics.csv", test_rows)

    meta = dict(model="ODHD (one-class hyperdimensional outlier detection)", task=task.title,
                feature_set=feature_set, features=names, selected=best, seed=seed,
                class_edges_ns=edges.tolist(), R=[float(r) for r in model.R],
                R_meaning="similarity >= R1 -> C1 (normal); R(k+1) <= similarity < Rk -> C(k+1); "
                          "similarity < R1 -> violation",
                train_designs=train_designs, val_designs=val_designs, test_designs=test_designs,
                selection_rule="highest mean per-design macro F1 on the validation designs (paths.SPLITS)",
                val_macro_f1=val_score, tune_cap_per_design=TUNE_CAP, fit_cap_per_design=FIT_CAP,
                test_pooled_violation=test_rows[-1] and {k: test_rows[-1][k] for k in ("violation_accuracy", "violation_f1")})
    (out / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    _plots(out, pooled, val_design_rows, test_design_rows, np.concatenate(sims), np.concatenate(trues), model.R)


def _plots(out, pooled, val_rows, test_rows, sim, y, R):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    norm = pooled / np.maximum(pooled.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, "{:,}\n{:.0%}".format(pooled[i, j], norm[i, j]), ha="center", va="center",
                    fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(N_CLASSES), CLASS_LABELS)
    ax.set_yticks(range(N_CLASSES), CLASS_LABELS)
    ax.set_xlabel("predicted (ODHD)")
    ax.set_ylabel("true")
    ax.set_title("ODHD, pooled test designs")
    fig.savefig(out / "confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = [r["design"] for r in val_rows + test_rows]
    vals = [r["macro_f1"] for r in val_rows + test_rows]
    colors = ["#9aa7b0"] * len(val_rows) + ["#2a6f97"] * len(test_rows)
    ax.bar(range(len(vals)), vals, color=colors)
    ax.set_xticks(range(len(vals)), labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("macro F1")
    ax.set_title("ODHD per design (grey = validation, blue = test)")
    fig.savefig(out / "design_macro_f1.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    if len(sim) > 200000:
        idx = np.random.default_rng(SEED).choice(len(sim), 200000, replace=False)
        sim, y = sim[idx], y[idx]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(float(sim.min()), float(sim.max()) + 1e-6, 60)
    for c in range(N_CLASSES):
        if (y == c).any():
            ax.hist(sim[y == c], bins=bins, histtype="step", linewidth=1.3, label="true " + CLASS_LABELS[c])
    for i, r in enumerate(R):
        ax.axvline(r, color="black", linestyle="--" if i else "-", linewidth=0.9)
        ax.text(r, ax.get_ylim()[1] * 0.95, " R{}".format(i + 1), fontsize=7, va="top")
    ax.set_xlabel("similarity to the normal prototype")
    ax.set_ylabel("test samples")
    ax.set_title("ODHD similarity by true class (R1 = violation threshold)")
    ax.legend(fontsize=7)
    fig.savefig(out / "similarity_by_class.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main --
def main(argv=None):
    ap = argparse.ArgumentParser(description="ODHD delay-bin classification")
    ap.add_argument("--approach", help="split from paths.SPLITS (default paths.APPROACH / $STA_APPROACH)")
    ap.add_argument("--task", choices=("net", "cell", "both"), default="both")
    ap.add_argument("--quick", action="store_true", help="7 small designs and a 2-candidate grid (= --approach quick)")
    ap.add_argument("--out", help="results root (default results/slack_hd_approach<A>)")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)

    net_file, cell_file = paths.paths().dependency_paths()
    net_engine = dt._load_module("slack_hd_net_kmeans", net_file)
    cell_module = dt._load_module("slack_hd_cell_kmeans", cell_file)
    approach, train, val, test = net_engine.get_split(a.approach, quick=a.quick)
    quick = a.quick or approach == "quick"
    grid = QUICK_GRID if quick else FULL_GRID
    print("approach {}: {} train, {} val, {} test designs; {} ODHD candidates".format(
        approach, len(train), len(val), len(test), len(grid)))
    out = Path(a.out) if a.out else paths.RESULTS_DIR / "slack_hd_approach{}".format(approach)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.task in ("net", "both"):
        run_task("net_delay", net_engine.NetDelayTask(), net_engine, "full", train, val, test, out, grid, a.seed)
    if a.task in ("cell", "both"):
        run_task("cell_delay", cell_module.CellDelayTask(), cell_module.km, "lut_sta_ctx",
                 train, val, test, out, grid, a.seed)
    (out / "split.json").write_text(json.dumps(
        dict(approach=approach, train=train, val=val, test=test), indent=1), encoding="utf-8")
    print("done in {:.1f} min; results in {}".format((time.time() - t0) / 60, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
