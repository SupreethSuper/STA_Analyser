"""Multi-class hyperdimensional (HD) classifier for net- and cell-delay bins.

The fifth model of the project.  It is binned exactly like the decision tree,
random forest and k-means: the same features (the k-means extractors), the
same train / validation / test design split (paths.py, --approach) and the
same five equal-frequency delay classes C1..C5, whose cut points come from the
training designs only.

History.  This script started as ODHD, a one-class model: one prototype (the
sign of the bundled C1 encodings), with "similarity < R" treated as a
non-C1 prediction.  That was a delay-class proxy, not a timing violation.
On the bench split that reached only 72% / 58% macro F1 (net / cell).  A
single similarity to C1 cannot separate five classes, and its ID x LEVEL
encoding gave every feature the same weight.  It is now a multi-class HD model:

How it works
  1. Prepare.  A few task-specific products / maxima are appended (EXTRAS).
     Every feature is mapped to a standard normal by a quantile transform
     fitted on training rows and clipped to +-5.  Optionally (tuned) it is
     then scaled by its mutual information with the class (MI / max MI), so
     informative features dominate the encoding.
  2. Encode.  Random Fourier features: H = cos(X W + b), W ~ N(0, gamma^2)
     (F x D), b ~ U(0, 2 pi), L2-normalised.  Nearby inputs get similar
     hypervectors (an RBF-kernel map), and feature interactions such as
     slew x load are represented.
  3. Learn.  One class hypervector per class C1..C5.  Each is initialised by
     bundling (the sum of its class's encodings) and then refined by gradient
     descent (Adam) on the cross-entropy of scale * cosine(H, P_k), where the
     scale is also learned.
  4. Predict.  Class = the most similar class hypervector (cosine).
     non-C1 = predicted delay class is not C1 (non_c1_* metrics). This is
     not a timing-violation metric; a violation requires actual slack < 0.
  gamma and MI weighting are chosen by mean per-design macro F1 on the
  validation designs, the same selection rule as the tree and forest.  The
  test designs are only scored.

Outputs, results/slack_hd_approach<A>/{net_delay,cell_delay}/:
  metrics.csv (test designs + POOLED), val_metrics.csv (validation + POOLED),
  tuning.csv, pooled_predictions.csv (+ similarity to every class),
  metadata.json, confusion_matrix.png, design_macro_f1.png,
  similarity_by_class.png (C1 vs non-C1 similarity margin)

    ../.venv312/Scripts/python.exe slack_hd.py                 # paths.APPROACH
    ../.venv312/Scripts/python.exe slack_hd.py --approach 2
    ../.venv312/Scripts/python.exe slack_hd.py --quick         # 7 small designs, 2-candidate grid
"""

import argparse
import csv
import json
import math
import sys
import time
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import QuantileTransformer

import paths
import decision_tree as dt

N_CLASSES = dt.N_CLASSES
CLASS_LABELS = dt.CLASS_LABELS
SEED = 42
TUNE_CAP = 10000         # rows per design while tuning (fit + validation)
FIT_CAP = 40000          # rows per design for the final model
CHUNK = 8192             # rows encoded at a time (memory stays flat)
BATCH = 2048             # rows per gradient step
MI_ROWS = 60000          # training rows used to estimate the mutual-information weights
CLIP = 5.0               # quantile-normal features are clipped to +-CLIP

# appended features, by name: (new name, op, a, b); skipped if a or b is not in the feature set
EXTRAS = {
    "net": [("man*net_cap", "mul", "man", "net_cap"),          # Elmore-like wire R x load products
            ("hpwl*net_cap", "mul", "hpwl", "net_cap"),
            ("man*sink_cap", "mul", "man", "sink_cap")],
    "cell": [("max_d_L", "max", "d_Lr_a1", "d_Lf_a1"),         # the label is max(L_rise, L_fall)
             ("max_t_L", "max", "t_Lr_a1", "t_Lf_a1"),
             ("max_d_E", "max", "d_Er_a1", "d_Ef_a1")],
}
GAMMAS = {"net": (1.0, 1.6, 2.4), "cell": (0.4, 0.64, 0.96)}   # RFF bandwidths searched per task

# training schedules: tuning candidates are cheap, the selected one is refitted bigger and longer
TUNE_TRAIN = dict(dim=4000, epochs=8, lr=1e-3, cosine=False)
FINAL_TRAIN = dict(dim=10000, epochs=20, lr=2e-3, cosine=True)
QUICK_TRAIN = dict(dim=2000, epochs=3, lr=2e-3, cosine=True)


def full_grid(task_key):
    return [dict(gamma=g, mi=m) for m in (True, False) for g in GAMMAS[task_key]]


def quick_grid(task_key):
    g = GAMMAS[task_key]
    return [dict(gamma=g[1], mi=True), dict(gamma=g[0], mi=False)]


# ------------------------------------------------------------------ model --
class Prep:
    """Extras + quantile-normal transform + optional MI weights, all fitted on training rows."""

    def __init__(self, names, extras, X, y, use_mi, seed=SEED):
        self.names = list(names)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.extras = [e for e in extras if e[2] in self.idx and e[3] in self.idx]
        Xe = self._extend(X)
        self.qt = QuantileTransformer(n_quantiles=min(1000, len(Xe)), output_distribution="normal",
                                      subsample=200000, random_state=seed).fit(Xe)
        self.weights = np.ones(Xe.shape[1], np.float32)
        if use_mi:
            Z = self._normal(Xe)
            take = np.random.default_rng(seed).choice(len(Z), min(MI_ROWS, len(Z)), replace=False)
            mi = mutual_info_classif(Z[take], y[take], random_state=seed)
            if mi.max() > 0:
                self.weights = (mi / mi.max()).astype(np.float32)

    @property
    def feature_names(self):
        return self.names + [e[0] for e in self.extras]

    def _extend(self, X):
        cols = [np.asarray(X, np.float64)]
        for _, op, a, b in self.extras:
            xa, xb = cols[0][:, self.idx[a]], cols[0][:, self.idx[b]]
            cols.append((xa * xb if op == "mul" else np.maximum(xa, xb))[:, None])
        return np.hstack(cols)

    def _normal(self, Xe):
        return np.clip(self.qt.transform(Xe), -CLIP, CLIP)

    def transform(self, X):
        return torch.from_numpy((self._normal(self._extend(X)) * self.weights).astype(np.float32))


class RFFEncoder:
    """H = cos(X W + b), L2-normalised: a random-Fourier-feature hypervector of dimension D."""

    def __init__(self, n_feat, dim, gamma, seed=SEED):
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(n_feat, dim, generator=g) * gamma
        self.b = torch.rand(dim, generator=g) * (2 * math.pi)

    def __call__(self, Z):
        H = torch.cos(Z @ self.W + self.b)
        return H / H.norm(dim=1, keepdim=True).clamp_min(1e-8)


class MultiClassHD:
    """One trained class hypervector per delay class; predict the most similar (cosine)."""

    def __init__(self, gamma, mi, dim, epochs, lr, cosine, seed=SEED):
        self.cfg = dict(gamma=gamma, mi=mi)
        self.train_cfg = dict(dim=dim, epochs=epochs, lr=lr, cosine=cosine)
        self.seed = seed

    @property
    def params(self):
        return dict(self.cfg, **self.train_cfg)

    def fit(self, task_key, names, X, y, log=None):
        tc = self.train_cfg
        self.prep = Prep(names, EXTRAS.get(task_key, []), X, y, self.cfg["mi"], self.seed)
        Z = self.prep.transform(X)
        Y = torch.from_numpy(np.asarray(y, np.int64))
        self.enc = RFFEncoder(Z.shape[1], tc["dim"], self.cfg["gamma"], self.seed)
        # single pass: bundle every class's encodings into its hypervector
        P0 = torch.zeros(N_CLASSES, tc["dim"])
        with torch.no_grad():
            for s in range(0, len(Z), CHUNK):
                P0.index_add_(0, Y[s:s + CHUNK], self.enc(Z[s:s + CHUNK]))
        P = torch.nn.Parameter(F.normalize(P0, dim=1))
        scale = torch.nn.Parameter(torch.tensor(10.0))
        opt = torch.optim.Adam([P, scale], lr=tc["lr"])
        steps = tc["epochs"] * math.ceil(len(Z) / BATCH)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, steps)) if tc["cosine"] else None
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(tc["epochs"]):
            perm = torch.randperm(len(Z), generator=g)
            total, correct = 0.0, 0
            for s in range(0, len(Z), BATCH):
                idx = perm[s:s + BATCH]
                with torch.no_grad():
                    H = self.enc(Z[idx])
                logits = scale * H @ F.normalize(P, dim=1).T
                loss = F.cross_entropy(logits, Y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                if sched is not None:
                    sched.step()
                total += float(loss) * len(idx)
                correct += int((logits.argmax(1) == Y[idx]).sum())
            if log is not None:
                log("    epoch {:>2}/{}  loss {:.4f}  train accuracy {:.4f}".format(
                    ep + 1, tc["epochs"], total / len(Z), correct / len(Z)))
        self.P = F.normalize(P.detach(), dim=1)
        self.scale = float(scale.detach())
        return self

    @torch.no_grad()
    def similarity(self, X):
        """Cosine similarity of every row of X to each class hypervector, (n, 5)."""
        out = np.empty((len(X), N_CLASSES), np.float32)
        for s in range(0, len(X), CHUNK):
            out[s:s + CHUNK] = (self.enc(self.prep.transform(X[s:s + CHUNK])) @ self.P.T).numpy()
        return out

    @staticmethod
    def predict(sim):
        return sim.argmax(1).astype(np.int8)


# ------------------------------------------------------------------ helpers --
def _cap(X, y, design, cap):
    if len(y) <= cap:
        return X, y
    seed = SEED + zlib.crc32(design.encode("utf-8"))
    idx = np.sort(np.random.default_rng(seed).choice(len(y), cap, replace=False))
    return X[idx], y[idx]


def _classes(delay, edges):
    return np.digitize(delay, edges).astype(np.int8)


def _non_c1_metrics(y_true, y_pred):
    """Score the binary C1 versus non-C1 delay-class distinction."""
    t, p = y_true != 0, y_pred != 0
    tp = int((t & p).sum())
    prec = tp / p.sum() if p.sum() else 0.0
    rec = tp / t.sum() if t.sum() else 0.0
    return dict(non_c1_accuracy=float((t == p).mean()) if len(t) else 0.0,
                non_c1_f1=float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0)


def _row(design, cm, model, val_score, feature_set, train_designs, edges, non_c1):
    row = dt._metrics_row(design, cm, model.params, val_score, feature_set, train_designs, edges)
    row["model_params"] = row.pop("tree_params")
    row.update(non_c1)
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
def tune(train, val, edges, grid, train_cfg, task_key, names, log=print):
    capped = {d: _cap(X, _classes(y, edges), d, TUNE_CAP) for d, (X, y) in train.items()}
    X_fit = np.concatenate([c[0] for c in capped.values()])
    y_fit = np.concatenate([c[1] for c in capped.values()])
    vcap = {d: _cap(X, _classes(y, edges), d, TUNE_CAP) for d, (X, y) in val.items()}
    rows, best, best_score = [], None, -np.inf
    for cfg in grid:
        t0 = time.time()
        model = MultiClassHD(**cfg, **train_cfg).fit(task_key, names, X_fit, y_fit)
        scores, non_c1_accuracies = [], []
        for d, (Xv, yv) in vcap.items():
            pred = model.predict(model.similarity(Xv))
            m, _ = dt.evaluate(yv, pred)
            scores.append(m["macro_f1"])
            non_c1_accuracies.append(_non_c1_metrics(yv, pred)["non_c1_accuracy"])
        score = float(np.mean(scores))
        rows.append(dict(model.params, val_macro_f1=score,
                         val_non_c1_accuracy=float(np.mean(non_c1_accuracies)),
                         seconds=round(time.time() - t0, 1)))
        log("  gamma={gamma:<5} MI={mi!s:<5} D={d:<6} validation macro F1 {s:.4f}  non-C1 acc {v:.4f}  "
            "({t:.0f}s)".format(d=train_cfg["dim"], s=score, v=np.mean(non_c1_accuracies),
                                t=time.time() - t0, **cfg))
        if score > best_score:
            best, best_score = cfg, score
    return best, best_score, rows


def run_task(folder, task, engine, feature_set, train_designs, val_designs, test_designs, out_root,
             quick=False, seed=SEED, log=print):
    names = list(task.featsets[feature_set])
    grid = quick_grid(task.key) if quick else full_grid(task.key)
    tune_cfg = QUICK_TRAIN if quick else TUNE_TRAIN
    final_cfg = QUICK_TRAIN if quick else FINAL_TRAIN
    out = Path(out_root) / folder
    out.mkdir(parents=True, exist_ok=True)
    log("\n{}: loading {} train / {} validation designs ({} features)".format(
        task.title, len(train_designs), len(val_designs), len(names)))
    train = {d: dt._load_design(task, engine, d, names) for d in train_designs}
    val = {d: dt._load_design(task, engine, d, names) for d in val_designs}
    delays = np.concatenate([train[d][1] for d in train_designs])
    edges = np.quantile(delays, np.linspace(0, 1, N_CLASSES + 1)[1:-1])
    log("training-derived class boundaries (ns): {}".format(edges.tolist()))

    log("tuning {} candidates (D={dim}, {epochs} epochs) on the validation designs".format(len(grid), **tune_cfg))
    best, val_score, tuning = tune(train, val, edges, grid, tune_cfg, task.key, names, log)
    _write_csv(out / "tuning.csv", tuning)
    log("selected on the validation designs (macro F1 {:.4f}): {}".format(val_score, best))

    # final model: the selected candidate, refitted bigger and longer on more rows per design
    capped = [_cap(train[d][0], _classes(train[d][1], edges), d, FIT_CAP) for d in train_designs]
    X_fit = np.concatenate([c[0] for c in capped])
    y_fit = np.concatenate([c[1] for c in capped])
    del capped, train
    log("final fit: {} rows, D={dim}, {epochs} epochs, lr {lr}{c}".format(
        len(y_fit), c=", cosine schedule" if final_cfg["cosine"] else "", **final_cfg))
    t0 = time.time()
    model = MultiClassHD(seed=seed, **best, **final_cfg).fit(task.key, names, X_fit, y_fit, log=log)
    del X_fit, y_fit
    log("final fit done in {:.0f}s (similarity scale {:.2f})".format(time.time() - t0, model.scale))

    def score_set(designs, data=None, label="test", pred_path=None):
        rows, pooled, margins, trues = [], np.zeros((N_CLASSES, N_CLASSES), np.int64), [], []
        yt_all, yp_all = [], []
        for d in designs:
            X, delay = data[d] if data is not None else dt._load_design(task, engine, d, names)
            y = _classes(delay, edges)
            sim = model.similarity(X)
            pred = model.predict(sim)
            m, cm = dt.evaluate(y, pred)
            pooled += cm
            rows.append(_row(d, cm, model, val_score, feature_set, train_designs, edges,
                             _non_c1_metrics(y, pred)))
            yt_all.append(y)
            yp_all.append(pred)
            if pred_path is not None:
                with open(pred_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if f.tell() == 0:
                        w.writerow(["design", "sample_index", "delay_ns", "true_class", "predicted_class",
                                    "correct", "similarity"] + ["sim_" + c for c in CLASS_LABELS])
                    best_sim = sim[np.arange(len(sim)), pred]
                    w.writerows(zip([d] * len(y), range(len(y)), delay.astype(float), y.astype(int),
                                    pred.astype(int), (y == pred).astype(int), np.round(best_sim, 6),
                                    *np.round(sim, 6).T))
                margins.append(sim[:, 0] - sim[:, 1:].max(1))
                trues.append(y)
            log("  {} {:24} n={:>9,} accuracy={:.4f} macro_f1={:.4f}".format(
                label, d, m["n_samples"], m["accuracy"], m["macro_f1"]))
        design_rows = list(rows)
        non_c1 = _non_c1_metrics(np.concatenate(yt_all), np.concatenate(yp_all))
        rows.append(_row("POOLED", pooled, model, val_score, feature_set, train_designs, edges, non_c1))
        pm = dt._metrics_from_confusion(pooled)
        log("  {} POOLED                   n={:>9,} accuracy={:.4f} macro_f1={:.4f}  non-C1 acc {:.4f}  "
            "non-C1 F1 {:.4f}".format(label, pm["n_samples"], pm["accuracy"], pm["macro_f1"],
                                      non_c1["non_c1_accuracy"], non_c1["non_c1_f1"]))
        return rows, design_rows, pooled, margins, trues

    log("{}: validation designs".format(task.title))
    val_rows, val_design_rows, _, _, _ = score_set(val_designs, val, "val")
    _write_csv(out / "val_metrics.csv", val_rows)
    del val
    pred_path = out / "pooled_predictions.csv"
    if pred_path.exists():
        pred_path.unlink()
    log("{}: held-out test designs".format(task.title))
    test_rows, test_design_rows, pooled, margins, trues = score_set(test_designs, None, "test", pred_path)
    _write_csv(out / "metrics.csv", test_rows)

    meta = dict(model="multi-class HD (RFF encoder, trained class hypervectors)", task=task.title,
                feature_set=feature_set, features=model.prep.feature_names,
                extras=[e[0] for e in model.prep.extras],
                mi_weights={n: round(float(w), 4) for n, w in zip(model.prep.feature_names, model.prep.weights)},
                selected=best, final_training=final_cfg, tuning_training=tune_cfg, seed=seed,
                similarity_scale=model.scale, class_edges_ns=edges.tolist(),
                prediction=("class = argmax cosine(H, P_k); non-C1 = predicted delay class is not C1; "
                            "this is not a timing violation"),
                timing_violation_definition="actual slack < 0; not computed because slack labels are unavailable",
                train_designs=train_designs, val_designs=val_designs, test_designs=test_designs,
                selection_rule="highest mean per-design macro F1 on the validation designs (paths.SPLITS)",
                val_macro_f1=val_score, tune_cap_per_design=TUNE_CAP, fit_cap_per_design=FIT_CAP,
                test_pooled_non_c1={k: test_rows[-1][k] for k in ("non_c1_accuracy", "non_c1_f1")})
    (out / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    _plots(out, pooled, val_design_rows, test_design_rows, np.concatenate(margins), np.concatenate(trues))


def _plots(out, pooled, val_rows, test_rows, margin, y):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    norm = pooled / np.maximum(pooled.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, "{:,}\n{:.0%}".format(pooled[i, j], norm[i, j]), ha="center", va="center",
                    fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(N_CLASSES), CLASS_LABELS)
    ax.set_yticks(range(N_CLASSES), CLASS_LABELS)
    ax.set_xlabel("predicted (HD)")
    ax.set_ylabel("true")
    ax.set_title("Multi-class HD, pooled test designs")
    fig.savefig(out / "confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = [r["design"] for r in val_rows + test_rows]
    vals = [r["macro_f1"] for r in val_rows + test_rows]
    colors = ["#9aa7b0"] * len(val_rows) + ["#2a6f97"] * len(test_rows)
    ax.bar(range(len(vals)), vals, color=colors)
    ax.set_xticks(range(len(vals)), labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("macro F1")
    ax.set_title("Multi-class HD per design (grey = validation, blue = test)")
    fig.savefig(out / "design_macro_f1.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    if len(margin) > 200000:
        idx = np.random.default_rng(SEED).choice(len(margin), 200000, replace=False)
        margin, y = margin[idx], y[idx]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(float(margin.min()), float(margin.max()) + 1e-6, 60)
    for c in range(N_CLASSES):
        if (y == c).any():
            ax.hist(margin[y == c], bins=bins, histtype="step", linewidth=1.3, label="true " + CLASS_LABELS[c])
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.text(0.0, ax.get_ylim()[1] * 0.95, "<- predicted non-C1 | predicted C1 -> ",
            fontsize=7, va="top", ha="center",
            backgroundcolor="white")
    ax.set_xlabel("C1 similarity margin = sim(C1) - max sim(C2..C5)")
    ax.set_ylabel("test samples")
    ax.set_title("Multi-class HD: C1 vs non-C1 margin by true class (negative -> non-C1)")
    ax.legend(fontsize=7)
    fig.savefig(out / "similarity_by_class.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main --
def main(argv=None):
    ap = argparse.ArgumentParser(description="multi-class HD delay-bin classification")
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
    print("approach {}: {} train, {} val, {} test designs; {} HD candidates per task".format(
        approach, len(train), len(val), len(test), 2 if quick else 2 * len(GAMMAS["net"])))
    out = Path(a.out) if a.out else paths.RESULTS_DIR / "slack_hd_approach{}".format(approach)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.task in ("net", "both"):
        run_task("net_delay", net_engine.NetDelayTask(), net_engine, "full", train, val, test, out,
                 quick, a.seed)
    if a.task in ("cell", "both"):
        run_task("cell_delay", cell_module.CellDelayTask(), cell_module.km, "lut_sta_ctx",
                 train, val, test, out, quick, a.seed)
    (out / "split.json").write_text(json.dumps(
        dict(approach=approach, train=train, val=val, test=test), indent=1), encoding="utf-8")
    print("done in {:.1f} min; results in {}".format((time.time() - t0) / 60, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
