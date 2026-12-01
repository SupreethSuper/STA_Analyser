"""One-class hyperdimensional classifier for the existing delay tasks.

The script uses the decision-tree feature extractors and the fixed 14/7
design split. Numerical inputs are quantized using fit-only feature edges,
bound to bipolar level hypervectors, and bundled into one hypervector per
sample. Five class prototypes are learned and fine-tuned with cosine scores.
"""

import csv
import json
import time
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
from sklearn.metrics import confusion_matrix

import decision_tree as tree_pipeline
import paths


N_CLASSES = 5
CLASS_IDS = np.arange(N_CLASSES)
CLASS_LABELS = ["C1", "C2", "C3", "C4", "C5"]
CV_FOLDS = 3
# A 10,000-dimensional code gives random bipolar vectors low accidental
# similarity while keeping prototype comparisons to only five dot products.
DIMENSION = 10000
# Scalar features are quantized into ordinal levels before hypervector coding.
N_LEVELS = 64
EPOCHS = 10
LEARNING_RATE = 0.1
# Retaining every encoded training row would require 10,000 bytes per sample.
# A deterministic per-design cap bounds memory while preserving circuit balance.
TRAIN_SAMPLE_CAP_PER_DESIGN = 1024
# Encoding is batched so temporary bundles do not scale with the full dataset.
BATCH_SIZE = 256
SEED = 42
PROCESS = psutil.Process()


def _rss_mb():
    """Return the current process resident set size in MiB."""
    return PROCESS.memory_info().rss / (1024 ** 2)


def _class_edges(delays):
    # Equal-frequency boundaries match decision_tree.py. Callers pass only
    # training delays (and only the fit designs during cross-validation).
    return np.quantile(delays, np.linspace(0, 1, N_CLASSES + 1)[1:-1])


def _classes(delays, edges):
    return np.digitize(delays, edges).astype(np.int8)


def _sample_indices(n_samples, design):
    if n_samples <= TRAIN_SAMPLE_CAP_PER_DESIGN:
        return np.arange(n_samples)
    # Stable per-design sampling makes folds and repeated runs comparable
    # without letting large circuits dominate the training sample.
    seed = (SEED + zlib.crc32(design.encode("utf-8"))) % (2 ** 32)
    return np.sort(np.random.default_rng(seed).choice(
        n_samples, TRAIN_SAMPLE_CAP_PER_DESIGN, replace=False
    ))


def _normalize_rows(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(
        values, norms, out=np.zeros_like(values), where=norms > 0
    )


class ODHDClassifier:
    """Bipolar hypervector encoder with one cosine-similarity prototype/class."""

    def __init__(self, dimension=DIMENSION, levels=N_LEVELS, epochs=EPOCHS,
                 learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE, seed=SEED):
        if dimension < 1 or levels < 2 or epochs < 0 or batch_size < 1:
            raise ValueError("Invalid ODHD dimensions, levels, epochs, or batch size")
        self.dimension = dimension
        self.levels = levels
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.seed = seed

    def _encode_batch(self, X):
        # Each scalar selects one level code; elementwise multiplication with
        # its feature code binds value identity and feature identity together.
        # Summing the bound codes is HD superposition; its sign restores a
        # fixed bipolar (-1, +1) representation for the next stage.
        bundle = np.zeros((len(X), self.dimension), dtype=np.int16)
        for feature in range(self.n_features_in_):
            bins = np.searchsorted(
                self.bin_edges_[:, feature], X[:, feature], side="right"
            )
            bundle += self.feature_hv_[feature] * self.level_hv_[bins]
        return np.where(bundle >= 0, 1, -1).astype(np.int8)

    def _encode_all(self, X):
        # Keep a compact bipolar matrix for the training subset. Batch-local
        # int16 bundles avoid allocating (samples x features x dimensions).
        encoded = np.empty((len(X), self.dimension), dtype=np.int8)
        for start in range(0, len(X), self.batch_size):
            stop = min(start + self.batch_size, len(X))
            encoded[start:stop] = self._encode_batch(X[start:stop])
        return encoded

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int8)
        if X.ndim != 2 or len(X) != len(y) or not len(y):
            raise ValueError("ODHD requires a non-empty 2-D feature matrix and labels")
        if not np.isfinite(X).all() or not np.isin(y, CLASS_IDS).all():
            raise ValueError("ODHD training data contains invalid features or classes")

        self.n_features_in_ = X.shape[1]
        # Quantile edges are learned from this fit call only. In CV this is
        # strictly the fold's fit designs; validation and test values never
        # affect how numeric inputs are assigned to hypervector levels.
        quantiles = np.linspace(0, 1, self.levels + 1)[1:-1]
        self.bin_edges_ = np.quantile(X, quantiles, axis=0).astype(np.float32)

        rng = np.random.default_rng(self.seed)
        bipolar = np.array([-1, 1], dtype=np.int8)
        # A feature code binds the same scalar level differently for each
        # column, so equal numeric values in different features stay distinct.
        self.feature_hv_ = rng.choice(
            bipolar, size=(self.n_features_in_, self.dimension)
        )
        # Adjacent scalar levels should have similar codes. Starting from one
        # random base and progressively flipping dimensions creates that
        # ordinal similarity, unlike independent random codes per level.
        base_level = rng.choice(bipolar, size=self.dimension)
        flip_order = rng.permutation(self.dimension)
        self.level_hv_ = np.empty((self.levels, self.dimension), dtype=np.int8)
        for level in range(self.levels):
            n_flips = int(round(level * self.dimension / (self.levels - 1)))
            self.level_hv_[level] = base_level
            self.level_hv_[level, flip_order[:n_flips]] *= -1

        encoded = self._encode_all(X)
        # The initial prototype is the class superposition: sum member codes,
        # then normalize so cosine comparison is not biased by class size.
        class_counts = np.bincount(y, minlength=N_CLASSES)
        self.observed_classes_ = class_counts > 0
        prototypes = np.zeros((N_CLASSES, self.dimension), dtype=np.float32)
        for class_id in CLASS_IDS:
            members = encoded[y == class_id]
            if len(members):
                prototypes[class_id] = members.sum(axis=0, dtype=np.float32)
        prototypes = _normalize_rows(prototypes)

        # Fine-tune with a batch perceptron-style correction. A mistaken
        # example pulls its true prototype toward the sample and pushes the
        # predicted prototype away; all updates are accumulated before each
        # epoch's normalization to avoid order-dependent online updates.
        for _ in range(self.epochs):
            positive = np.zeros_like(prototypes)
            negative = np.zeros_like(prototypes)
            positive_counts = np.zeros(N_CLASSES, dtype=np.int64)
            negative_counts = np.zeros(N_CLASSES, dtype=np.int64)
            for start in range(0, len(encoded), self.batch_size):
                stop = min(start + self.batch_size, len(encoded))
                batch = encoded[start:stop]
                targets = y[start:stop]
                # Bipolar sample norms are constant, and prototypes are
                # unit-normalized, so these dot products rank cosine scores.
                similarities = batch @ prototypes.T
                # A fold can lack a class; its zero prototype must not win
                # merely because every observed-class score is negative.
                similarities[:, ~self.observed_classes_] = -np.inf
                predictions = similarities.argmax(axis=1)
                mistakes = predictions != targets
                if not mistakes.any():
                    continue
                for class_id in CLASS_IDS:
                    target_mask = mistakes & (targets == class_id)
                    predicted_mask = mistakes & (predictions == class_id)
                    if target_mask.any():
                        positive[class_id] += batch[target_mask].sum(
                            axis=0, dtype=np.float32
                        )
                        positive_counts[class_id] += int(target_mask.sum())
                    if predicted_mask.any():
                        negative[class_id] += batch[predicted_mask].sum(
                            axis=0, dtype=np.float32
                        )
                        negative_counts[class_id] += int(predicted_mask.sum())
            for class_id in CLASS_IDS:
                if not self.observed_classes_[class_id]:
                    continue
                update = np.zeros(self.dimension, dtype=np.float32)
                if positive_counts[class_id]:
                    update += positive[class_id] / class_counts[class_id]
                if negative_counts[class_id]:
                    update -= negative[class_id] / class_counts[class_id]
                # Scale by dimension because a sum of D bipolar components
                # has magnitude proportional to sqrt(D); this keeps the
                # learning rate stable when the configured dimension changes.
                update /= np.sqrt(self.dimension)
                prototypes[class_id] += self.learning_rate * update
            # Re-normalization restores cosine geometry after each update.
            prototypes = _normalize_rows(prototypes)

        self.prototypes_ = prototypes
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("ODHD prediction features have an unexpected shape")
        if not np.isfinite(X).all():
            raise ValueError("ODHD prediction features contain non-finite values")
        # Encode and score in batches: held-out designs can contain far more
        # arcs than the bounded training subset.
        predictions = np.empty(len(X), dtype=np.int8)
        for start in range(0, len(X), self.batch_size):
            stop = min(start + self.batch_size, len(X))
            encoded = self._encode_batch(X[start:stop])
            similarities = encoded @ self.prototypes_.T
            similarities[:, ~self.observed_classes_] = -np.inf
            predictions[start:stop] = similarities.argmax(axis=1)
        return predictions


def _fold_map(designs, full_sizes):
    # Interleave large designs so fold sizes are less skewed, while every
    # design remains wholly in one validation fold.
    ordered = sorted(designs, key=lambda design: -full_sizes[design])
    return {design: index % CV_FOLDS for index, design in enumerate(ordered)}


def _write_rows(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty results table: {}".format(path))
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _metrics_row(design, cm, cv_score, cv_seconds, fit_seconds,
                 inference_seconds, rss_before_fit_mb, rss_after_fit_mb,
                 rss_after_inference_mb, class_edges, feature_set,
                 train_designs):
    metrics = tree_pipeline._metrics_from_confusion(cm)
    row = {
        "design": design,
        "n_samples": metrics["n_samples"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "cv_macro_f1": cv_score,
        "cv_seconds": cv_seconds,
        "training_seconds": fit_seconds,
        "inference_seconds": inference_seconds,
        "rss_before_fit_mb": rss_before_fit_mb,
        "rss_after_fit_mb": rss_after_fit_mb,
        "rss_after_inference_mb": rss_after_inference_mb,
        "feature_set": feature_set,
        "training_designs": ";".join(train_designs),
    }
    for index, label in enumerate(CLASS_LABELS):
        row["{}_precision".format(label)] = metrics["precision"][index]
        row["{}_recall".format(label)] = metrics["recall"][index]
        row["{}_f1".format(label)] = metrics["f1"][index]
        row["{}_support".format(label)] = int(metrics["support"][index])
        row["edge_{}_upper_ns".format(label)] = (
            float(class_edges[index]) if index < len(class_edges) else ""
        )
    for true_index, true_label in enumerate(CLASS_LABELS):
        for predicted_index, predicted_label in enumerate(CLASS_LABELS):
            row["cm_{}_{}".format(true_label, predicted_label)] = int(
                cm[true_index, predicted_index]
            )
    return row


def _save_confusion_matrix(path, cm):
    # Plot the pooled held-out counts; the per-design matrices are retained in
    # metrics.csv so the image remains a readable single summary.
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, label="samples")
    ax.set_xticks(CLASS_IDS, CLASS_LABELS)
    ax.set_yticks(CLASS_IDS, CLASS_LABELS)
    ax.set(
        xlabel="predicted class",
        ylabel="true class",
        title="Pooled held-out ODHD confusion matrix",
    )
    threshold = cm.max() / 2 if cm.size else 0
    for row in range(N_CLASSES):
        for column in range(N_CLASSES):
            ax.text(
                column, row, str(int(cm[row, column])),
                ha="center", va="center",
                color="white" if cm[row, column] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _sampled_training_data(task, engine, designs, feature_names):
    data = {}
    full_sizes = {}
    all_delays = []
    for design in designs:
        X, delays = tree_pipeline._load_design(
            task, engine, design, feature_names
        )
        full_sizes[design] = len(delays)
        # Preserve every training delay for quantile boundaries, but retain
        # only the deterministic feature sample needed by the HD encoder.
        all_delays.append(delays)
        selected = _sample_indices(len(delays), design)
        data[design] = (X[selected], delays[selected], delays)
        print(
            "  {:15} full={:>9,} train_sample={:>7,}".format(
                design, len(delays), len(selected)
            ),
            flush=True,
        )
    return data, full_sizes, np.concatenate(all_delays)


def _cross_validate(data, full_sizes, designs):
    fold_for = _fold_map(designs, full_sizes)
    rows = []
    design_scores = []
    cv_started = time.perf_counter()
    for fold in range(CV_FOLDS):
        fit_designs = [d for d in designs if fold_for[d] != fold]
        validation_designs = [d for d in designs if fold_for[d] == fold]
        # Use full delays from fit designs for the fold's target boundaries;
        # class labels on both fit and validation samples share these edges.
        fold_edges = _class_edges(np.concatenate([data[d][2] for d in fit_designs]))
        X_fit = np.concatenate([data[d][0] for d in fit_designs], axis=0)
        y_fit = np.concatenate([
            _classes(data[d][1], fold_edges) for d in fit_designs
        ])
        model = ODHDClassifier(seed=SEED + fold)
        rss_before_fit_mb = _rss_mb()
        fit_started = time.perf_counter()
        model.fit(X_fit, y_fit)
        fit_seconds = time.perf_counter() - fit_started
        rss_after_fit_mb = _rss_mb()
        del X_fit, y_fit
        for design in validation_designs:
            X_valid, delays, _ = data[design]
            y_true = _classes(delays, fold_edges)
            inference_started = time.perf_counter()
            y_pred = model.predict(X_valid)
            inference_seconds = time.perf_counter() - inference_started
            cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
            metrics = tree_pipeline._metrics_from_confusion(cm)
            design_scores.append(metrics["macro_f1"])
            rows.append({
                "fold": fold,
                "design": design,
                "n_samples": len(y_true),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "class_edges_ns": json.dumps(fold_edges.tolist()),
                "training_seconds": fit_seconds,
                "inference_seconds": inference_seconds,
                "rss_before_fit_mb": rss_before_fit_mb,
                "rss_after_fit_mb": rss_after_fit_mb,
                "rss_after_inference_mb": _rss_mb(),
            })
            del X_valid, delays, y_true, y_pred
        del model
    return float(np.mean(design_scores)), time.perf_counter() - cv_started, rows


def run_task(task_name, task, engine, feature_set, train_designs,
             test_designs, output_root):
    feature_names = list(task.featsets[feature_set])
    output_dir = output_root / task_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n{}: loading {} training designs".format(task.title, len(train_designs)))
    train, full_sizes, train_delays = _sampled_training_data(
        task, engine, train_designs, feature_names
    )
    # Final target classes use all training-design delays. Test delays are
    # loaded later only for evaluation and never enter these boundaries.
    class_edges = _class_edges(train_delays)
    del train_delays
    cv_score, cv_seconds, cv_rows = _cross_validate(
        train, full_sizes, train_designs
    )
    _write_rows(output_dir / "cross_validation.csv", cv_rows)
    print(
        "CV mean per-design macro F1={:.4f} ({:.1f}s)".format(
            cv_score, cv_seconds
        ),
        flush=True,
    )

    X_train = np.concatenate([train[d][0] for d in train_designs], axis=0)
    y_train = np.concatenate([
        _classes(train[d][1], class_edges) for d in train_designs
    ])
    rss_before_fit_mb = _rss_mb()
    model = ODHDClassifier(seed=SEED)
    # Report final-fit time separately from the design-grouped CV work above.
    fit_started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - fit_started
    rss_after_fit_mb = _rss_mb()
    del X_train, y_train, train

    metrics_rows = []
    pooled_cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    total_inference_seconds = 0.0
    for design in test_designs:
        X_test, delays = tree_pipeline._load_design(
            task, engine, design, feature_names
        )
        y_true = _classes(delays, class_edges)
        inference_started = time.perf_counter()
        y_pred = model.predict(X_test)
        inference_seconds = time.perf_counter() - inference_started
        total_inference_seconds += inference_seconds
        rss_after_inference_mb = _rss_mb()
        cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
        pooled_cm += cm
        metrics_rows.append(_metrics_row(
            design, cm, cv_score, cv_seconds, fit_seconds, inference_seconds,
            rss_before_fit_mb, rss_after_fit_mb, rss_after_inference_mb,
            class_edges, feature_set, train_designs,
        ))
        metrics = tree_pipeline._metrics_from_confusion(cm)
        print(
            "  {}: n={} accuracy={:.4f} macro_f1={:.4f} inference={:.2f}s".format(
                design, metrics["n_samples"], metrics["accuracy"],
                metrics["macro_f1"], inference_seconds
            ),
            flush=True,
        )
        del X_test, delays, y_true, y_pred

    metrics_rows.append(_metrics_row(
        "POOLED", pooled_cm, cv_score, cv_seconds, fit_seconds,
        total_inference_seconds, rss_before_fit_mb, rss_after_fit_mb,
        rss_after_inference_mb, class_edges, feature_set, train_designs,
    ))
    _write_rows(output_dir / "metrics.csv", metrics_rows)
    _save_confusion_matrix(output_dir / "confusion_matrix.png", pooled_cm)
    # Keep the exact configuration and split beside the metrics so results
    # can be interpreted without relying on the script's current defaults.
    (output_dir / "metadata.json").write_text(json.dumps({
        "task": task.title,
        "feature_set": feature_set,
        "features": feature_names,
        "train_designs": train_designs,
        "test_designs": test_designs,
        "class_edges_ns": class_edges.tolist(),
        "hypervector_dimension": DIMENSION,
        "hypervector_values": "bipolar",
        "feature_quantization_levels": N_LEVELS,
        "prototypes": N_CLASSES,
        "similarity": "cosine",
        "fine_tuning_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "training_sample_cap_per_design": TRAIN_SAMPLE_CAP_PER_DESIGN,
        "cv_folds": CV_FOLDS,
        "cv_macro_f1": cv_score,
        "cv_seconds": cv_seconds,
        "training_seconds": fit_seconds,
    }, indent=2), encoding="utf-8")
    pooled = tree_pipeline._metrics_from_confusion(pooled_cm)
    print(
        "  POOLED: n={} accuracy={:.4f} macro_f1={:.4f} weighted_f1={:.4f}".format(
            pooled["n_samples"], pooled["accuracy"], pooled["macro_f1"],
            pooled["weighted_f1"],
        ),
        flush=True,
    )


def main():
    # Reuse the same feature-extraction modules and canonical design keys as
    # decision_tree.py; only the classifier and output directory differ.
    net_delay_file, cell_delay_file = paths.paths().dependency_paths()
    net_engine = tree_pipeline._load_module("odhd_net_kmeans", net_delay_file)
    cell_module = tree_pipeline._load_module("odhd_cell_kmeans", cell_delay_file)
    train_designs = sorted(net_engine.train_data_keys)
    test_designs = sorted(net_engine.test_data_keys)
    if len(train_designs) != 14 or len(test_designs) != 7:
        raise ValueError("Expected the existing 14/7 split across 21 designs")

    result_dir = Path(paths.paths().dataset_files()[3]) / "odhd"
    result_dir.mkdir(parents=True, exist_ok=True)
    run_task(
        "net_delay", net_engine.NetDelayTask(), net_engine, "full",
        train_designs, test_designs, result_dir,
    )
    run_task(
        "cell_delay", cell_module.CellDelayTask(), cell_module.km,
        "lut_sta_ctx", train_designs, test_designs, result_dir,
    )


if __name__ == "__main__":
    main()
