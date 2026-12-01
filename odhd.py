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

import numpy as np
import psutil
from sklearn.metrics import confusion_matrix

import decision_tree as tree_pipeline
import paths


N_CLASSES = 5
CLASS_IDS = np.arange(N_CLASSES)
CLASS_LABELS = ["C1", "C2", "C3", "C4", "C5"]
CV_FOLDS = 3
DIMENSION = 10000
N_LEVELS = 64
EPOCHS = 10
LEARNING_RATE = 0.1
TRAIN_SAMPLE_CAP_PER_DESIGN = 1024
BATCH_SIZE = 256
SEED = 42
PROCESS = psutil.Process()


def _rss_mb():
    """Return the current process resident set size in MiB."""
    return PROCESS.memory_info().rss / (1024 ** 2)


def _class_edges(delays):
    return np.quantile(delays, np.linspace(0, 1, N_CLASSES + 1)[1:-1])


def _classes(delays, edges):
    return np.digitize(delays, edges).astype(np.int8)


def _sample_indices(n_samples, design):
    if n_samples <= TRAIN_SAMPLE_CAP_PER_DESIGN:
        return np.arange(n_samples)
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
        bundle = np.zeros((len(X), self.dimension), dtype=np.int16)
        for feature in range(self.n_features_in_):
            bins = np.searchsorted(
                self.bin_edges_[:, feature], X[:, feature], side="right"
            )
            bundle += self.feature_hv_[feature] * self.level_hv_[bins]
        return np.where(bundle >= 0, 1, -1).astype(np.int8)

    def _encode_all(self, X):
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
        quantiles = np.linspace(0, 1, self.levels + 1)[1:-1]
        self.bin_edges_ = np.quantile(X, quantiles, axis=0).astype(np.float32)

        rng = np.random.default_rng(self.seed)
        bipolar = np.array([-1, 1], dtype=np.int8)
        self.feature_hv_ = rng.choice(
            bipolar, size=(self.n_features_in_, self.dimension)
        )
        base_level = rng.choice(bipolar, size=self.dimension)
        flip_order = rng.permutation(self.dimension)
        self.level_hv_ = np.empty((self.levels, self.dimension), dtype=np.int8)
        for level in range(self.levels):
            n_flips = int(round(level * self.dimension / (self.levels - 1)))
            self.level_hv_[level] = base_level
            self.level_hv_[level, flip_order[:n_flips]] *= -1

        encoded = self._encode_all(X)
        class_counts = np.bincount(y, minlength=N_CLASSES)
        self.observed_classes_ = class_counts > 0
        prototypes = np.zeros((N_CLASSES, self.dimension), dtype=np.float32)
        for class_id in CLASS_IDS:
            members = encoded[y == class_id]
            if len(members):
                prototypes[class_id] = members.sum(axis=0, dtype=np.float32)
        prototypes = _normalize_rows(prototypes)

        for _ in range(self.epochs):
            positive = np.zeros_like(prototypes)
            negative = np.zeros_like(prototypes)
            positive_counts = np.zeros(N_CLASSES, dtype=np.int64)
            negative_counts = np.zeros(N_CLASSES, dtype=np.int64)
            for start in range(0, len(encoded), self.batch_size):
                stop = min(start + self.batch_size, len(encoded))
                batch = encoded[start:stop]
                targets = y[start:stop]
                similarities = batch @ prototypes.T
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
                update /= np.sqrt(self.dimension)
                prototypes[class_id] += self.learning_rate * update
            prototypes = _normalize_rows(prototypes)

        self.prototypes_ = prototypes
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("ODHD prediction features have an unexpected shape")
        if not np.isfinite(X).all():
            raise ValueError("ODHD prediction features contain non-finite values")
        predictions = np.empty(len(X), dtype=np.int8)
        for start in range(0, len(X), self.batch_size):
            stop = min(start + self.batch_size, len(X))
            encoded = self._encode_batch(X[start:stop])
            similarities = encoded @ self.prototypes_.T
            similarities[:, ~self.observed_classes_] = -np.inf
            predictions[start:stop] = similarities.argmax(axis=1)
        return predictions


def _fold_map(designs, full_sizes):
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


def _confusion_rows(design, cm):
    return [
        {
            "design": design,
            "true_class": CLASS_LABELS[true_index],
            "predicted_class": CLASS_LABELS[predicted_index],
            "count": int(cm[true_index, predicted_index]),
        }
        for true_index in range(N_CLASSES)
        for predicted_index in range(N_CLASSES)
    ]


def _sampled_training_data(task, engine, designs, feature_names):
    data = {}
    full_sizes = {}
    all_delays = []
    for design in designs:
        X, delays = tree_pipeline._load_design(
            task, engine, design, feature_names
        )
        full_sizes[design] = len(delays)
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
    fit_started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - fit_started
    rss_after_fit_mb = _rss_mb()
    del X_train, y_train, train

    metrics_rows = []
    confusion_rows = []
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
        confusion_rows.extend(_confusion_rows(design, cm))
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
    confusion_rows.extend(_confusion_rows("POOLED", pooled_cm))
    _write_rows(output_dir / "metrics.csv", metrics_rows)
    _write_rows(output_dir / "confusion_matrix.csv", confusion_rows)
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
