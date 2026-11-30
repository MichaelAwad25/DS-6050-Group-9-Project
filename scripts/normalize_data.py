"""Normalize ECG windows using training-only statistics.

Validates the frozen split, array generations and partitions before fitting the
mean and standard deviation on the training set only.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline_utils import (
    CLASS_NAMES,
    NUM_CLASSES,
    PROJECT_ROOT,
    class_counts,
    sha256_file,
    validate_feature_matrix,
    validate_indices,
    validate_labels,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory containing preprocessing and split outputs.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} is missing. Run the preceding pipeline step first."
        )
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def verify_hashes(data_dir: Path, manifest: dict) -> tuple[dict, dict]:
    """Verify source arrays and split indices against the frozen manifest."""
    source_hashes = {}

    for filename, record in manifest.get("input_files", {}).items():
        path = data_dir / filename
        digest = sha256_file(path)
        if digest != record["sha256"]:
            raise ValueError(
                f"{filename} does not match split_manifest.json. "
                "The split is stale; rerun split_data.py."
            )
        source_hashes[filename] = digest

    index_hashes = {}
    for filename, record in manifest.get("indices", {}).items():
        path = data_dir / filename
        digest = sha256_file(path)
        if digest != record["sha256"]:
            raise ValueError(
                f"{filename} does not match split_manifest.json. "
                "Rerun split_data.py to regenerate the frozen split."
            )
        index_hashes[filename] = digest

    return source_hashes, index_hashes


def print_distribution(name: str, labels: np.ndarray) -> None:
    counts = class_counts(labels)
    print(f"{name}: {len(labels):,} beats")

    for class_id, class_name in enumerate(CLASS_NAMES):
        percentage = 100 * counts[class_id] / len(labels) if len(labels) else 0.0
        print(f"  {class_name}: {counts[class_id]:,} ({percentage:.2f}%)")


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir

    manifest_path = data_dir / "split_manifest.json"
    manifest = load_json(manifest_path)
    source_hashes, index_hashes = verify_hashes(data_dir, manifest)

    X = np.load(data_dir / "X_all.npy", mmap_mode="r")
    y = validate_labels(np.load(data_dir / "y_all.npy"), "y_all")
    records = np.asarray(np.load(data_dir / "record_groups.npy"), dtype=str)

    if X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError("X_all must be two-dimensional with one row per label.")
    if len(records) != len(y):
        raise ValueError("record_groups must have one entry per label.")

    train_idx = np.load(data_dir / "train_idx.npy")
    val_idx = np.load(data_dir / "val_idx.npy")
    test_idx = np.load(data_dir / "test_idx.npy")

    validate_indices(train_idx, val_idx, test_idx, len(y), "normalization split")

    X_train = np.array(X[train_idx], dtype=np.float32)
    X_val = np.array(X[val_idx], dtype=np.float32)
    X_test = np.array(X[test_idx], dtype=np.float32)

    y_train = validate_labels(y[train_idx], "y_train")
    y_val = validate_labels(y[val_idx], "y_val")
    y_test = validate_labels(y[test_idx], "y_test")

    for name, features, labels in [
        ("X_train", X_train, y_train),
        ("X_val", X_val, y_val),
        ("X_test", X_test, y_test),
    ]:
        validate_feature_matrix(features, name)
        if len(features) != len(labels):
            raise ValueError(f"{name} and its labels have different lengths.")

    train_mean = float(np.mean(X_train, dtype=np.float64))
    train_std = float(np.std(X_train, dtype=np.float64))

    print("Training mean:", train_mean)
    print("Training standard deviation:", train_std)

    if not np.isfinite(train_mean) or not np.isfinite(train_std):
        raise ValueError("Training mean or standard deviation is not finite.")
    if train_std < 1e-8:
        raise ValueError("Training standard deviation is too small for normalization.")

    X_train = ((X_train - train_mean) / train_std).astype(np.float32)
    X_val = ((X_val - train_mean) / train_std).astype(np.float32)
    X_test = ((X_test - train_mean) / train_std).astype(np.float32)

    for name, features in [
        ("X_train", X_train),
        ("X_val", X_val),
        ("X_test", X_test),
    ]:
        if not np.all(np.isfinite(features)):
            raise ValueError(f"{name} contains NaN or infinite values after normalization.")

    print("\nNormalized dataset shapes:")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    print("\nNormalized training mean:", float(np.mean(X_train)))
    print("Normalized training std:", float(np.std(X_train)))

    print("\nClass distribution:")
    print_distribution("TRAIN", y_train)
    print_distribution("VALIDATION", y_val)
    print_distribution("TEST", y_test)

    arrays = {
        "X_train.npy": X_train,
        "y_train.npy": y_train,
        "X_val.npy": X_val,
        "y_val.npy": y_val,
        "X_test.npy": X_test,
        "y_test.npy": y_test,
    }

    for filename, array in arrays.items():
        np.save(data_dir / filename, array)

    np.savez(
        data_dir / "normalization_stats.npz",
        mean=np.asarray(train_mean),
        std=np.asarray(train_std),
        fit_split=np.asarray("train"),
        num_classes=np.asarray(NUM_CLASSES),
        class_names=np.asarray(CLASS_NAMES),
    )

    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "global z-score fitted on training split only",
        "fit_split": "train",
        "mean": train_mean,
        "std": train_std,
        "split_manifest_sha256": sha256_file(manifest_path),
        "source_hashes": source_hashes,
        "index_hashes": index_hashes,
        "class_counts": {
            "train": {name: int(class_counts(y_train)[i]) for i, name in enumerate(CLASS_NAMES)},
            "validation": {
                name: int(class_counts(y_val)[i]) for i, name in enumerate(CLASS_NAMES)
            },
            "test": {name: int(class_counts(y_test)[i]) for i, name in enumerate(CLASS_NAMES)},
        },
        "arrays": {},
    }

    for filename, array in arrays.items():
        path = data_dir / filename
        metadata["arrays"][filename] = {
            "sha256": sha256_file(path),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }

    write_json(data_dir / "normalization_metadata.json", metadata)

    print("\nAll normalized datasets saved successfully!")


if __name__ == "__main__":
    main()
