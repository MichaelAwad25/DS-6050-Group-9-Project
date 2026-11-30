"""Shared constants and validation helpers for the ECG pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Approved four-class AAMI-style protocol used throughout the project.
CLASS_NAMES = ("N", "S", "V", "F")
NUM_CLASSES = len(CLASS_NAMES)
CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}

# One-second window at the MIT-BIH sampling rate, anchored on the annotation.
SAMPLING_FREQUENCY = 360
SAMPLES_BEFORE = 144
SAMPLES_AFTER = 216
WINDOW_SIZE = SAMPLES_BEFORE + SAMPLES_AFTER  # 360 samples = 1 second

# Protocol exclusions from the approved proposal / milestone feedback.
EXCLUDED_RECORDS = frozenset({"102", "104", "107", "217"})
MITBIH_RECORDS = frozenset(
    [str(record) for record in range(100, 125) if record not in {110, 120}]
    + [
        "200", "201", "202", "203", "205", "207", "208", "209", "210", "212",
        "213", "214", "215", "217", "219", "220", "221", "222", "223", "228",
        "230", "231", "232", "233", "234",
    ]
)
LEAD_NAME = "MLII"


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_counts(labels, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Count labels for the fixed class IDs."""
    return np.bincount(np.asarray(labels), minlength=num_classes)[:num_classes]


def validate_labels(labels, name: str = "labels", num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Validate that labels are integers in the declared class range."""
    labels = np.asarray(labels)

    if labels.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {labels.shape}.")
    if len(labels) == 0:
        raise ValueError(f"{name} is empty.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name} must contain integer labels, got dtype {labels.dtype}.")
    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError(
            f"{name} contains labels outside 0..{num_classes - 1}: "
            f"min={labels.min()}, max={labels.max()}."
        )

    return labels


def validate_feature_matrix(
    features,
    name: str = "features",
    width: int = WINDOW_SIZE,
    check_finite: bool = True,
) -> np.ndarray:
    """Validate a two-dimensional ECG feature matrix."""
    features = np.asarray(features)

    if features.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got shape {features.shape}.")
    if features.shape[0] == 0:
        raise ValueError(f"{name} is empty.")
    if features.shape[1] != width:
        raise ValueError(
            f"{name} must have {width} samples per beat, got {features.shape[1]}."
        )
    if check_finite and not np.all(np.isfinite(features)):
        raise ValueError(f"{name} contains NaN or infinite values.")

    return features


def validate_indices(
    train_idx,
    val_idx,
    test_idx,
    total: int,
    name: str = "split",
) -> None:
    """Validate unique, disjoint, complete integer partitions of 0..total-1."""
    arrays = {"train": train_idx, "validation": val_idx, "test": test_idx}
    seen = []

    for split_name, indices in arrays.items():
        indices = np.asarray(indices)

        if indices.ndim != 1:
            raise ValueError(f"{split_name} indices must be one-dimensional.")
        if len(indices) == 0:
            raise ValueError(f"{split_name} indices are empty.")
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(f"{split_name} indices must be integers.")
        if indices.min() < 0 or indices.max() >= total:
            raise ValueError(
                f"{split_name} indices must be in 0..{total - 1}; "
                f"got min={indices.min()}, max={indices.max()}."
            )
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"{split_name} indices contain duplicates.")

        seen.append(indices)

    combined = np.concatenate(seen)
    if len(np.unique(combined)) != len(combined):
        raise ValueError("Split partitions overlap.")

    if len(combined) != total:
        raise ValueError(
            f"{name} partitions cover {len(combined):,} of {total:,} examples."
        )

    if not np.array_equal(np.sort(combined), np.arange(total)):
        raise ValueError(f"{name} partitions are not a complete set of indices.")


def write_json(path: str | Path, payload) -> None:
    """Write indented JSON with a trailing newline."""
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
