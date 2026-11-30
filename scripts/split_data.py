"""Create a frozen, patient-separated 60/20/20 train/validation/test split.

The default path uses one predeclared seed and never searches over labels.
The optional ``--search-seeds`` mode is an explicitly label-informed design
step and must be declared before model comparisons.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from pipeline_utils import (
    CLASS_NAMES,
    PROJECT_ROOT,
    WINDOW_SIZE,
    class_counts,
    sha256_file,
    validate_indices,
    validate_labels,
    write_json,
)

TARGET_RATIOS = {"train": 0.60, "validation": 0.20, "test": 0.20}
MIN_CLASS_SUPPORT = 30
DEFAULT_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory containing preprocessing outputs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Predeclared seed for the fixed group split.",
    )
    parser.add_argument(
        "--search-seeds",
        action="store_true",
        help=(
            "Search seeds 0..999 using labels. This is label-informed and must be "
            "declared before model comparisons."
        ),
    )
    parser.add_argument(
        "--max-seeds",
        type=int,
        default=1000,
        help="Number of candidate seeds when --search-seeds is used.",
    )
    return parser.parse_args()


def make_group_split(labels: np.ndarray, patient_groups: np.ndarray, seed: int):
    """Return train/validation/test indices using 60/20/20 group proportions."""
    # Hold out 40% of patient groups, then divide that temporary set evenly.
    first = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
    train_idx, temp_idx = next(first.split(labels, labels, groups=patient_groups))

    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(
        second.split(labels[temp_idx], labels[temp_idx], groups=patient_groups[temp_idx])
    )

    return train_idx, temp_idx[val_rel], temp_idx[test_rel]


def split_score(splits, labels: np.ndarray) -> float:
    """Score a candidate split against class proportions and target sizes."""
    overall = class_counts(labels) / len(labels)
    score = 0.0

    for split_name, indices in zip(("train", "validation", "test"), splits):
        proportions = class_counts(labels[indices]) / len(indices)
        score += float(np.abs(proportions - overall).sum())
        score += abs(len(indices) / len(labels) - TARGET_RATIOS[split_name])

    return score


def find_label_informed_seed(labels: np.ndarray, patient_groups: np.ndarray, max_seeds: int):
    """Find the closest split among seeds with the declared support rule."""
    best = None

    for seed in range(max_seeds):
        splits = make_group_split(labels, patient_groups, seed)
        supports = [class_counts(labels[index]) for index in splits]

        if any(np.any(counts < MIN_CLASS_SUPPORT) for counts in supports):
            continue

        score = split_score(splits, labels)
        if best is None or score < best[0]:
            best = (score, seed, splits)

    if best is None:
        raise RuntimeError(
            "No seed satisfied the declared support rule "
            f"({MIN_CLASS_SUPPORT} beats per class in every split)."
        )

    return best


def partition_summary(indices, labels, records, patient_groups) -> dict:
    counts = class_counts(labels[indices])
    return {
        "n_beats": int(len(indices)),
        "fraction": float(len(indices) / len(labels)),
        "records": sorted(str(record) for record in np.unique(records[indices])),
        "patient_groups": sorted(str(group) for group in np.unique(patient_groups[indices])),
        "class_counts": {
            name: int(counts[class_id]) for class_id, name in enumerate(CLASS_NAMES)
        },
        "classes_absent": [
            name for class_id, name in enumerate(CLASS_NAMES) if counts[class_id] == 0
        ],
        "classes_below_min_support": [
            name
            for class_id, name in enumerate(CLASS_NAMES)
            if 0 < counts[class_id] < MIN_CLASS_SUPPORT
        ],
    }


def print_distribution(name: str, summary: dict) -> None:
    print(f"\n{name}")
    print("-" * 60)
    print(f"Beats: {summary['n_beats']:,} ({100 * summary['fraction']:.2f}%)")
    print(f"Records: {', '.join(summary['records'])}")
    print(f"Patient groups: {', '.join(summary['patient_groups'])}")

    for class_name, count in summary["class_counts"].items():
        percentage = 100 * count / summary["n_beats"] if summary["n_beats"] else 0.0
        print(f"  {class_name}: {count:,} ({percentage:.2f}%)")

    if summary["classes_absent"]:
        print(f"  WARNING absent classes: {', '.join(summary['classes_absent'])}")
    if summary["classes_below_min_support"]:
        print(
            "  WARNING low support (<"
            f"{MIN_CLASS_SUPPORT}): {', '.join(summary['classes_below_min_support'])}"
        )


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir

    x_path = data_dir / "X_all.npy"
    y_path = data_dir / "y_all.npy"
    records_path = data_dir / "record_groups.npy"

    X = np.load(x_path, mmap_mode="r")
    labels = validate_labels(np.load(y_path), "y_all")
    records = np.asarray(np.load(records_path), dtype=str)

    if len(labels) != len(records):
        raise ValueError("Labels and record groups must have matching lengths.")
    if X.ndim != 2 or X.shape[0] != len(labels):
        raise ValueError("X_all must be two-dimensional with one row per label.")
    if X.shape[1] != WINDOW_SIZE:
        raise ValueError(
            f"X_all must contain {WINDOW_SIZE}-sample windows, got {X.shape[1]}. "
            "Rerun preprocessing."
        )

    input_hashes = {
        "X_all.npy": sha256_file(x_path),
        "y_all.npy": sha256_file(y_path),
        "record_groups.npy": sha256_file(records_path),
    }

    preprocessing_metadata_path = data_dir / "preprocessing_metadata.json"
    if preprocessing_metadata_path.exists():
        import json

        with open(preprocessing_metadata_path, encoding="utf-8") as handle:
            preprocessing_metadata = json.load(handle)

        for filename, digest in input_hashes.items():
            expected = preprocessing_metadata.get("arrays", {}).get(filename, {}).get("sha256")
            if expected and expected != digest:
                raise ValueError(
                    f"{filename} does not match preprocessing_metadata.json. "
                    "Rerun preprocessing before splitting."
                )
    else:
        print("WARNING: preprocessing_metadata.json is missing; hashes will still be saved.")

    patient_groups = np.where(records == "202", "201", records).astype(str)

    if args.search_seeds:
        score, seed, splits = find_label_informed_seed(
            labels, patient_groups, args.max_seeds
        )
        selection = {
            "method": "label_informed_seed_search",
            "label_informed": True,
            "seeds_searched": args.max_seeds,
            "min_support_per_class_per_split": MIN_CLASS_SUPPORT,
            "objective": "closest class proportions and target split sizes",
            "score": score,
        }
        print(f"Selected a label-informed seed after searching 0..{args.max_seeds - 1}.")
    else:
        seed = args.seed
        splits = make_group_split(labels, patient_groups, seed)
        selection = {
            "method": "fixed_seed_group_split",
            "label_informed": False,
            "seed": seed,
        }
        print(f"Using the predeclared fixed split seed: {seed}")

    train_idx, val_idx, test_idx = splits
    validate_indices(train_idx, val_idx, test_idx, len(labels), "patient split")

    train_groups = set(patient_groups[train_idx])
    val_groups = set(patient_groups[val_idx])
    test_groups = set(patient_groups[test_idx])

    if not (
        train_groups.isdisjoint(val_groups)
        and train_groups.isdisjoint(test_groups)
        and val_groups.isdisjoint(test_groups)
    ):
        raise ValueError("Patient groups overlap between splits.")

    partitions = {
        "train": partition_summary(train_idx, labels, records, patient_groups),
        "validation": partition_summary(val_idx, labels, records, patient_groups),
        "test": partition_summary(test_idx, labels, records, patient_groups),
    }

    missing_classes = {
        name: summary["classes_absent"]
        for name, summary in partitions.items()
        if summary["classes_absent"]
    }
    if missing_classes:
        raise RuntimeError(
            "The split does not represent every class in every partition: "
            f"{missing_classes}. Choose a predeclared seed that does, or use "
            "--search-seeds and declare the label-informed selection."
        )

    print("\nPatient-group overlap check passed!")
    print(f"Target ratios: {TARGET_RATIOS}")

    print_distribution("TRAIN", partitions["train"])
    print_distribution("VALIDATION", partitions["validation"])
    print_distribution("TEST", partitions["test"])

    np.save(data_dir / "train_idx.npy", train_idx)
    np.save(data_dir / "val_idx.npy", val_idx)
    np.save(data_dir / "test_idx.npy", test_idx)

    index_hashes = {
        filename: sha256_file(data_dir / filename)
        for filename in ("train_idx.npy", "val_idx.npy", "test_idx.npy")
    }

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target_ratios": TARGET_RATIOS,
        "selection": {**selection, "seed": int(seed)},
        "patient_grouping": {
            "rule": "record 202 is grouped with record 201 as one patient",
            "n_patient_groups": int(len(np.unique(patient_groups))),
        },
        "coverage_rule": {
            "all_classes_present": True,
            "min_support_warning": MIN_CLASS_SUPPORT,
        },
        "input_files": {
            filename: {"sha256": digest} for filename, digest in input_hashes.items()
        },
        "indices": {
            filename: {"sha256": digest} for filename, digest in index_hashes.items()
        },
        "partitions": partitions,
        "partitions_are_disjoint": True,
        "partitions_are_complete": True,
        "total_beats": int(len(labels)),
    }

    manifest_path = data_dir / "split_manifest.json"
    write_json(manifest_path, manifest)

    np.savez(
        data_dir / "split_metadata.npz",
        seed=np.asarray(seed),
        train_size=np.asarray(len(train_idx)),
        val_size=np.asarray(len(val_idx)),
        test_size=np.asarray(len(test_idx)),
        manifest_sha256=np.asarray(sha256_file(manifest_path)),
    )

    print(f"\nFrozen split manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
