"""Extract filtered, four-class heartbeat windows from MIT-BIH recordings.

Implements the approved protocol:
* MLII lead selected by name (not by channel position),
* records 102, 104, 107 and 217 excluded,
* paced / unclassifiable symbols excluded,
* one-second windows: 144 samples before and 216 after each annotation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt

from pipeline_utils import (
    CLASS_IDS,
    CLASS_NAMES,
    EXCLUDED_RECORDS,
    LEAD_NAME,
    MITBIH_RECORDS,
    PROJECT_ROOT,
    SAMPLES_AFTER,
    SAMPLES_BEFORE,
    SAMPLING_FREQUENCY,
    WINDOW_SIZE,
    sha256_file,
    write_json,
)

LOWCUT = 0.5
HIGHCUT = 40.0
FILTER_ORDER = 4

# Four-class AAMI-style mapping approved for this project.
BEAT_CLASSES = {
    "N": CLASS_IDS["N"],
    "L": CLASS_IDS["N"],
    "R": CLASS_IDS["N"],
    "e": CLASS_IDS["N"],
    "j": CLASS_IDS["N"],
    "A": CLASS_IDS["S"],
    "a": CLASS_IDS["S"],
    "J": CLASS_IDS["S"],
    "S": CLASS_IDS["S"],
    "V": CLASS_IDS["V"],
    "E": CLASS_IDS["V"],
    "F": CLASS_IDS["F"],
}

# Symbols deliberately excluded: paced beats ("/", "f"), unclassifiable ("Q"),
# and all non-beat annotations (e.g. rhythm markers), which are simply absent
# from BEAT_CLASSES.


def select_mlii_channel(record, record_id: str) -> int:
    """Return the channel index for MLII, or raise if the lead is absent."""
    signal_names = [str(name).strip() for name in record.sig_name]

    try:
        return signal_names.index(LEAD_NAME)
    except ValueError as exc:
        raise ValueError(
            f"Record {record_id} does not contain the {LEAD_NAME} lead; "
            f"available leads: {signal_names}"
        ) from exc


def preprocess_record(record_id: str, raw_dir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Filter one ECG recording and extract four-class heartbeat windows."""

    record_path = str(raw_dir / record_id)
    record = wfdb.rdrecord(record_path)
    annotation = wfdb.rdann(record_path, "atr")

    fs = float(record.fs)
    if not np.isclose(fs, SAMPLING_FREQUENCY):
        raise ValueError(
            f"Record {record_id} has sampling rate {fs} Hz; "
            f"expected {SAMPLING_FREQUENCY} Hz."
        )

    channel_index = select_mlii_channel(record, record_id)
    signal = np.asarray(record.p_signal[:, channel_index], dtype=np.float64)

    if not np.all(np.isfinite(signal)):
        raise ValueError(f"Record {record_id} contains non-finite {LEAD_NAME} samples.")

    sos = butter(
        FILTER_ORDER,
        [LOWCUT, HIGHCUT],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    filtered_signal = sosfiltfilt(sos, signal)

    windows = []
    labels = []

    for sample, symbol in zip(annotation.sample, annotation.symbol):
        if symbol not in BEAT_CLASSES:
            continue

        start = int(sample) - SAMPLES_BEFORE
        end = int(sample) + SAMPLES_AFTER

        if start < 0 or end > len(filtered_signal):
            continue

        beat = filtered_signal[start:end]

        if len(beat) != WINDOW_SIZE:
            continue
        if not np.all(np.isfinite(beat)):
            continue

        windows.append(beat)
        labels.append(BEAT_CLASSES[symbol])

    if windows:
        X = np.asarray(windows, dtype=np.float32).reshape(-1, WINDOW_SIZE)
    else:
        X = np.empty((0, WINDOW_SIZE), dtype=np.float32)

    y = np.asarray(labels, dtype=np.int64)

    info = {
        "lead": LEAD_NAME,
        "lead_channel_index": channel_index,
        "beats": int(len(y)),
        "class_counts": {
            name: int(np.sum(y == class_id))
            for class_id, name in enumerate(CLASS_NAMES)
        },
    }
    return X, y, info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing the WFDB records.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory for generated arrays and metadata.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = args.raw_dir
    processed_dir = args.processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)

    record_ids = sorted(path.stem for path in raw_dir.glob("*.hea"))
    if not record_ids:
        raise FileNotFoundError(f"No WFDB headers found in {raw_dir}.")

    excluded_found = sorted(set(record_ids) & EXCLUDED_RECORDS)
    included_ids = [record_id for record_id in record_ids if record_id not in EXCLUDED_RECORDS]

    print(f"Found {len(record_ids)} raw recordings.")
    print(f"Excluding protocol records: {', '.join(sorted(EXCLUDED_RECORDS))}")
    print(f"Processing {len(included_ids)} recordings.")

    if len(included_ids) != 44:
        expected_included = MITBIH_RECORDS - EXCLUDED_RECORDS
        missing = sorted(expected_included - set(record_ids))
        print(
            "WARNING: expected 44 included recordings after protocol exclusions, "
            f"found {len(included_ids)}. Missing non-excluded records: {missing}"
        )

    all_windows = []
    all_labels = []
    all_record_ids = []
    record_info = {}
    missing_lead = []

    for record_id in included_ids:
        print(f"Processing record {record_id}...")

        try:
            X, y, info = preprocess_record(record_id, raw_dir)
        except ValueError as exc:
            if f"does not contain the {LEAD_NAME} lead" in str(exc):
                print(f"  SKIPPED: {exc}")
                missing_lead.append(record_id)
                record_info[record_id] = {"skipped": "missing_lead"}
                continue
            raise

        all_windows.append(X)
        all_labels.append(y)
        all_record_ids.extend([record_id] * len(y))
        record_info[record_id] = info

        print(f"  Extracted {len(y):,} beats")

    if not all_windows or sum(len(y) for y in all_labels) == 0:
        raise RuntimeError("No heartbeat windows were extracted.")

    X_all = np.concatenate(all_windows, axis=0)
    y_all = np.concatenate(all_labels, axis=0)
    record_groups = np.asarray(all_record_ids, dtype=np.str_)

    np.save(processed_dir / "X_all.npy", X_all)
    np.save(processed_dir / "y_all.npy", y_all)
    np.save(processed_dir / "record_groups.npy", record_groups)

    counts = Counter(y_all.tolist())

    print("\nPreprocessing complete!")
    print("X_all shape:", X_all.shape)
    print("y_all shape:", y_all.shape)
    print("Record groups shape:", record_groups.shape)

    print("\nFinal class distribution:")
    for class_id, name in enumerate(CLASS_NAMES):
        print(f"{name}: {counts.get(class_id, 0):,}")

    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "classes": list(CLASS_NAMES),
            "class_symbols": {
                "N": ["N", "L", "R", "e", "j"],
                "S": ["A", "a", "J", "S"],
                "V": ["V", "E"],
                "F": ["F"],
            },
            "excluded_symbols": ["/", "f", "Q"],
            "excluded_records": sorted(EXCLUDED_RECORDS),
            "lead": LEAD_NAME,
            "sampling_frequency_hz": SAMPLING_FREQUENCY,
            "samples_before": SAMPLES_BEFORE,
            "samples_after": SAMPLES_AFTER,
            "window_size": WINDOW_SIZE,
            "window_seconds": WINDOW_SIZE / SAMPLING_FREQUENCY,
            "filter": {
                "type": "Butterworth bandpass",
                "order": FILTER_ORDER,
                "low_hz": LOWCUT,
                "high_hz": HIGHCUT,
                "zero_phase": True,
            },
        },
        "raw_recordings_found": record_ids,
        "excluded_records_found": excluded_found,
        "included_recordings": included_ids,
        "processed_recordings": [record_id for record_id in included_ids if record_id not in missing_lead],
        "skipped_missing_lead": missing_lead,
        "record_info": record_info,
        "total_beats": int(len(y_all)),
        "class_counts": {
            name: int(counts.get(class_id, 0))
            for class_id, name in enumerate(CLASS_NAMES)
        },
        "arrays": {},
    }

    for filename, array in [
        ("X_all.npy", X_all),
        ("y_all.npy", y_all),
        ("record_groups.npy", record_groups),
    ]:
        path = processed_dir / filename
        metadata["arrays"][filename] = {
            "sha256": sha256_file(path),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }

    write_json(processed_dir / "preprocessing_metadata.json", metadata)

    print(f"\nSaved files to: {processed_dir}")
    if missing_lead:
        print(f"Records skipped for missing {LEAD_NAME}: {', '.join(missing_lead)}")


if __name__ == "__main__":
    main()
