# ECGBeats — DS 6050 Group 09

ECGBeats is a University of Virginia DS 6050 group project comparing a compact 1-D CNN with a matched CNN–Transformer for heartbeat classification on the MIT-BIH Arrhythmia Database.

## Dataset and approved protocol

Source: [MIT-BIH Arrhythmia Database (PhysioNet, v1.0.0)](https://physionet.org/content/mitdb/1.0.0/). The database contains 48 annotated, approximately 30-minute, two-channel ECG recordings sampled at 360 Hz. The `atr` annotations identify beat locations and types.

The pipeline implements the approved four-class protocol:

- **Records 102, 104, 107 and 217 are excluded.** The raw download may still contain all 48 records; preprocessing skips the four exclusions.
- **The MLII lead is selected by name** from `record.sig_name`. This matters for record 114, where MLII is channel index 1. A record without MLII is skipped and logged in the preprocessing metadata.
- **One-second windows** are extracted: 144 samples before and 216 after each annotation, for 360 samples at 360 Hz.
- **Paced, unclassifiable and non-beat annotations are excluded** (`/`, `f`, `Q`, and every symbol outside the mapping below).

![Data overview: class imbalance and example MLII windows](figures/data_overview.png)

*Figure 1 — Class imbalance and example MLII windows used in the four-class protocol.*

The dataset is downloaded locally; raw ECG files and generated NumPy arrays should not be committed to Git.

## Repository layout

```text
data/
  raw/                     # Downloaded PhysioNet recordings (ignored by Git)
  processed/               # Generated arrays and metadata (ignored by Git)
models/
  BaselineModel.py         # Matched CNN and CNN-Transformer training/evaluation
notebooks/
  preprocessing.ipynb      # ECG exploration and visualization
scripts/
  pipeline_utils.py        # Shared constants and validation helpers
  preprocess.py            # MLII filtering and four-class beat extraction
  split_data.py            # Frozen patient-separated 60/20/20 split
  normalize_data.py        # Training-only z-score normalization
paper/
  main.tex                 # Final Overleaf report source
  references.bib           # Bibliography
  arxiv.sty                # Report style file
  README.md                # Overleaf project notes
  deck-G09.tex             # Two-slide deck source
  figures/                 # Report and deck figures
figures/
  data_overview.png        # Visual summary used in README and deck
ppt/
  deck-G09.tex             # Two-slide deck source
  deck-G09.pdf             # Compiled two-slide deck
  figs/data_overview.png   # Local deck image
results/
  figures/                 # Training curves for the three CNN seeds
  runs/                    # Per-run configs, checkpoints, metrics and predictions
requirements.txt
README.md
```

## Environment setup

Use Python 3.12 with the pinned dependencies in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The project is also configured as a uv project via `pyproject.toml` and `.python-version`:

```bash
uv sync
```

If PyTorch is installed separately, use the command appropriate for the local CPU or CUDA version. `tqdm` is required by the training script.

## Download the ECG recordings

Run from the repository root:

```bash
mkdir -p data/raw data/processed
python -c "import wfdb; wfdb.dl_database('mitdb', dl_dir='data/raw', records='all', annotators=['atr'])"
```

Confirm that `data/raw/` contains 48 records, each with `.hea`, `.dat` and `.atr` files.

## Reproduce the pipeline

Run these commands in order from the repository root:

```bash
python scripts/preprocess.py
python scripts/split_data.py
python scripts/normalize_data.py
```

Split and normalization accept `--data-dir`; preprocessing accepts `--raw-dir` and `--processed-dir` for alternate locations.

### 1. Filtering and heartbeat extraction

`scripts/preprocess.py` selects MLII by name, applies a fourth-order zero-phase Butterworth bandpass filter from 0.5 to 40 Hz, and extracts a 360-sample window for each eligible expert-annotated beat: 144 samples before and 216 after the annotation.

The four-class mapping is:

| Class | ID | Original annotation symbols |
|---|---:|---|
| N — Normal | 0 | `N`, `L`, `R`, `e`, `j` |
| S — Supraventricular | 1 | `A`, `a`, `J`, `S` |
| V — Ventricular | 2 | `V`, `E` |
| F — Fusion | 3 | `F` |

The script produces:

- `X_all.npy` — unnormalized windows, shape `(beats, 360)`;
- `y_all.npy` — integer labels in `0..3`;
- `record_groups.npy` — source recording identifiers;
- `preprocessing_metadata.json` — protocol settings, included/skipped records, per-record beat counts, class counts and SHA-256 hashes of the arrays.

Out-of-bounds windows and non-finite windows are excluded. Records missing MLII are skipped and reported.

### 2. Patient-separated splitting

`scripts/split_data.py` uses `GroupShuffleSplit` to keep every patient in exactly one split. Recordings 201 and 202 are explicitly treated as one patient group. The default target is approximately **60% training, 20% validation and 20% test**.

The default split uses a **predeclared fixed seed of 42**. It does not search seeds using labels. The split must represent all four classes in every partition; classes with fewer than 30 beats in a partition are reported as low-support warnings. If a fixed seed leaves a class absent, the script stops rather than silently producing a different design.

For research comparisons only, `python scripts/split_data.py --search-seeds` performs a **label-informed** seed search with a declared minimum support of 30 beats per class per split. This mode is recorded in the manifest as label-informed and must be disclosed before model comparisons. Do not reselect the split because test performance looks better.

The script writes `train_idx.npy`, `val_idx.npy`, `test_idx.npy`, `split_metadata.npz` and `split_manifest.json`. The manifest records the seed and selection method, target ratios, actual record IDs and patient groups, class support, support warnings, input hashes and index hashes.

### 3. Normalization

`scripts/normalize_data.py` verifies the split manifest and array generations, checks that the indices are unique, disjoint and complete, and confirms the inputs are finite. It computes one global mean and standard deviation from **training windows only**, applies `(x - mean) / std` to all splits, and saves:

- `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`, `X_test.npy`, `y_test.npy`;
- `normalization_stats.npz`;
- `normalization_metadata.json` — statistics, split hash, source/index hashes and output array hashes.

The arrays remain two-dimensional `(beats, 360)`; the PyTorch dataset adds the channel dimension.

## Model training and evaluation

Train the matched CNN control and CNN–Transformer without touching the test split:

```bash
python models/BaselineModel.py --model both
```

When configurations are frozen, run the explicit final evaluation:

```bash
python models/BaselineModel.py --model both --run-test
```

To evaluate an existing best checkpoint without retraining:

```bash
python models/BaselineModel.py \
  --test-checkpoint results/runs/<run>/best_checkpoint.pt \
  --run-test
```

Both models use the same data, CNN backbone, linear classification head, optimizer, learning-rate schedule, seed 42, batch size 256, ten epochs and checkpoint rule. The hybrid adds a learned positional embedding and a single Transformer encoder layer between the shared backbone and head.

Key evaluation behavior:

- **Checkpoint rule:** the best validation macro-F1 checkpoint is saved and restored before evaluation; ties keep the earlier checkpoint.
- **Checkpoint-only evaluation:** `--test-checkpoint ... --run-test` evaluates a saved checkpoint without retraining and verifies that it belongs to the current split and normalization generation.
- **Macro-F1:** computed across the fixed four classes, with an absent class contributing zero and being flagged in the metrics.
- **Loss:** epoch loss is example-weighted (`sum(batch_loss × batch_size) / total_examples`), so a short final batch does not receive the same weight as a full batch.
- **Validation reporting:** per-class sensitivity, precision, F1 and support are printed and saved for every epoch.
- **Test access:** the test split is not loaded or evaluated unless `--run-test` is passed. `test_access.json` records whether it was accessed.
- **Latency:** batch-one float32 latency is measured with warm-up, repetitions, recorded device and accelerator synchronization.

Each run is saved under `results/runs/<timestamp>_<model>_seed42/` with:

```text
config.json
best_checkpoint.pt
history.csv
history.json
model_summary.json
latency.json
test_access.json
test_metrics.json       # only with --run-test
predictions.npz         # only with --run-test
```

Training curves are written to `results/figures/`.

## Three-seed CNN results

The corrected four-class pipeline was run three times with the **same frozen seed-42 patient-separated split**. Only the model initialization and training shuffling changed (`--seed 42`, `43`, `44`). All three runs used the compact CNN with ordinary `CrossEntropyLoss()`, batch size 256, 10 epochs, Adam, StepLR, and the best-validation-macro-F1 checkpoint. The test split was evaluated explicitly with `--run-test` after each run.

Test support is 18,979 beats: N = 17,341, S = 60, V = 1,563, F = 15. Because absent classes contribute zero, macro-F1 remains low even when accuracy is 94–95%.

| Seed | Best epoch | Val macro-F1 | Test accuracy | Test macro-F1 | Test balanced accuracy | N F1 | S F1 | V F1 | F F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 5 | 0.3909 | 0.9409 | 0.3850 | 0.3590 | 0.9684 | 0.0000 | 0.5714 | 0.0000 |
| 43 | 5 | 0.4242 | 0.9398 | 0.3802 | 0.3529 | 0.9678 | 0.0000 | 0.5529 | 0.0000 |
| 44 | 4 | 0.3941 | 0.9539 | 0.4198 | 0.3994 | 0.9752 | 0.0000 | 0.7039 | 0.0000 |

Across the three seeds, test macro-F1 is **0.380–0.420** (mean ≈ 0.395). S and F F1 are zero in every seed; V F1 varies most (0.553–0.704). These are baseline diagnostics, not answers to the dampened-loss/focal, RR-interval, or NSTDB-noise research questions, which remain future work.

### Training curves

| Seed 42 | Seed 43 | Seed 44 |
|:---:|:---:|:---:|
| [![Seed 42 training history](results/figures/training_history_cnn_seed42.png)](results/figures/training_history_cnn_seed42.png) | [![Seed 43 training history](results/figures/training_history_cnn_seed43.png)](results/figures/training_history_cnn_seed43.png) | [![Seed 44 training history](results/figures/training_history_cnn_seed44.png)](results/figures/training_history_cnn_seed44.png) |

### Run artifacts

- [Seed 42 run](results/runs/real-baseline_cnn_seed42/): [config](results/runs/real-baseline_cnn_seed42/config.json), [history](results/runs/real-baseline_cnn_seed42/history.json), [test metrics](results/runs/real-baseline_cnn_seed42/test_metrics.json), [predictions](results/runs/real-baseline_cnn_seed42/predictions.npz)
- [Seed 43 run](results/runs/real-baseline_cnn_seed43/): [config](results/runs/real-baseline_cnn_seed43/config.json), [history](results/runs/real-baseline_cnn_seed43/history.json), [test metrics](results/runs/real-baseline_cnn_seed43/test_metrics.json), [predictions](results/runs/real-baseline_cnn_seed43/predictions.npz)
- [Seed 44 run](results/runs/real-baseline_cnn_seed44/): [config](results/runs/real-baseline_cnn_seed44/config.json), [history](results/runs/real-baseline_cnn_seed44/history.json), [test metrics](results/runs/real-baseline_cnn_seed44/test_metrics.json), [predictions](results/runs/real-baseline_cnn_seed44/predictions.npz)

Each directory also contains `model_summary.json`, `latency.json`, `test_access.json`, and `history.csv`. Trained checkpoint weights are generated locally but not tracked in Git. The hybrid model was only smoke-tested, not trained on the real data.

## Report sources

The final report source is [paper/main.tex](paper/main.tex), with [references.bib](paper/references.bib), [arxiv.sty](paper/arxiv.sty), and the report figures in [paper/figures/](paper/figures/). The two-slide deck source is also available as [paper/deck-G09.tex](paper/deck-G09.tex); the standalone bundle is in [ppt/](ppt/).

## Reporting notes

- Re-run preprocessing, splitting and normalization after changing any protocol setting. The previous five-class, 252-sample results and split counts are obsolete and must not be reported as four-class results.
- Use the three seed-specific curves in `results/figures/` as evidence for the revised protocol; the older unseeded curve is retained only as a template artifact. The table above reports checkpoint epoch and test F1; full per-class validation metrics and confusion matrices are in each run directory.
- The fixed 60/20/20 split is an internal exploratory split, not a published MIT-BIH benchmark. Report the exact records, class support and any label-informed split selection.
- Test macros are not to be used for model selection. Re-run final evaluation only after configurations are frozen, and disclose any earlier test access.

## Suggested execution order

1. `python scripts/preprocess.py`
2. `python scripts/split_data.py` (or `--search-seeds` with disclosure)
3. `python scripts/normalize_data.py`
4. `python models/BaselineModel.py --model both`
5. Freeze configurations and inspect validation results.
6. `python models/BaselineModel.py --model both --run-test`
