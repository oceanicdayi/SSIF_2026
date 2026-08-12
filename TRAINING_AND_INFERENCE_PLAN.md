# SSIF V3 — Training and Inference Plan

> This document covers the full lifecycle: dataset split → environment setup →
> training → evaluation on the held-out test set → real-time and batch inference.

---

## 1. Dataset Overview

| Split | Directory | Events | Purpose |
|-------|-----------|--------|---------|
| Training | `Data_formodel/training/` | 672 (≈70 %) | Model weight learning |
| Validation | `Data_formodel/validation/` | 147 (≈15 %) | Epoch selection & early stopping |
| Testing | `Data_formodel/testing/` | 147 (≈15 %) | Final held-out evaluation |

- **Stratification:** 0.5-magnitude bins (same distribution across all three splits)
- **Random seed:** `20260803`
- **Manifests:** `Data_formodel/manifests/`

> ⚠️ The **testing split must not be used during any training or hyperparameter
> decision**. Use it only once, after all model selection is complete.

---

## 2. Model Architecture Summary

Each early-warning (EW) window produces an **independent model**. Seven models
are trained in total: **EW10, EW15, EW20, EW25, EW30, EW35, EW40** (seconds of
observations available after the origin time).

Each model is a **multitask Transformer**:

- **Input:** fixed-length early-window sequence, 2 channels per station
  (scaled CWA intensity class, validity mask)
- **Backbone:** 3-layer Conv1d stem → learnable positional embedding →
  4-layer Transformer encoder (4 heads, hidden 192, FFN ×2, dropout 0.1) →
  masked mean pooling
- **Output heads:**
  - 10-class intensity head (CWA classes 0–7)
  - Binary alert head (intensity ≥ 4)
- **Loss:** weighted sum — class 0.45 · alert 0.35 · ordinal 0.15 · consistency 0.05

### Training hyperparameters

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning rate | 3 × 10⁻⁴ |
| Weight decay | 1 × 10⁻² |
| Warmup ratio | 0.10 |
| Batch size | 16 |
| Epochs (max) | 30 |
| Early stopping patience | 6 epochs |
| Minimum alert precision target | 0.90 |

---

## 3. Environment Setup

```bash
# Create the conda environment (first time only)
conda env create -f environment.miniconda.yml

# Activate every time before running any script
conda activate ssif-local

# Verify GPU availability
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

---

## 4. Training

### 4.1 Update expected dataset counts

The training script hard-codes the expected counts for training and validation.
Because the splits have been resized (672 / 147), update the constants in
`ssif_v3_local_training.py` before the first run:

```python
# ssif_v3_local_training.py  ← edit these two lines
EXPECTED_TRAIN_COUNT = 672        # was 773
EXPECTED_VALIDATION_COUNT = 147   # was 193
```

> The `testing/` split is not passed to the upstream training script. It is
> kept separate and evaluated in Step 6.

### 4.2 Run training (single GPU)

```bash
conda activate ssif-local
python ssif_v3_local_training.py
```

This will:

1. Validate dataset paths and file counts
2. Sync the pinned upstream repository (`_vendor/SSIF_V3_repo/`)
3. Build a staged symlink archive under `local_workspace/staged_archive/`
4. Validate the archive with the upstream data loader
5. Build (or reuse) the frozen split manifest
6. Run quick EW10 diagnostic training
7. Train formal EW10–EW40 models sequentially
8. Write checkpoints, metrics, and logs

### 4.3 Multi-GPU training (parallel EW windows)

```bash
python ssif_v3_local_training.py \
  --gpu-ids 0 1 2 \
  --parallel-windows 3
```

Each EW window runs as an independent subprocess on one assigned GPU.

### 4.4 Skip the quick diagnostic and run only formal training

```bash
python ssif_v3_local_training.py --skip-quick
```

### 4.5 Resume after interruption

Simply re-run the same command. The runner is **resume-safe** at the step and
EW-window level; completed windows are skipped automatically.

```bash
python ssif_v3_local_training.py
```

### 4.6 Check training status without running

```bash
python ssif_v3_local_training.py --status-only
```

---

## 5. Training Outputs

```text
local_workspace/
  models/
    ssif_v3_seed_20260803/
      EW10/
        best.pt          ← model checkpoint (weights + config + threshold)
        history.json     ← per-epoch training metrics
        metrics.json     ← validation / calibration / test split metrics
      EW15/ ... EW40/    ← same structure for each window
      split_manifest.json
      summary.json
  reports/
    training_seed_20260803/
      full_training_progress.json
      full_training_live.log
      pipeline.log
```

---

## 6. Held-Out Test Set Evaluation

After all EW models are trained and selected, evaluate each model on the
**independent testing split** (`Data_formodel/testing/`).

### 6.1 Batch evaluation using the upstream script

```bash
cd _vendor/SSIF_V3_repo

python train_ssif_v3.py evaluate-all \
  --data-dir ../../Data_formodel/testing \
  --model-root ../../local_workspace/models/ssif_v3_seed_20260803 \
  --output-dir ../../local_workspace/eval_testing
```

This produces per-window prediction CSVs and metrics under
`local_workspace/eval_testing/`.

### 6.2 Evaluate a single window

```bash
python train_ssif_v3.py evaluate-all \
  --data-dir ../../Data_formodel/testing \
  --model-root ../../local_workspace/models/ssif_v3_seed_20260803 \
  --output-dir ../../local_workspace/eval_testing \
  --windows 10 20 40
```

---

## 7. Inference

Two inference modes are available.

### 7.1 Batch replay (offline) — single event JSON file

Replay one historical CWA event JSON file through all EW windows and emit
predictions as JSONL:

```bash
cd _vendor/SSIF_V3_repo

python stream_ssif_v3.py replay \
  --model-root ../../local_workspace/models/ssif_v3_seed_20260803 \
  --event-json ../../Data_formodel/testing/20220728_001616.json \
  --output predictions_20220728.jsonl
```

Output format (one JSON line per EW window):

```json
{"event_id": "20220728_001616", "window": 10, "station_id": "A001", "pred_class": 3, "alert": false, "alert_prob": 0.12}
```

### 7.2 Real-time streaming inference (production)

The streaming server reads a JSONL stream of event ticks from stdin (or a file)
and emits predictions at each EW window boundary.

**JSONL input protocol:**

```jsonl
{"type":"start_event","event_id":"E001","origin_time":"2026-08-12T10:00:00+08:00"}
{"type":"tick","event_id":"E001","second":1,"observations":{"A001":0,"A002":-99}}
{"type":"tick","event_id":"E001","second":2,"observations":{"A001":1,"A002":0}}
...
{"type":"end_event","event_id":"E001"}
```

**Start the server:**

```bash
cd _vendor/SSIF_V3_repo

python stream_ssif_v3.py serve \
  --model-root ../../local_workspace/models/ssif_v3_seed_20260803 \
  --input - \
  --output - \
  --device auto
```

Pipe your tick stream directly:

```bash
cat my_event_ticks.jsonl | python stream_ssif_v3.py serve \
  --model-root ../../local_workspace/models/ssif_v3_seed_20260803
```

**Optional flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--windows` | 10 15 20 25 30 35 40 | EW windows to load |
| `--device` | auto | `cuda`, `cpu`, or `auto` |
| `--batch-size` | 256 | Inference batch size |
| `--min-valid-fraction` | 0.80 | Minimum valid station fraction to emit a prediction |
| `--allow-gaps` | off | Allow non-consecutive tick seconds |
| `--fail-fast` | off | Abort on first malformed message |

---

## 8. End-to-End Workflow Summary

```
Data_formodel/
  training/   (672)  ─┐
  validation/ (147)  ─┤──► ssif_v3_local_training.py ──► local_workspace/models/
  testing/    (147)  ─┘         (held out — not seen during training)
                                        │
                     ┌──────────────────┼─────────────────────┐
                     ▼                  ▼                       ▼
            evaluate-all          stream serve            replay
          (batch metrics on     (real-time JSONL       (single event
           testing split)        streaming)             offline)
```

### Quick-start commands

```bash
# 1. Setup
conda env create -f environment.miniconda.yml
conda activate ssif-local

# 2. Train (update constants in ssif_v3_local_training.py first — see §4.1)
python ssif_v3_local_training.py

# 3. Evaluate on held-out test set
cd _vendor/SSIF_V3_repo
python train_ssif_v3.py evaluate-all \
  --data-dir ../../Data_formodel/testing \
  --model-root ../../local_workspace/models/ssif_v3_seed_20260803 \
  --output-dir ../../local_workspace/eval_testing

# 4. Inference (batch replay of one event)
python stream_ssif_v3.py replay \
  --model-root ../../local_workspace/models/ssif_v3_seed_20260803 \
  --event-json ../../Data_formodel/testing/20220728_001616.json

# 5. Inference (real-time streaming)
cat ticks.jsonl | python stream_ssif_v3.py serve \
  --model-root ../../local_workspace/models/ssif_v3_seed_20260803
```

---

## 9. Notes and Caveats

- **Do not change `Data_formodel/` contents between training and evaluation.**
  The split manifest fingerprints the staged archive; a content change will
  cause a checksum mismatch.
- The training script currently hard-codes the expected file counts. After
  resplitting, update `EXPECTED_TRAIN_COUNT` and `EXPECTED_VALIDATION_COUNT`
  in `ssif_v3_local_training.py` (§4.1).
- The `testing/` split files are **not** passed to the training script.
  Evaluation on the test split is done separately via `evaluate-all` (§6).
- Model selection (early stopping, threshold calibration) uses only the
  **validation** split. The **testing** split is evaluated once at the end to
  report final numbers.
- The streaming server is designed for origin/event-aligned prefixes.
  It is not yet validated for arbitrary continuous rolling windows.
