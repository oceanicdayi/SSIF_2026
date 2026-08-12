# SSIF_V3 Training and Deployment Notes for Journal Paper

## 1. Training workflow

The SSIF_V3 pipeline trains separate early-window models for EW10, EW15, EW20, EW25, EW30, EW35, and EW40. Each window is trained independently on the same frozen split manifest and the same fixed 120 s label horizon.

Workflow summary:
1. validate the local dataset structure;
2. sync the pinned upstream SSIF_V3 repository;
3. build a staged archive from the curated dataset;
4. validate the archive with the upstream loader;
5. freeze the event-disjoint split;
6. run a quick EW10 diagnostic;
7. train the formal EW10–EW40 models;
8. save checkpoints, metrics, logs, and run metadata.

The training pipeline is resume-safe at the step/window level: completed steps and completed EW windows are skipped on rerun.

## 2. Model architecture

Input to each model is a fixed-length early-window sequence with two channels:
- scaled CWA intensity class (`value / 9`);
- validity mask for missing observations.

Architecture:
- 3-layer Conv1d stem with kernel size 3 and channels 96, 192, 192;
- learnable positional embedding;
- Transformer encoder with 4 layers and 4 attention heads;
- hidden size 192;
- feed-forward multiplier 2;
- dropout 0.1;
- masked mean pooling;
- two output heads:
  - 10-class intensity head;
  - binary alert head for `I >= 4`.

The model preserves the absolute intensity scale and does not use per-sample z-score normalization.

## 3. Training setup

Training configuration:
- label horizon: 120 s;
- windows: EW10, EW15, EW20, EW25, EW30, EW35, EW40;
- optimizer: AdamW;
- learning rate: `3e-4`;
- weight decay: `1e-2`;
- warmup ratio: `0.10`;
- batch size: `16`;
- evaluation batch size: `64`;
- epochs: `30`;
- early stopping patience: `6`;
- minimum precision target: `0.90`;
- loss weights:
  - class loss: `0.45`;
  - alert loss: `0.35`;
  - ordinal loss: `0.15`;
  - consistency loss: `0.05`.

The training procedure uses validation average precision to select the best epoch. The operational alert threshold is then selected separately on the calibration split, with precision constrained to the target level when possible.

## 4. Data split and cohort policy

The dataset is event-disjoint: all stations from the same earthquake remain in the same split.

Split roles:
- `train`: update model parameters;
- `validation`: select the best epoch;
- `calibration`: select the alert threshold;
- `test`: final locked evaluation.

For the main EW comparison, the pipeline uses a common cohort across EW10–EW40 so that performance differences are driven primarily by window length rather than sample-mix changes.

## 5. Training status

Current local training status: **completed**.

Recorded durations:
- quick EW10 diagnostic: about **10 minutes** in the logged run;
- formal EW10–EW40 training: **01:43:34** total elapsed time.

The end-to-end wall time of the whole pipeline depends on whether dataset preparation and cached step reuse are included.

The local runner also records:
- pipeline state;
- per-window progress;
- live training log;
- environment metadata;
- final model summaries.

## 6. Device and software environment

Training was run on a local machine with:
- Python 3.11.15;
- PyTorch 2.5.1;
- CUDA 12.4;
- 4 NVIDIA L40S GPUs;
- GPU memory per device: ~46 GB.

The pipeline uses `cuda` automatically when available. Formal EW windows can be trained concurrently on separate GPUs; one model/window uses one GPU at a time.

## 7. Trained model outputs

Formal checkpoints are stored under:

`local_workspace/models/ssif_v3_seed_20260803/`

Per-window artifacts include:
- `EW10/best.pt`
- `EW10/history.json`
- `EW10/metrics.json`
- ...
- `EW40/best.pt`
- `summary.json`

A quick EW10 diagnostic model is stored separately under:

`local_workspace/models/quick_EW10_preassigned/`

## 8. How to use the trained models

### 8.1 Batch evaluation on an independent archive

```bash
python train_ssif_v3.py evaluate-all \
  --data-dir <external_archive> \
  --model-root <model_root> \
  --output-dir <eval_output_dir> \
  --windows 10 15 20 25 30 35 40 \
  --label-horizon 120 \
  --cohort common \
  --batch-size 128
```

### 8.2 Event replay / streaming inference

```bash
python stream_ssif_v3.py replay \
  --model-root <model_root> \
  --event-json <event_json> \
  --output replay_predictions.jsonl
```

### 8.3 Expected model behavior

Each checkpoint outputs:
- predicted intensity class distribution;
- expected class index;
- alert probability;
- thresholded alert decision.

The streaming implementation maintains station buffers and emits predictions at the configured early windows without using future labels.

## 9. Suggested manuscript wording

> We trained seven SSIF_V3 early-window models (EW10–EW40) on an event-disjoint split with a fixed 120 s label horizon. Each model used a two-channel input consisting of scaled intensity and a validity mask, followed by a 3-layer Conv1d stem, a learnable positional embedding, a 4-layer Transformer encoder, masked mean pooling, and dual output heads for 10-class intensity prediction and binary `I >= 4` alert prediction. Models were trained with AdamW for 30 epochs, batch size 16, learning rate 3e-4, and a composite multitask loss. Validation average precision selected the best epoch, and a separate calibration split selected the operational probability threshold under a precision target of 0.90. Training was performed on a local CUDA-enabled workstation with four NVIDIA L40S GPUs, and the full formal EW10–EW40 run completed in 1 h 43 min 34 s.
