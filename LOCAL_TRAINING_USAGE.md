# SSIF_V3 Local Training Usage Manual

## Purpose

Use `ssif_v3_local_training.py` to run the SSIF_V3 training workflow **locally on this computer** instead of in Colab.

The script will:

- use the local `Data_formodel/` dataset
- sync the upstream `SSIF_V3` repository at the pinned commit
- build the staged archive
- build or reuse the frozen split manifest
- run quick EW10 diagnostic training
- run formal EW10-EW40 training
- save logs and progress files
- skip steps and EW windows that are already complete

## Files

Main files added for local usage:

- `ssif_v3_local_training.py`
- `environment.miniconda.yml`
- `LOCAL_TRAINING_USAGE.md`

## 1. Create the Miniconda environment

```bash
conda env create -f environment.miniconda.yml
conda activate ssif-local
```

If the environment already exists:

```bash
conda activate ssif-local
```

## 2. Check GPU resources

You can inspect GPU availability before training:

```bash
nvidia-smi
```

This machine was detected with multiple NVIDIA GPUs, and the training script can use CUDA automatically when available.

## 3. Confirm dataset location

By default, the script reads:

```text
./Data_formodel/
```

Expected structure:

```text
Data_formodel/
  training/
  validation/
  manifests/
  SPLIT_INFO.md
```

## 4. Run training

Run the full local pipeline:

```bash
python ssif_v3_local_training.py
```

This will create a local workspace under:

```text
./local_workspace/
```

## 5. What the script does

Execution order:

1. validate local dataset structure
2. sync upstream `SSIF_V3` repo
3. record environment info
4. build staged symlink archive
5. validate archive with the upstream loader
6. build or reuse the frozen formal split
7. build or reuse the quick split
8. run quick EW10 diagnostic training
9. run formal EW10-EW40 training one window at a time
10. write summary and inventory files

## 6. Progress and logs

Important files:

| File | Purpose |
| --- | --- |
| `local_workspace/reports/training_seed_20260803/full_training_progress.json` | latest formal training progress |
| `local_workspace/reports/training_seed_20260803/full_training_live.log` | live combined training log |
| `local_workspace/reports/training_seed_20260803/local_pipeline_state.json` | overall pipeline step state |
| `local_workspace/reports/training_seed_20260803/pipeline.log` | high-level pipeline messages |
| `local_workspace/reports/training_seed_20260803/run_inventory.json` | final run metadata |

## 7. Resume behavior

The runner is **resume-safe at the step/window level**.

On rerun:

- completed preparation steps are reused
- completed EW windows are skipped
- incomplete EW windows are trained again

Current limitation:

- it does **not** resume from the middle of an epoch
- if interruption happens during one unfinished EW window, that window restarts from the beginning next time

## 8. Check current status without training

```bash
python ssif_v3_local_training.py --status-only
```

This prints:

- pipeline step status
- formal training state
- EW window completion/progress summary

## 9. Useful options

### Skip quick diagnostic

```bash
python ssif_v3_local_training.py --skip-quick
```

### Skip formal training

```bash
python ssif_v3_local_training.py --skip-formal
```

### Force retrain specific windows

Example: retrain EW10 and EW20 only

```bash
python ssif_v3_local_training.py --force-retrain-windows 10 20
```

### Disable AMP

```bash
python ssif_v3_local_training.py --no-amp
```

### Change worker count

```bash
python ssif_v3_local_training.py --workers 8
```

### Use three GPUs for independent EW windows

EW10-EW40 are independent training jobs. To train up to three windows concurrently
on GPU 0, GPU 1, and GPU 2:

```bash
python ssif_v3_local_training.py \
  --gpu-ids 0 1 2 \
  --parallel-windows 3
```

Each subprocess receives one GPU through `CUDA_VISIBLE_DEVICES`. The model code
still uses `cuda` inside each subprocess, which maps to its assigned physical GPU.
This accelerates the overall EW10-EW40 workflow by training different windows at
the same time; it does not split one individual EW model across three GPUs.

If GPU memory becomes insufficient, reduce concurrency:

```bash
python ssif_v3_local_training.py \
  --gpu-ids 0 1 \
  --parallel-windows 2
```

Do not start a second runner while another training process is using the same
GPU or workspace. If GPU 0 is already running EW10, wait for it to finish and
then resume with the other GPUs:

```bash
python ssif_v3_local_training.py \
  --gpu-ids 1 2 3 \
  --parallel-windows 3
```

The runner will skip EW10 after its artifacts are complete and continue with
the remaining windows. This multi-GPU mode trains different EW windows in
parallel; it does not split one individual EW model across three GPUs.

### Change workspace location

```bash
python ssif_v3_local_training.py --workspace-root /path/to/workspace
```

### Change dataset location

```bash
python ssif_v3_local_training.py --dataset-root /path/to/Data_formodel
```

## 10. Training outputs

Formal model outputs are written under:

```text
local_workspace/models/ssif_v3_seed_20260803/
```

Expected per-window artifacts:

- `EW10/best.pt`
- `EW10/history.json`
- `EW10/metrics.json`
- ...
- `EW40/best.pt`
- `summary.json`

Quick diagnostic output is written under:

```text
local_workspace/models/quick_EW10_preassigned/
```

## 11. Example workflow

### First run

```bash
conda env create -f environment.miniconda.yml
conda activate ssif-local
nvidia-smi
python ssif_v3_local_training.py
```

### Later, after interruption

```bash
conda activate ssif-local
python ssif_v3_local_training.py
```

The runner will automatically skip what is already complete.

### Check status only

```bash
conda activate ssif-local
python ssif_v3_local_training.py --status-only
```

## 12. Troubleshooting

### `ModuleNotFoundError`

The environment is not activated or not created correctly.

Fix:

```bash
conda activate ssif-local
```

If needed:

```bash
conda env create -f environment.miniconda.yml
```

### CUDA not being used

Check:

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

### Training restarts on one window

This is expected if that EW window did not finish and produce all required artifacts:

- `best.pt`
- `history.json`
- `metrics.json`

### Dataset count mismatch

The script expects:

- `training/`: 773 JSON files
- `validation/`: 193 JSON files

If counts differ, fix the dataset before training.

## 13. Recommended command

For normal usage:

```bash
conda activate ssif-local
python ssif_v3_local_training.py
```
