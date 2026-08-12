# Project Overview

## Summary

This project is primarily a **dataset plus one training notebook**, rather than a conventional multi-file software codebase.

Key items at the repository root:

1. `SSIF_V3_Model_Training_ZH_TW.ipynb`
   - Main training notebook
   - Traditional Chinese documentation and workflow
   - 43 notebook cells
   - Intended for Google Colab / Python 3

2. `Data_formodel/`
   - Earthquake observation dataset
   - Pre-split into training and validation sets

## Dataset Structure

Inside `Data_formodel/`:

- `training/`: 773 JSON event files
- `validation/`: 193 JSON event files
- `manifests/`:
  - `training_manifest.csv`
  - `validation_manifest.csv`
  - `excluded_duplicates_and_revisions.csv`
  - `split_summary.json`
- `SPLIT_INFO.md`: split and cleaning notes

## Dataset Summary

- Source JSON files: 1040
- Unique physical earthquake events retained: 966
- Training events: 773
- Validation events: 193
- Random seed: `20260803`
- Stratification: 0.5 magnitude bins

Cleaning recorded in the project:

- Removed incomplete event `20240815_233553`
- Replaced intensity sentinel `-99` with `null`
- Normalized timestamps to `YYYY-MM-DDTHH:MM:SS`

## JSON Event Schema

Sample event files contain these top-level fields:

- `times`
- `stids`
- `intensity`
- `epicenter_distance`
- `variables`
- `eq_info`

Observed sample details:

- `variables = ["intensity", "epicenter_distance"]`
- One event may include hundreds of stations
- A sample file contained about 614 stations
- `eq_info` includes fields such as:
  - `origin_time`
  - `longitude`
  - `latitude`
  - `depth`
  - `magnitude`

## Notebook Workflow

The notebook includes these major sections:

1. Sync repository safely
2. Configure paths and training settings
3. Build source inventory and staging archive
4. Validate archive with the same loader used in training
5. Build or load frozen preassigned splits
6. Generate training commands
7. Run quick EW10 diagnostic
8. Run formal training for EW10 to EW40
9. Aggregate trained models and plots
10. Audit checkpoints and dataset fingerprints
11. Optional independent archive inference
12. Save run inventory

## Conclusion

The core purpose of this project is:

**Train and evaluate the SSIF_V3 model using pre-split earthquake observation JSON data through a Google Colab notebook workflow.**
