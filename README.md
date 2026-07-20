# TP-PCR Slice

TP-PCR (Through-Plane Presence-Conditioned Risk) is an experimental semi-supervised method for 2D prostate MRI segmentation. It keeps the Mean Teacher pseudo-labeling pipeline, but applies foreground Dice supervision only when a slice contains enough accepted pseudo-foreground. The goal is to prevent empty or unreliable slices from dominating foreground learning.

This repository is a clean code release derived from [XGS61/SEMI-SEG](https://github.com/XGS61/SEMI-SEG). Training outputs, checkpoints, medical images, and the local `runs/` directory are intentionally excluded.

## Status

- Dataset: PROMISE12, 42 train / 4 validation / 4 test cases.
- Labeled subset: first 8 training cases.
- Fixed seed used for the current main comparison: `1337`.
- Recommended protocol: labeled cases keep foreground-positive slices; all slices from unlabeled cases are retained.
- The historical `label.sum() > 1000` split is included only as a legacy diagnostic protocol because it uses hidden unlabeled labels to filter data and is not suitable as the paper's main protocol.
- Current paper-valid seed-1337 validation result: baseline Teacher Dice `0.799778`; TP-PCR Slice Teacher Dice `0.815436`.

These numbers are intermediate research results, not a claim of state-of-the-art performance.

## Main files

- `code/Prostate_no_copy_paste_train.py`: corrected Mean Teacher baseline and pretraining.
- `code/Prostate_tppc_self_train.py`: TP-PCR training and ablations.
- `code/prostate/pseudo.py`: pseudo-target construction and TP-PCR losses.
- `code/prostate/neighbor_data.py`: neighboring-slice loader.
- `code/Prostate_fixmatch_pretrain_self.py`: FixMatch comparison.
- `code/Prostate_unimatch_pretrain_self.py`: UniMatch comparison.
- `tools/`: dataset-list generation and mechanism diagnostics.
- `splits/`: reproducible case/slice lists only; no medical images.

## Environment

Python 3.9+ and a CUDA-enabled PyTorch installation are recommended.

```bash
pip install -r requirements.txt
```

Install the PyTorch and torchvision builds matching your CUDA version separately if needed.

## Dataset layout

Prepare PROMISE12 as HDF5 files using the SSL4MIS-style layout:

```text
data/PROMISE12_h5_hybrid/
  train.list
  train_slices.list
  val.list
  test.list
  data/
    Case00.h5
    slices/
      Case00_slice000.h5
```

Copy the four list files from `splits/PROMISE12_hybrid/` into your dataset root. Each case HDF5 file must contain `image` and `label`; each slice HDF5 file must use the same keys.

## Reproduce the baseline and TP-PCR

Run commands from the repository root. The example below uses seed `1337`, pretraining for 1000 iterations, and self-training for 3000 iterations.

```bash
python code/Prostate_no_copy_paste_train.py \
  --root_path data/PROMISE12_h5_hybrid \
  --seed 1337 \
  --pre_iterations 1000 \
  --self_iterations 3000 \
  --snapshot_path runs/prostate_baseline_seed1337
```

Use the baseline pretraining checkpoint to initialize TP-PCR:

```bash
python code/Prostate_tppc_self_train.py \
  --root_path data/PROMISE12_h5_hybrid \
  --init_checkpoint runs/prostate_baseline_seed1337/pretrain_best.pth \
  --seed 1337 \
  --pseudo_weight_mode tp_pcr_slice \
  --self_iterations 3000 \
  --val_interval 500 \
  --save_interval 500 \
  --snapshot_path runs/prostate_tp_pcr_slice_seed1337 \
  --baseline_style_schedule \
  --rampup_iters 0 \
  --lr_schedule constant \
  --ema_buffer_mode ema
```

Select checkpoints using validation performance only. Evaluate the test set once after the method and checkpoint rule have been fixed.

## License and attribution

The inherited SEMI-SEG/BCP code is released under the included MIT license. Please also cite the original BCP work and the PROMISE12 dataset when using this repository.

