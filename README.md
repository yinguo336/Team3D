# Breast DWI MRI: MIP, 2.5D and 3D malignancy classifiers

Code to go from registered DWI NIfTI volumes to breast-level malignancy scores with three models that share one data format and one training script:

| Model | Input per breast | Network |
|---|---|---|
| MIP | one maximum-intensity projection (all slices) | ConvNeXt-Tiny (ImageNet) |
| 2.5D | slab MIPs: 4 slices, stride 2 | ConvNeXt-Tiny per slab + gated attention pooling |
| 3D | every slice (the cropped volume) | r3d_18 (Kinetics-400) |

Each breast has two channels, b800 and b0, fed as (b800, b0, b800). Labels are per breast: `normal` (benign) or `anomalous` (malignant).

```mermaid
flowchart LR
    A["DWI NIfTI<br/>b0 + b800<br/>+ breast bounding box"] --> B["make_slab_mips.py<br/>reorient, slab MIPs,<br/>L/R crops 224x224"]
    B --> C["build_dataset.py<br/>train / test,<br/>normal / anomalous"]
    C --> D1["MIP<br/>slab99s99<br/>ConvNeXt-Tiny"]
    C --> D2["2.5D<br/>slab4s2<br/>ConvNeXt-Tiny + attention"]
    C --> D3["3D<br/>slab1s1<br/>r3d_18"]
    D1 --> E["breast-level<br/>malignancy score"]
    D2 --> E
    D3 --> E
    D1 --> F["gradcam_mip.py<br/>Grad-CAM heatmap"]
```

| b800 MIP | Heatmap (illustration) |
|---|---|
| ![b800 MIP](docs/example_mip_b800.png) | ![heatmap](docs/example_mip_heatmap.png) |

One de-identified exam: the bilateral b800 MIP, and per-breast heatmaps over the two breast crops. The heatmap is for illustration only. It comes from a separate FCDD-based MIP model, not from `gradcam_mip.py` in this package.

```
data_prep/
  mip_core.py         MIP / slab MIP / breast crop helpers
  make_slab_mips.py   NIfTI -> slab MIP crops (multi-page TIFF per breast)
  build_dataset.py    copy crops into train/test class folders
train/
  train_slab.py       training for all three models
gradcam/
  gradcam_mip.py      Grad-CAM on the MIP model
example/              format examples (made-up ids, no image data)
```

```
pip install -r requirements.txt
```

## Example input and output

No patient data or images are included. `example/` holds the text inputs in the expected format, with made-up ids:

| File | Used by |
|---|---|
| `visits.txt` | `make_slab_mips.py --visits` |
| `sides.csv` | `build_dataset.py --sides` |
| `val_patient_split.csv` | `train_slab.py` / `gradcam_mip.py --val-split-dir` |
| `P0001_v1_S501_b800_slab4s2.json` | written by `make_slab_mips.py`: source files and slab ranges for a 30-slice series |

Files produced at each step, for one exam (`P0001_v1`, series `S501`) and tag `slab4s2`:

```
{nifti_root}/P0001_v1/MIP_v2_slab/              make_slab_mips.py
  P0001_v1_S501_b800_slab4s2_zcrop_L.tiff       14 pages x 224x224, float32 (one page per slab)
  P0001_v1_S501_b800_slab4s2_zcrop_R.tiff
  P0001_v1_S501_b0_slab4s2_zcrop_L.tiff
  P0001_v1_S501_b0_slab4s2_zcrop_R.tiff
  P0001_v1_S501_b800_slab4s2.json

DATA/train/breast_img/normal/                   build_dataset.py
  P0001_v1_S501_b800_slab4s2_zcrop_L.tiff
  P0001_v1_S501_b0_slab4s2_zcrop_L.tiff
  P0001_v1_S501_b800_slab4s2.json

OUT/25d/                                        train_slab.py
  snapshot_best_val_roc.pt, snapshot.pt
  metrics.json          best_val_auc, best_epoch, test_auc_final, test_auc_best_val_roc, side counts
  history.csv           epoch, train_loss, val_auc, lr, seconds
  scores_test_best_val_roc.csv   pid_visit, pid, side, split, label, n_slabs, score, attention

OUT/mip_gradcam/                                gradcam_mip.py
  gradcam_test.npz      cam, cam_native, b800, score, label, pid_visit, side, tap
  gradcam_test.csv      pid_visit, side, label, score
  png/P0003_v2_L.png    b800 | b800 + Grad-CAM
```

With the MIP tag (`slab99s99`) each TIFF has one page. With `slab1s1` it has one page per slice.

## 1. Data from NIfTI

### Input

One folder per exam (`pid_visit`, e.g. `P0001_v1`; the patient id is `pid_visit` without the trailing `_v<N>`):

```
{nifti_root}/{pid_visit}/scandata/{pid_visit}_{series}_..._DW_PhilMotCor.nii.gz     + .bval
{nifti_root}/{pid_visit}/scandata/{pid_visit}_{series}_..._DW_MS_PhilMotCor.nii.gz  + .bval   (4D, several b-values)
{nifti_root}/{pid_visit}/para/{pid_visit}_BreastBboxCoords.json
```

`BreastBboxCoords.json` is the breast bounding box in physical (mm) coordinates, `[[x0, y0, z0], [x1, y1, z1]]`. It is assumed to exist.

### Slab MIPs

For every b800 series and its b0 partner (same series), each volume is reoriented to LPS, split into slabs along z, and max-projected per slab. Left and right breasts are cut from each slab MIP as squares on either side of the midline, sized from the bounding box, and resized to 224x224. b0 is projected independently of b800 over the same slabs.

Run once per model:

```
python data_prep/make_slab_mips.py --nifti-root NIFTI_ROOT --n-slab 99 --stride 99   # MIP   -> slab99s99
python data_prep/make_slab_mips.py --nifti-root NIFTI_ROOT --n-slab 4  --stride 2    # 2.5D  -> slab4s2
python data_prep/make_slab_mips.py --nifti-root NIFTI_ROOT --n-slab 1  --stride 1    # 3D    -> slab1s1
```

`--visits visits.txt` restricts the run to a list of exams. With `--n-slab` at least the number of slices there is one slab, i.e. the ordinary MIP. When the regular tiling misses the last slice, one extra slab ending on it is added. Output goes to `{nifti_root}/{pid_visit}/MIP_v2_slab/`. Finished series are skipped on rerun. Skipped exams are listed in `skips_slab{N}s{stride}.json`.

### Dataset

A sides CSV gives one row per breast:

```
pid_visit,laterality,split,class
P0001_v1,L,train,normal
P0001_v1,R,train,anomalous
```

```
python data_prep/build_dataset.py --nifti-root NIFTI_ROOT --sides sides.csv --out-dir DATA --tag slab99s99
```

Repeat with `--tag slab4s2` and `--tag slab1s1`. All three can go into the same `DATA` folder, because the tag is part of each file name. Layout: `DATA/{train,test}/breast_img/{normal,anomalous}/`.

The validation set is patient-level. Put `val_patient_split.csv` (columns `pid`, `split`) in its own folder. Training patients with `split == val` are used for validation.

## 2. Training

```
python train/train_slab.py --model mil --slab-tag slab99s99 --datadir DATA --val-split-dir VAL --model-dir OUT/mip  --output-dir OUT/mip     # MIP
python train/train_slab.py --model mil --slab-tag slab4s2   --datadir DATA --val-split-dir VAL --model-dir OUT/25d  --output-dir OUT/25d     # 2.5D
python train/train_slab.py --model r3d --slab-tag slab1s1   --datadir DATA --val-split-dir VAL --model-dir OUT/3d   --output-dir OUT/3d      # 3D
```

Defaults: 20 epochs, batch 4 breasts, AdamW lr 1e-4, weight decay 0.05, cosine schedule, mixed precision on GPU. Malignant training breasts are resampled each epoch to match the benign count.

Preprocessing: a single 1st–99th percentile window per breast, pooled over b800, b0 and every slab. Then per-channel mean/std over the benign training breasts. Augmentation: resize 248, random crop 224, horizontal flip, the same for every slab. Evaluation uses resize 248 and a centre crop of 224.

Outputs: `snapshot_best_val_roc.pt` (best validation AUC) and `snapshot.pt` (last epoch). Also `metrics.json` (test AUC for both), `history.csv`, and per-breast scores in `scores_*.csv`.

The script also runs as a SageMaker PyTorch training job: entry point `train_slab.py`, input channels `training` (DATA) and `val_split` (VAL), with the options above as hyperparameters.

## 3. Grad-CAM on the MIP model

```
python gradcam/gradcam_mip.py --datadir DATA --val-split-dir VAL --checkpoint OUT/mip/snapshot_best_val_roc.pt --output-dir OUT/mip_gradcam
```

Grad-CAM of the breast logit at ConvNeXt's last stage (`--tap 7`, 7x7; `--tap 3` gives 28x28). Maps are rectified (ReLU), then upsampled to 224x224. Writes `gradcam_test.npz` (maps, b800 underlay, scores, labels, ids), a CSV of scores, and PNG overlays for the highest-scoring breasts (`--png N`). The AUC printed during this pass should be close to `test_auc_best_val_roc` in `metrics.json` (training scores in fp16, Grad-CAM in fp32).
